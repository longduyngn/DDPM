"""FastAPI server for the CelebA-64 DDPM/DDIM interactive web demo."""
import argparse
import asyncio
import base64
import json
import queue
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.engine import (  # noqa: E402
    MANAGER,
    list_celeba64_checkpoints,
    stream_ode_reconstruction,
    stream_sampling,
    stream_slerp,
)


STATIC_DIR = Path(__file__).resolve().parent / 'static'
app = FastAPI(title='CelebA-64 Diffusion Live Demo')
app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')

_active_lock = threading.Lock()
_active_cancel: threading.Event | None = None
_SENTINEL = object()


def _begin_job() -> threading.Event:
    """Signal any running inference job to stop and register a fresh cancel event."""
    global _active_cancel
    with _active_lock:
        if _active_cancel is not None:
            _active_cancel.set()
        ev = threading.Event()
        _active_cancel = ev
        return ev


def _sse_stream(request: Request, generator_fn, *args, **kwargs):
    """Run inference in a background worker thread and stream over async SSE.

    Crucially, `MANAGER.infer_lock` is never held across a `yield`: the worker
    pushes frames into `out_q` independently of client read speed, and exits
    immediately as soon as `cancel_ev` is set (on new job, /api/cancel, or
    client disconnect).
    """
    cancel_ev = _begin_job()
    out_q: queue.Queue = queue.Queue()

    def worker():
        with MANAGER.infer_lock:
            try:
                if cancel_ev.is_set():
                    out_q.put({'type': 'cancelled'})
                    return
                for payload in generator_fn(*args, cancel_event=cancel_ev, **kwargs):
                    out_q.put(payload)
            except Exception as exc:  # pragma: no cover - surfaced cleanly to UI
                out_q.put({'type': 'error', 'message': str(exc)})
            finally:
                out_q.put(_SENTINEL)

    threading.Thread(target=worker, daemon=True).start()

    async def async_event_iter():
        try:
            while True:
                if await request.is_disconnected():
                    cancel_ev.set()
                    break
                try:
                    item = await asyncio.to_thread(out_q.get, True, 0.25)
                except queue.Empty:
                    continue
                if item is _SENTINEL:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            cancel_ev.set()

    return StreamingResponse(
        async_event_iter(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


class SampleRequest(BaseModel):
    ckpt_id: str | None = None
    sampler: str = Field(default='ddim', pattern='^(ddim|ddpm)$')
    steps: int = Field(default=50, ge=5, le=1000)
    eta: float = Field(default=0.0, ge=0.0, le=1.0)
    spacing: str = Field(default='linear', pattern='^(linear|quad)$')
    seed: int = 42
    batch_size: int = Field(default=1, ge=1, le=4)


class SlerpRequest(BaseModel):
    ckpt_id: str | None = None
    seed_a: int = 11
    seed_b: int = 77
    n_frames: int = Field(default=6, ge=3, le=9)
    steps: int = Field(default=25, ge=5, le=200)
    spacing: str = Field(default='linear', pattern='^(linear|quad)$')


class ReconstructRequest(BaseModel):
    ckpt_id: str | None = None
    steps: int = Field(default=30, ge=5, le=100)
    spacing: str = Field(default='linear', pattern='^(linear|quad)$')
    seed: int = 123
    image_b64: str | None = None


@app.get('/')
def index():
    return FileResponse(str(STATIC_DIR / 'index.html'))


@app.get('/api/health')
def health():
    ckpts = list_celeba64_checkpoints()
    return {
        'status': 'ok',
        'device': MANAGER.device.type,
        'checkpoints': ckpts,
    }


@app.get('/api/checkpoints')
def checkpoints():
    ckpts = list_celeba64_checkpoints()
    if not ckpts:
        raise HTTPException(status_code=404, detail='No CelebA-64 checkpoints found in reports/celeba64*.')
    return {'checkpoints': ckpts, 'device': MANAGER.device.type}


@app.post('/api/cancel')
def cancel():
    with _active_lock:
        if _active_cancel is not None:
            _active_cancel.set()
    return {'cancelled': True}


@app.post('/api/stream/sample')
async def api_sample(request: Request, req: SampleRequest):
    return _sse_stream(
        request,
        stream_sampling,
        ckpt_id=req.ckpt_id,
        sampler=req.sampler,
        steps=req.steps,
        eta=req.eta,
        spacing=req.spacing,
        seed=req.seed,
        batch_size=req.batch_size,
    )


@app.post('/api/stream/slerp')
async def api_slerp(request: Request, req: SlerpRequest):
    return _sse_stream(
        request,
        stream_slerp,
        ckpt_id=req.ckpt_id,
        seed_a=req.seed_a,
        seed_b=req.seed_b,
        n_frames=req.n_frames,
        steps=req.steps,
        spacing=req.spacing,
    )


@app.post('/api/stream/reconstruct')
async def api_reconstruct(request: Request, req: ReconstructRequest):
    image_bytes = None
    if req.image_b64:
        raw = req.image_b64.split(',', 1)[-1]
        image_bytes = base64.b64decode(raw)

    return _sse_stream(
        request,
        stream_ode_reconstruction,
        ckpt_id=req.ckpt_id,
        steps=req.steps,
        spacing=req.spacing,
        seed=req.seed,
        image_bytes=image_bytes,
    )


def _pick_free_port(host: str, preferred: int, max_tries: int = 20) -> int:
    """Return `preferred` if available, otherwise the next bindable port."""
    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _open_browser_when_ready(host: str, port: int) -> None:
    """Wait until uvicorn starts listening, then open the web UI in the default browser."""
    url = f'http://{host}:{port}'
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CelebA-64 Diffusion Live Web Demo')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-browser', action='store_true', help='Do not auto-open browser')
    args = parser.parse_args()

    port = _pick_free_port(args.host, args.port)
    if port != args.port:
        print(f'[demo] Port {args.port} is in use; switching to http://{args.host}:{port}', flush=True)
    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, port),
            daemon=True,
        ).start()

    uvicorn.run(app, host=args.host, port=port, reload=False)
