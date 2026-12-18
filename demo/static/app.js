const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  sampler: 'ddim',
  batchSize: 1,
  reconSource: 'seed',
  frames: [],
  replayTimer: null,
  activeAbort: null,
  jobSeq: 0,
};

async function init() {
  try {
    const res = await fetch('/api/checkpoints');
    const data = await res.json();
    const sel = $('#ckptSelect');
    sel.innerHTML = '';
    data.checkpoints.forEach((c) => {
      const opt = document.createElement('option');
      opt.value = c.id;
      opt.textContent = `${c.run}/${c.file} (${c.size_mb} MB)`;
      sel.appendChild(opt);
    });
    $('#devicePill').textContent = `Device: ${data.device.toUpperCase()}`;
  } catch (err) {
    $('#devicePill').textContent = 'No Checkpoints';
    $('#sampleStatus').textContent = `Error loading checkpoints: ${err.message}`;
  }
}

// Tabs
$$('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    $$('.tab').forEach((b) => b.classList.remove('active'));
    $$('.panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    $(`#tab-${btn.dataset.tab}`).classList.add('active');
  });
});

// Segmented controls
function wireSegmented(groupSel, onChange) {
  $$(groupSel + ' .seg').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$(groupSel + ' .seg').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      onChange(btn.dataset.val);
    });
  });
}

wireSegmented('#samplerGroup', (val) => {
  state.sampler = val;
  const isDdpm = val === 'ddpm';
  $('#stepsField').classList.toggle('hidden', isDdpm);
  $('#etaField').classList.toggle('hidden', isDdpm);
  $('#sampleStatus').textContent = isDdpm
    ? 'DDPM selected: 1000 stochastic reverse steps (streams every 10 steps; ~3 min on CPU).'
    : 'DDIM selected: fast ODE/non-Markovian sampling.';
});

wireSegmented('#batchGroup', (val) => {
  state.batchSize = Number(val);
});

wireSegmented('#reconSourceGroup', (val) => {
  state.reconSource = val;
  $('#reconSeedField').classList.toggle('hidden', val !== 'seed');
  $('#reconUploadField').classList.toggle('hidden', val !== 'upload');
});

// Sliders & chips
$('#stepsRange').addEventListener('input', (e) => {
  $('#stepsVal').textContent = e.target.value;
  $$('.chip').forEach((c) => c.classList.toggle('active', c.dataset.steps === e.target.value));
});
$$('.chip').forEach((c) => {
  c.addEventListener('click', () => {
    $('#stepsRange').value = c.dataset.steps;
    $('#stepsVal').textContent = c.dataset.steps;
    $$('.chip').forEach((x) => x.classList.toggle('active', x === c));
  });
});
$('#etaRange').addEventListener('input', (e) => {
  $('#etaVal').textContent = Number(e.target.value).toFixed(2);
});
$('#slerpFrames').addEventListener('input', (e) => { $('#slerpFramesVal').textContent = e.target.value; });
$('#slerpSteps').addEventListener('input', (e) => { $('#slerpStepsVal').textContent = e.target.value; });
$('#reconSteps').addEventListener('input', (e) => { $('#reconStepsVal').textContent = e.target.value; });

const randSeed = () => Math.floor(Math.random() * 99999);
$('#randSeedBtn').addEventListener('click', () => { $('#seedInput').value = randSeed(); });
$('#randSlerpABtn').addEventListener('click', () => { $('#slerpSeedA').value = randSeed(); });
$('#randSlerpBBtn').addEventListener('click', () => { $('#slerpSeedB').value = randSeed(); });
$('#randReconSeedBtn').addEventListener('click', () => { $('#reconSeed').value = randSeed(); });

// Generic POST + SSE ReadableStream reader
function _dispatchSseChunk(part, onEvent) {
  const line = part.split('\n').find((l) => l.startsWith('data: '));
  if (line) {
    onEvent(JSON.parse(line.slice(6)));
  }
}

async function streamPost(url, body, onEvent, onDone) {
  const seq = ++state.jobSeq;
  if (state.activeAbort) {
    state.activeAbort.abort();
  }
  const ctrl = new AbortController();
  state.activeAbort = ctrl;

  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        if (state.jobSeq !== seq) return;
        _dispatchSseChunk(part, onEvent);
      }
    }
    if (buf.trim() && state.jobSeq === seq) {
      _dispatchSseChunk(buf, onEvent);
    }
  } catch (err) {
    if (err.name !== 'AbortError' && state.jobSeq === seq) {
      onEvent({ type: 'error', message: err.message });
    }
  } finally {
    if (state.activeAbort === ctrl) state.activeAbort = null;
    if (state.jobSeq === seq) onDone();
  }
}

async function cancelActiveJob() {
  state.jobSeq += 1;
  if (state.activeAbort) {
    state.activeAbort.abort();
    state.activeAbort = null;
  }
  try { await fetch('/api/cancel', { method: 'POST', keepalive: true }); } catch (_) {}
  $('#runSampleBtn').disabled = false;
  $('#stopSampleBtn').disabled = true;
  $('#runSlerpBtn').disabled = false;
  $('#stopSlerpBtn').disabled = true;
  $('#runReconBtn').disabled = false;
  $('#stopReconBtn').disabled = true;
}

// ==================== TAB 1: SAMPLE ====================
function stopReplayTimer() {
  if (state.replayTimer) {
    clearInterval(state.replayTimer);
    state.replayTimer = null;
    $('#playReplayBtn').textContent = 'Play Replay';
  }
}

function showImg(imgEl, phEl, b64) {
  imgEl.src = `data:image/png;base64,${b64}`;
  imgEl.classList.add('visible');
  phEl.classList.add('hidden');
}

function renderReplayFrame(idx) {
  const f = state.frames[idx];
  if (!f) return;
  showImg($('#xtImg'), $('#xtPlaceholder'), f.xt_b64);
  showImg($('#x0Img'), $('#x0Placeholder'), f.x0_hat_b64);
  $('#xtBadge').textContent = `t = ${f.t}`;
  $('#x0Badge').textContent = `Step ${f.step} / ${f.total_steps}`;
  $('#statProgress').textContent = `${f.step} / ${f.total_steps}`;
  $('#statT').textContent = f.t;
  $('#statAlphaBar').textContent = f.alpha_bar.toFixed(4);
  $('#statSnr').textContent = f.snr.toFixed(2);
  $('#snrSignalBar').style.width = `${Math.round(Math.sqrt(f.alpha_bar) * 100)}%`;
  $('#replayScrubber').value = idx;
  $('#replayLabel').textContent = `${idx + 1} / ${state.frames.length}`;
}

$('#replayScrubber').addEventListener('input', (e) => {
  stopReplayTimer();
  renderReplayFrame(Number(e.target.value));
});

$('#playReplayBtn').addEventListener('click', () => {
  if (state.replayTimer) {
    stopReplayTimer();
    return;
  }
  if (!state.frames.length) return;
  let idx = Number($('#replayScrubber').value);
  if (idx >= state.frames.length - 1) idx = 0;
  $('#playReplayBtn').textContent = 'Pause';
  state.replayTimer = setInterval(() => {
    renderReplayFrame(idx);
    idx += 1;
    if (idx >= state.frames.length) {
      stopReplayTimer();
    }
  }, 120);
});

$('#runSampleBtn').addEventListener('click', () => {
  stopReplayTimer();
  state.frames = [];
  $('#runSampleBtn').disabled = true;
  $('#stopSampleBtn').disabled = false;
  $('#playReplayBtn').disabled = true;
  $('#replayScrubber').disabled = true;
  $('#downloadPngBtn').classList.add('disabled');
  $('#sampleStatus').textContent = 'Loading model & initializing noise x_T…';

  const payload = {
    ckpt_id: $('#ckptSelect').value || null,
    sampler: state.sampler,
    steps: Number($('#stepsRange').value),
    eta: Number($('#etaRange').value),
    spacing: 'linear',
    seed: Number($('#seedInput').value || 0),
    batch_size: state.batchSize,
  };

  streamPost('/api/stream/sample', payload, (ev) => {
    if (ev.type === 'meta') {
      showImg($('#xtImg'), $('#xtPlaceholder'), ev.xt_b64);
      $('#sampleStatus').textContent = `Running ${ev.sampler.toUpperCase()} (${ev.schedule}, step ${ev.ckpt_step.toLocaleString()}) on ${ev.device.toUpperCase()}…`;
      $('#statProgress').textContent = `0 / ${ev.total_steps}`;
    } else if (ev.type === 'step') {
      state.frames.push(ev);
      renderReplayFrame(state.frames.length - 1);
      $('#statSpeed').textContent = `${ev.elapsed_s}s (${ev.nfe_per_s} NFE/s)`;
      $('#replayScrubber').max = state.frames.length - 1;
      $('#replayScrubber').value = state.frames.length - 1;
      $('#replayLabel').textContent = `${state.frames.length} / ${state.frames.length}`;
    } else if (ev.type === 'done') {
      showImg($('#x0Img'), $('#x0Placeholder'), ev.final_b64);
      const url = `data:image/png;base64,${ev.final_b64}`;
      $('#downloadPngBtn').href = url;
      $('#downloadPngBtn').classList.remove('disabled');
      $('#playReplayBtn').disabled = state.frames.length === 0;
      $('#replayScrubber').disabled = state.frames.length === 0;
      $('#sampleStatus').textContent = `Completed in ${ev.elapsed_s}s. Scrub the timeline below to inspect every denoising step.`;
    } else if (ev.type === 'cancelled') {
      $('#sampleStatus').textContent = 'Generation stopped.';
    } else if (ev.type === 'error') {
      $('#sampleStatus').textContent = `Error: ${ev.message}`;
    }
  }, () => {
    $('#runSampleBtn').disabled = false;
    $('#stopSampleBtn').disabled = true;
  });
});

$('#stopSampleBtn').addEventListener('click', cancelActiveJob);

// ==================== TAB 2: SLERP ====================
$('#runSlerpBtn').addEventListener('click', () => {
  $('#runSlerpBtn').disabled = true;
  $('#stopSlerpBtn').disabled = false;
  $('#slerpCards').classList.add('hidden');
  $('#slerpCards').innerHTML = '';
  $('#slerpPlaceholder').classList.remove('hidden');
  $('#slerpStripImg').classList.remove('visible');
  $('#slerpStatus').textContent = 'Running SLERP + deterministic DDIM decoding…';

  const payload = {
    ckpt_id: $('#ckptSelect').value || null,
    seed_a: Number($('#slerpSeedA').value || 0),
    seed_b: Number($('#slerpSeedB').value || 0),
    n_frames: Number($('#slerpFrames').value),
    steps: Number($('#slerpSteps').value),
    spacing: 'linear',
  };

  streamPost('/api/stream/slerp', payload, (ev) => {
    if (ev.type === 'meta') {
      $('#slerpBadge').textContent = `0 / ${ev.total_steps}`;
    } else if (ev.type === 'step') {
      showImg($('#slerpStripImg'), $('#slerpPlaceholder'), ev.strip_b64);
      $('#slerpBadge').textContent = `Step ${ev.step}/${ev.total_steps} (t=${ev.t}) · ${ev.elapsed_s}s`;
    } else if (ev.type === 'done') {
      $('#slerpStripImg').classList.remove('visible');
      const cards = $('#slerpCards');
      cards.innerHTML = '';
      ev.frames_b64.forEach((b64, i) => {
        const div = document.createElement('div');
        div.className = 'slerp-item';
        div.innerHTML = `<img src="data:image/png;base64,${b64}" alt="alpha=${ev.alphas[i]}" /><span class="mono">α = ${ev.alphas[i].toFixed(2)}</span>`;
        cards.appendChild(div);
      });
      cards.classList.remove('hidden');
      $('#slerpBadge').textContent = `Done in ${ev.elapsed_s}s`;
      $('#slerpStatus').textContent = `Decoded ${ev.frames_b64.length} faces along the spherical arc in ${ev.elapsed_s}s.`;
    } else if (ev.type === 'cancelled') {
      $('#slerpStatus').textContent = 'SLERP cancelled.';
    } else if (ev.type === 'error') {
      $('#slerpStatus').textContent = `Error: ${ev.message}`;
    }
  }, () => {
    $('#runSlerpBtn').disabled = false;
    $('#stopSlerpBtn').disabled = true;
  });
});

$('#stopSlerpBtn').addEventListener('click', cancelActiveJob);

// ==================== TAB 3: ODE RECONSTRUCTION ====================
function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(fr.result);
    fr.onerror = reject;
    fr.readAsDataURL(file);
  });
}

$('#runReconBtn').addEventListener('click', async () => {
  let imageB64 = null;
  if (state.reconSource === 'upload') {
    const file = $('#reconFile').files[0];
    if (!file) {
      $('#reconStatus').textContent = 'Please select an image file first (or switch to Generated Seed).';
      return;
    }
    imageB64 = await readFileAsDataUrl(file);
  }

  $('#runReconBtn').disabled = true;
  $('#stopReconBtn').disabled = false;
  $('#reconMse').textContent = '—';
  $('#reconPsnr').textContent = '—';
  $('#reconElapsed').textContent = '—';
  $('#reconPhase').textContent = 'Preparing x_0…';
  $('#reconStatus').textContent = 'Starting Probability Flow ODE inversion…';

  const payload = {
    ckpt_id: $('#ckptSelect').value || null,
    steps: Number($('#reconSteps').value),
    spacing: 'linear',
    seed: Number($('#reconSeed').value || 0),
    image_b64: imageB64,
  };

  streamPost('/api/stream/reconstruct', payload, (ev) => {
    if (ev.type === 'meta') {
      showImg($('#reconOrigImg'), $('#reconOrigPlaceholder'), ev.x0_b64);
      $('#reconSourceBadge').textContent = ev.source_label;
      $('#reconPhase').textContent = `Encoding x_0 → x_T (0/${ev.total_encode})`;
    } else if (ev.type === 'encode_step') {
      showImg($('#reconLatentImg'), $('#reconLatentPlaceholder'), ev.latent_b64);
      $('#reconLatentBadge').textContent = `Encode ${ev.step}/${ev.total} (t=${ev.t})`;
      $('#reconPhase').textContent = `Encoding x_0 → x_T (${ev.step}/${ev.total})`;
      $('#reconElapsed').textContent = `${ev.elapsed_s}s`;
    } else if (ev.type === 'decode_step') {
      showImg($('#reconOutImg'), $('#reconOutPlaceholder'), ev.recon_b64);
      $('#reconOutBadge').textContent = `Decode ${ev.step}/${ev.total} (t=${ev.t})`;
      $('#reconPhase').textContent = `Decoding x_T → x̂_0 (${ev.step}/${ev.total})`;
      $('#reconElapsed').textContent = `${ev.elapsed_s}s`;
    } else if (ev.type === 'done') {
      showImg($('#reconOrigImg'), $('#reconOrigPlaceholder'), ev.x0_b64);
      showImg($('#reconLatentImg'), $('#reconLatentPlaceholder'), ev.latent_b64);
      showImg($('#reconOutImg'), $('#reconOutPlaceholder'), ev.recon_b64);
      $('#reconPhase').textContent = 'Completed';
      $('#reconMse').textContent = ev.mse.toFixed(6);
      $('#reconPsnr').textContent = `${ev.psnr.toFixed(2)} dB`;
      $('#reconElapsed').textContent = `${ev.elapsed_s}s`;
      $('#reconStatus').textContent = `ODE inversion + reconstruction finished in ${ev.elapsed_s}s (MSE = ${ev.mse.toFixed(6)}).`;
    } else if (ev.type === 'cancelled') {
      $('#reconPhase').textContent = 'Cancelled';
      $('#reconStatus').textContent = 'ODE reconstruction stopped.';
    } else if (ev.type === 'error') {
      $('#reconPhase').textContent = 'Error';
      $('#reconStatus').textContent = `Error: ${ev.message}`;
    }
  }, () => {
    $('#runReconBtn').disabled = false;
    $('#stopReconBtn').disabled = true;
  });
});

$('#stopReconBtn').addEventListener('click', cancelActiveJob);

init();
