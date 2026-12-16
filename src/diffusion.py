"""Noise schedule, training loss, DDPM/DDIM samplers, SLERP, VLB NLL and DDIM reconstruction."""
import math

import torch
import torch.nn.functional as F


def make_betas(cfg):
    if cfg.schedule == 'linear':
        return torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timesteps, dtype=torch.float64)
    if cfg.schedule == 'cosine':  # Nichol & Dhariwal 2021
        s = 0.008
        t = torch.linspace(0, 1, cfg.timesteps + 1, dtype=torch.float64)
        alpha_bar = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        return (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(0, 0.999)
    raise ValueError(f"Unknown schedule '{cfg.schedule}'")


def slerp(v0, v1, alpha):
    """Spherical linear interpolation (DDIM Appendix D.5, Eq. 67) over batched tensors."""
    flat0 = v0.flatten(1)
    flat1 = v1.flatten(1)
    dot = (flat0 * flat1).sum(dim=1)
    norm = (flat0.norm(dim=1) * flat1.norm(dim=1)).clamp(min=1e-12)
    cos_theta = (dot / norm).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta)

    a = torch.as_tensor(alpha, device=v0.device, dtype=v0.dtype)
    if a.ndim == 0:
        a = a.expand(v0.shape[0])
    lerp_w0 = 1.0 - a
    lerp_w1 = a
    safe = sin_theta > 1e-6
    denom = torch.where(safe, sin_theta, torch.ones_like(sin_theta))
    w0 = torch.where(safe, torch.sin((1.0 - a) * theta) / denom, lerp_w0)
    w1 = torch.where(safe, torch.sin(a * theta) / denom, lerp_w1)

    view = (-1,) + (1,) * (v0.ndim - 1)
    return w0.view(view) * v0 + w1.view(view) * v1


def _approx_standard_normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _discretized_gaussian_log_likelihood(x, means, log_scales):
    """Log-likelihood (nats) of discrete uint8 images scaled to [-1, 1] (DDPM Eq. 13)."""
    centered = x - means
    inv_stdv = torch.exp(-log_scales)
    plus_in = inv_stdv * (centered + 1.0 / 255.0)
    cdf_plus = _approx_standard_normal_cdf(plus_in)
    min_in = inv_stdv * (centered - 1.0 / 255.0)
    cdf_min = _approx_standard_normal_cdf(min_in)
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    log_probs = torch.where(
        x < -0.999,
        log_cdf_plus,
        torch.where(x > 0.999, log_one_minus_cdf_min, torch.log(cdf_delta.clamp(min=1e-12))),
    )
    return log_probs


class Diffusion:
    def __init__(self, cfg, device):
        betas = make_betas(cfg)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
        posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        self.timesteps = cfg.timesteps
        self.schedule = cfg.schedule
        self.legacy = cfg.legacy_ckpt
        self.device = device
        self.betas = betas.float().to(device)
        self.alphas = alphas.float().to(device)
        self.alpha_bar = alpha_bar.float().to(device)
        self.alpha_bar_prev = alpha_bar_prev.float().to(device)
        self.posterior_var = posterior_var.float().to(device)
        # DDPM clips posterior_var[0] to beta[0] (= posterior_var[1] or beta[0]) for L_0 / KL log-var
        self.posterior_log_var_clipped = torch.log(
            torch.cat([betas[:1], posterior_var[1:]]).clamp(min=1e-20)
        ).float().to(device)
        self.posterior_mean_coef1 = (betas * alpha_bar_prev.sqrt() / (1.0 - alpha_bar)).float().to(device)
        self.posterior_mean_coef2 = ((1.0 - alpha_bar_prev) * alphas.sqrt() / (1.0 - alpha_bar)).float().to(device)

    def q_sample(self, x0, t, noise):
        a_bar = self.alpha_bar[t].view(-1, 1, 1, 1)
        return a_bar.sqrt() * x0 + (1.0 - a_bar).sqrt() * noise

    def _model_eps(self, model, x, t_int):
        t_batch = torch.full((x.shape[0],), t_int, device=x.device, dtype=torch.long)
        with torch.autocast(x.device.type, enabled=x.device.type == 'cuda'):
            eps = model(x, t_batch)
        return eps.float()

    def loss(self, model, x0):
        """L_simple from DDPM Algorithm 1."""
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred.float(), noise)

    def _predict(self, model, x, t, a_bar, clip_denoised=False):
        """Predict x0 and epsilon; only clamp x0 when clip_denoised=True (DDPM)."""
        eps = self._model_eps(model, x, t)
        x0 = (x - (1.0 - a_bar).sqrt() * eps) / a_bar.sqrt()
        if clip_denoised:
            x0 = x0.clamp(-1.0, 1.0)
            eps = (x - a_bar.sqrt() * x0) / (1.0 - a_bar).sqrt()
        return x0, eps

    def _timestep_sequence(self, steps, spacing):
        """DDIM sub-sequence tau (linear: App. D.2; cosine: Improved DDPM Sec. 4 constant stride)."""
        if steps <= 0:
            raise ValueError(f'steps must be positive, got {steps}')
        if steps >= self.timesteps:
            return list(range(self.timesteps - 1, -1, -1))
        if steps == 1:
            return [0 if self.schedule == 'cosine' else self.timesteps - 1]

        if self.schedule == 'cosine':
            # Improved DDPM Sec. 4 & Footnote 1: stop before t=T-1 (alpha_bar ~ 0) and avoid quad
            c = self.timesteps / steps
            seq = [int(math.floor(c * i)) for i in range(steps)]
            return list(reversed(seq))

        last = self.timesteps - 1
        if spacing in ('linear', 'uniform'):
            c = last / (steps - 1)
            seq = [int(math.floor(c * i)) for i in range(steps)]
        elif spacing == 'quad':
            c = last / ((steps - 1) ** 2)
            seq = []
            prev = -1
            for i in range(steps):
                val = int(math.floor(c * (i ** 2)))
                if val <= prev:
                    val = prev + 1
                seq.append(val)
                prev = val
        else:
            raise ValueError(f"Unknown spacing '{spacing}'. Choose 'linear' or 'quad'.")
        return list(reversed(seq))

    @torch.no_grad()
    def sample(self, model, shape, sampler='ddim', steps=100, eta=0.0, spacing='linear',
               clip_denoised=None, generator=None, keep=0, x_T=None):
        """Generate images in [-1, 1].

        sampler='ddpm': all T steps with sigma_t^2 = beta_t and clipped x0.
        sampler='ddim': sub-sequence of `steps` with eta in R>=0 or eta='hat' (DDIM App. D.3).
        """
        def noise():
            return torch.randn(shape, generator=generator).to(self.device)

        if clip_denoised is None:
            clip_denoised = (sampler == 'ddpm' or self.schedule == 'cosine' or self.legacy)

        x = x_T.to(self.device) if x_T is not None else noise()
        if sampler == 'ddpm':
            seq = list(range(self.timesteps - 1, -1, -1))
        elif sampler == 'ddim':
            seq = self._timestep_sequence(steps, spacing)
        else:
            raise ValueError(f"Unknown sampler '{sampler}'")

        eta_str = str(eta).lower()
        is_hat = eta_str in ('hat', 'sigma_hat')
        eta_val = 1.0 if is_hat else float(eta)

        keep_at = set(torch.linspace(0, len(seq) - 1, keep).round().long().tolist()) if keep else set()
        frames = []
        one = torch.ones((), device=self.device)
        for i, t in enumerate(seq):
            a_bar = self.alpha_bar[t]
            a_bar_prev = self.alpha_bar[seq[i + 1]] if i + 1 < len(seq) else one
            x0, eps = self._predict(model, x, t, a_bar, clip_denoised=clip_denoised)

            if sampler == 'ddpm':
                beta, alpha = self.betas[t], self.alphas[t]
                x = (a_bar_prev.sqrt() * beta / (1.0 - a_bar)) * x0 \
                    + (alpha.sqrt() * (1.0 - a_bar_prev) / (1.0 - a_bar)) * x
                if t > 0:
                    x = x + beta.sqrt() * noise()
            else:
                sigma_eta = eta_val * ((1.0 - a_bar_prev) / (1.0 - a_bar) * (1.0 - a_bar / a_bar_prev)).sqrt()
                x = a_bar_prev.sqrt() * x0 + (1.0 - a_bar_prev - sigma_eta ** 2).clamp(min=0.0).sqrt() * eps
                if i + 1 < len(seq) and (is_hat or eta_val > 0.0):
                    noise_std = (1.0 - a_bar / a_bar_prev).sqrt() if is_hat else sigma_eta
                    x = x + noise_std * noise()

            if i in keep_at:
                frames.append(x.clone())
        return (x, frames) if keep else x

    @torch.no_grad()
    def sample_slerp_line(self, model, shape_single, n_pairs=4, n_interp=8, steps=100,
                          spacing='linear', generator=None):
        """SLERP interpolation lines in x_T decoded deterministically via DDIM (App. D.5)."""
        c, h, w = shape_single
        z0 = torch.randn((n_pairs, c, h, w), generator=generator).to(self.device)
        z1 = torch.randn((n_pairs, c, h, w), generator=generator).to(self.device)
        alphas = torch.linspace(0.0, 1.0, n_interp, device=self.device)
        latents = torch.cat([slerp(z0, z1, a) for a in alphas], dim=0)
        # Reorder so each row is one pair across interpolation alphas
        latents = latents.view(n_interp, n_pairs, c, h, w).transpose(0, 1).reshape(-1, c, h, w)
        return self.sample(model, latents.shape, sampler='ddim', steps=steps, eta=0.0,
                           spacing=spacing, x_T=latents)

    @torch.no_grad()
    def sample_slerp_grid(self, model, shape_single, size=8, steps=100,
                          spacing='linear', generator=None):
        """2D SLERP grid between 4 corner latents decoded via DDIM (DDIM App. D.5)."""
        c, h, w = shape_single
        corners = torch.randn((4, c, h, w), generator=generator).to(self.device)
        z00, z01, z10, z11 = corners[0:1], corners[1:2], corners[2:3], corners[3:4]
        alphas = torch.linspace(0.0, 1.0, size, device=self.device)
        rows = []
        for ay in alphas:
            left = slerp(z00, z10, ay)
            right = slerp(z01, z11, ay)
            row = torch.cat([slerp(left, right, ax) for ax in alphas], dim=0)
            rows.append(row)
        latents = torch.cat(rows, dim=0)
        return self.sample(model, latents.shape, sampler='ddim', steps=steps, eta=0.0,
                           spacing=spacing, x_T=latents)

    @torch.no_grad()
    def ddim_reconstruct_mse(self, model, x0, steps=100, spacing='linear'):
        """Encode x0 -> x_T with reversed DDIM ODE (Eq. 13) and decode back; return MSE in [0, 1]."""
        asc = list(reversed(self._timestep_sequence(steps, spacing)))
        x = x0.clone()
        for i in range(len(asc) - 1):
            t, t_next = asc[i], asc[i + 1]
            a_bar = self.alpha_bar[t]
            a_bar_next = self.alpha_bar[t_next]
            eps = self._model_eps(model, x, t)
            coeff_next = ((1.0 - a_bar_next) / a_bar_next).sqrt()
            coeff_cur = ((1.0 - a_bar) / a_bar).sqrt()
            x = a_bar_next.sqrt() * (x / a_bar.sqrt() + (coeff_next - coeff_cur) * eps)

        x_rec = self.sample(model, x.shape, sampler='ddim', steps=steps, eta=0.0,
                            spacing=spacing, clip_denoised=None, x_T=x)
        x_rec_01 = (x_rec.clamp(-1.0, 1.0) + 1.0) * 0.5
        x0_01 = (x0 + 1.0) * 0.5
        return F.mse_loss(x_rec_01, x0_01).item()

    @torch.no_grad()
    def vlb_and_rate_distortion(self, model, x0, report_every=100):
        """Variational lower bound NLL (bits/dim) and DDPM Table 4 Rate-Distortion curve."""
        bsz = x0.shape[0]
        dims = x0[0].numel()
        nats_to_bits = 1.0 / (dims * math.log(2.0))
        x0_255 = (x0 + 1.0) * 127.5

        # Prior term L_T = D_KL(q(x_T | x_0) || N(0, I))
        a_last = self.alpha_bar[-1]
        mean_T = a_last.sqrt() * x0
        var_T = 1.0 - a_last
        kl_T = 0.5 * (mean_T.pow(2) + var_T - 1.0 - torch.log(var_T.clamp(min=1e-20)))
        cum_rate_nats = kl_T.flatten(1).sum(dim=1)
        l0_nats = torch.zeros_like(cum_rate_nats)
        rd_curve = []

        # Reverse order: t = T-1 down to 0 (paper reverse time T-t+1 from 1 to T)
        for t_int in range(self.timesteps - 1, -1, -1):
            t_tensor = torch.full((bsz,), t_int, device=self.device, dtype=torch.long)
            noise = torch.randn_like(x0)
            x_t = self.q_sample(x0, t_tensor, noise)
            eps = self._model_eps(model, x_t, t_int)
            a_bar = self.alpha_bar[t_int]
            x0_hat = ((x_t - (1.0 - a_bar).sqrt() * eps) / a_bar.sqrt()).clamp(-1.0, 1.0)
            model_mean = self.posterior_mean_coef1[t_int] * x0_hat + self.posterior_mean_coef2[t_int] * x_t
            model_log_var = self.posterior_log_var_clipped[t_int]

            if t_int == 0:
                log_probs = _discretized_gaussian_log_likelihood(x0, model_mean, 0.5 * model_log_var)
                l0_nats = -log_probs.flatten(1).sum(dim=1)
            else:
                true_mean = self.posterior_mean_coef1[t_int] * x0 + self.posterior_mean_coef2[t_int] * x_t
                true_log_var = self.posterior_log_var_clipped[t_int]
                kl = 0.5 * (
                    model_log_var - true_log_var
                    + torch.exp(true_log_var - model_log_var) - 1.0
                    + ((true_mean - model_mean) ** 2) * torch.exp(-model_log_var)
                )
                cum_rate_nats = cum_rate_nats + kl.flatten(1).sum(dim=1)

            rev_step = self.timesteps - t_int
            if report_every and (rev_step % report_every == 0 or rev_step == self.timesteps):
                x0_hat_255 = (x0_hat + 1.0) * 127.5
                rmse_255 = ((x0_hat_255 - x0_255) ** 2).flatten(1).mean(dim=1).sqrt().mean().item()
                rate_bpd = (cum_rate_nats * nats_to_bits).mean().item()
                rd_curve.append({
                    'reverse_step': rev_step,
                    'rate_bpd': rate_bpd,
                    'distortion_rmse': rmse_255,
                })

        total_bpd = ((cum_rate_nats + l0_nats) * nats_to_bits).mean().item()
        return total_bpd, rd_curve

    @torch.no_grad()
    def vlb_bpd(self, model, x0, t_chunk=50):
        """Variational lower bound NLL in bits/dim (DDPM Eq. 5, 12, 13, 22)."""
        bpd, _ = self.vlb_and_rate_distortion(model, x0)
        return bpd
