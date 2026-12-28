"""Sampling: integrate from noise (t = 1) to data (t = 0).

All samplers call the network as model(x, t, cond) and work with any
schedule and any prediction type, via paths.to_x0_eps.

Mirrored in site/js/core/samplers.js. Keep names and formulas in sync.
"""

import torch

from .paths import add_noise, coefficients, to_velocity, to_x0_eps

# Sampling starts at t = 1, except for eps-prediction: there x_0 is recovered
# as (x_t - sigma eps) / alpha, which is undefined at alpha_1 = 0 and amplifies
# the error of eps by 1 / alpha close to it. Measured on the image model
# (cosine schedule, 30 steps): digit accuracy 0.69 from t = 0.99, 0.84 from 0.98.
T_START = {"v": 1.0, "x0": 1.0, "eps": 0.98}


# [snippet:guided]
def guided(model, x, t, cond=None, null=None, guidance=1.0):
    """Network prediction with classifier-free guidance.

    guidance = 0 is the unconditional model, 1 the conditional model, and
    values above 1 extrapolate from the unconditional prediction past the
    conditional one.
    """
    if cond is None or guidance == 1.0:
        return model(x, t, cond)
    pred_cond = model(x, t, cond)
    pred_null = model(x, t, torch.full_like(cond, null))
    return pred_null + guidance * (pred_cond - pred_null)
# [/snippet]


# [snippet:step]
def step(schedule, x0, eps, t, s, eta=0.0):
    """Move from time t to an earlier time s, given estimates of x_0 and eps at t.

    eta = 0 re-noises the x_0 estimate with the *same* eps, to the lower
    level s: x_s = alpha_s x_0 + sigma_s eps. This is the DDIM step. It is
    deterministic, and for the linear schedule it is exactly an Euler step
    x_s = x_t + (s - t) v of the ODE dx/dt = v.

    eta = 1 replaces a fraction of eps by fresh noise: the fraction of the
    noise in x_t that the forward process added between s and t. This
    samples the posterior q(x_s | x_t, x_0), the DDPM (ancestral) step.
    """
    alpha_t, sigma_t = coefficients(schedule, t, x0)
    alpha_s, sigma_s = coefficients(schedule, s, x0)
    # Standard deviation of the fresh noise; zero when s = 0.
    ratio = (alpha_t * sigma_s) / (alpha_s * sigma_t)
    tau = eta * sigma_s * torch.sqrt((1 - ratio**2).clamp(min=0))
    noise = torch.randn_like(x0)
    return alpha_s * x0 + torch.sqrt((sigma_s**2 - tau**2).clamp(min=0)) * eps + tau * noise
# [/snippet]


# [snippet:sample]
@torch.no_grad()
def sample(model, schedule, pred_type, x, steps=50, cond=None, null=None,
           guidance=1.0, eta=0.0, t_start=None):
    """Generate samples from x ~ N(0, I) with `steps` network evaluations
    (twice as many with guidance)."""
    t_start = T_START[pred_type] if t_start is None else t_start
    times = torch.linspace(t_start, 0, steps + 1, device=x.device, dtype=x.dtype)
    for t, s in zip(times[:-1], times[1:]):
        t, s = t.expand(x.shape[0]), s.expand(x.shape[0])
        pred = guided(model, x, t, cond, null, guidance)
        x0, eps = to_x0_eps(schedule, pred_type, pred, x, t)
        x = step(schedule, x0, eps, t, s, eta)
    return x
# [/snippet]


# [snippet:sample_heun]
@torch.no_grad()
def sample_heun(model, schedule, pred_type, x, steps=25, cond=None, null=None,
                guidance=1.0, t_start=None):
    """Heun's second-order method on the ODE dx/dt = v(x, t).

    Each step costs two network evaluations (the last one costs one), so
    compare it with `sample` at twice the number of steps.
    """
    t_start = T_START[pred_type] if t_start is None else t_start
    times = torch.linspace(t_start, 0, steps + 1, device=x.device, dtype=x.dtype)
    for t, s in zip(times[:-1], times[1:]):
        dt = s - t
        t, s = t.expand(x.shape[0]), s.expand(x.shape[0])
        pred = guided(model, x, t, cond, null, guidance)
        if s[0] > 0:  # Euler step, then average the slopes at both ends
            v = to_velocity(schedule, pred_type, pred, x, t)
            x_euler = x + dt * v
            pred_s = guided(model, x_euler, s, cond, null, guidance)
            x = x + dt * 0.5 * (v + to_velocity(schedule, pred_type, pred_s, x_euler, s))
        else:  # the velocity may be singular at t = 0: finish with the step of `sample`
            x0, eps = to_x0_eps(schedule, pred_type, pred, x, t)
            x = step(schedule, x0, eps, t, s)
    return x
# [/snippet]


# [snippet:sdedit]
@torch.no_grad()
def sdedit(model, schedule, pred_type, image, strength, steps=50, **kwargs):
    """Image-to-image without retraining (SDEdit): noise a given image to
    t = strength, then sample from there. Small strength keeps the image,
    strength 1 ignores it. Requires 0 < strength <= 1. `steps` counts the
    steps of the full trajectory; only the part below `strength` is run."""
    t_start = min(strength, T_START[pred_type])
    t = torch.full((image.shape[0],), t_start, device=image.device, dtype=image.dtype)
    x = add_noise(schedule, image, torch.randn_like(image), t)
    steps = max(1, int(steps * strength + 0.5))
    return sample(model, schedule, pred_type, x, steps, t_start=t_start, **kwargs)
# [/snippet]


# [snippet:inpaint]
@torch.no_grad()
def inpaint(model, schedule, pred_type, image, mask, steps=50, cond=None, null=None,
            guidance=1.0, eta=1.0):
    """Inpainting without retraining: generate where mask = 1, keep `image`
    where mask = 0. After every step the known region is overwritten with
    the given image, noised to the current level."""
    t_start = T_START[pred_type]
    times = torch.linspace(t_start, 0, steps + 1, device=image.device, dtype=image.dtype)
    x = torch.randn_like(image)
    for t, s in zip(times[:-1], times[1:]):
        t, s = t.expand(x.shape[0]), s.expand(x.shape[0])
        pred = guided(model, x, t, cond, null, guidance)
        x0, eps = to_x0_eps(schedule, pred_type, pred, x, t)
        x = step(schedule, x0, eps, t, s, eta)
        known = add_noise(schedule, image, torch.randn_like(image), s)
        x = mask * x + (1 - mask) * known
    return x
# [/snippet]
