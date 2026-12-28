"""Training: one regression loss for every model in this package.

Mirrored (for the 2D toy model) in site/js/core/train2d.js.
"""

import copy

import torch
import torch.nn.functional as F

from .paths import add_noise, target


# [snippet:sample_time]
def sample_time(n, kind="uniform", device=None):
    """Draw n training times in [0, 1]."""
    if kind == "uniform":
        return torch.rand(n, device=device)
    if kind == "logit_normal":  # concentrates on intermediate noise levels
        return torch.sigmoid(torch.randn(n, device=device))
    raise ValueError(kind)
# [/snippet]


# [snippet:drop_condition]
def drop_condition(cond, null, p):
    """Replace each sample's condition by the null condition with probability p.

    Training on both makes one network a conditional and an unconditional
    model, which is what classifier-free guidance needs at sampling time.
    `null` is a scalar: the extra class index for labels, the padding token
    for text, zero for a conditioning image.
    """
    drop = torch.rand(cond.shape[0], device=cond.device) < p
    drop = drop.view(-1, *[1] * (cond.ndim - 1))
    return torch.where(drop, torch.full_like(cond, null), cond)
# [/snippet]


# [snippet:loss]
def diffusion_loss(model, schedule, pred_type, x0, cond=None, time_sampling="uniform"):
    """Noise a batch to random times and regress the chosen target."""
    t = sample_time(x0.shape[0], time_sampling, x0.device)
    eps = torch.randn_like(x0)
    x_t = add_noise(schedule, x0, eps, t)
    pred = model(x_t, t, cond)
    return F.mse_loss(pred, target(schedule, pred_type, x0, eps, t))
# [/snippet]


# [snippet:ema]
class EMA:
    """Exponential moving average of the weights; samples are drawn from the average.

    The average starts at the initial weights, which keep the weight
    decay**steps: train for several multiples of 1 / (1 - decay) steps.
    """

    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for avg, new in zip(self.model.parameters(), model.parameters()):
            avg.lerp_(new, 1 - self.decay)
# [/snippet]


# [snippet:train_loop]
def train(model, batches, schedule, pred_type, steps, lr=3e-4, null=None, p_drop=0.1,
          time_sampling="uniform", ema_decay=0.999, log_every=500,
          opt=None, ema=None, first_step=1, after_step=None):
    """Train `model` up to step `steps`. `batches()` returns (x0, cond); cond may be None.

    The last four arguments serve long runs (scripts/train_image.py): a restored
    optimizer and average, the step to continue from, and a function called
    after every step that saves checkpoints and returns True to stop.
    """
    opt = opt or torch.optim.Adam(model.parameters(), lr=lr)
    ema = ema or EMA(model, ema_decay)
    for i in range(first_step, steps + 1):
        x0, cond = batches()
        if cond is not None and null is not None:
            cond = drop_condition(cond, null, p_drop)
        loss = diffusion_loss(model, schedule, pred_type, x0, cond, time_sampling)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model)
        if i % log_every == 0:
            print(f"step {i:6d}  loss {loss.item():.4f}", flush=True)
        if after_step is not None and after_step(i):
            break
    return ema.model
# [/snippet]
