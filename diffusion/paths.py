"""Gaussian probability paths.

Every model in this package is built on one forward process,

    x_t = alpha_t * x_0 + sigma_t * eps,      eps ~ N(0, I),

with t in [0, 1], t = 0 at the data and t = 1 at pure noise. A *schedule*
fixes the two coefficient functions alpha_t and sigma_t. Flow matching and
DDPM-style diffusion differ only in this choice (and in what the network is
asked to predict).

Mirrored in site/js/core/paths.js. Keep names and formulas in sync.
"""

import math

import torch


# [snippet:schedules]
class Linear:
    """Rectified flow / flow matching: a straight line from data to noise."""

    def alpha(self, t):
        return 1 - t

    def sigma(self, t):
        return t

    def d_alpha(self, t):
        return -torch.ones_like(t)

    def d_sigma(self, t):
        return torch.ones_like(t)


class Cosine:
    """Variance preserving (alpha^2 + sigma^2 = 1): a quarter circle."""

    def alpha(self, t):
        return torch.cos(0.5 * math.pi * t)

    def sigma(self, t):
        return torch.sin(0.5 * math.pi * t)

    def d_alpha(self, t):
        return -0.5 * math.pi * torch.sin(0.5 * math.pi * t)

    def d_sigma(self, t):
        return 0.5 * math.pi * torch.cos(0.5 * math.pi * t)
# [/snippet]


# [snippet:schedule_ddpm]
class LinearBeta:
    """The DDPM schedule in continuous time. Also variance preserving.

    DDPM defines the forward process by noise rates beta_1..beta_T that grow
    linearly. With beta(t) = b0 + t (b1 - b0) the continuous-time limit is
    alpha_t = exp(-1/2 * integral_0^t beta(s) ds).
    """

    def __init__(self, b0=0.1, b1=20.0):
        self.b0, self.b1 = b0, b1

    def beta(self, t):
        return self.b0 + t * (self.b1 - self.b0)

    def integral(self, t):  # of beta from 0 to t
        return self.b0 * t + 0.5 * (self.b1 - self.b0) * t**2

    def alpha(self, t):
        return torch.exp(-0.5 * self.integral(t))

    def sigma(self, t):  # sqrt(1 - alpha^2), written so that it stays accurate for small t
        return torch.sqrt(-torch.expm1(-self.integral(t)))

    def d_alpha(self, t):
        return -0.5 * self.beta(t) * self.alpha(t)

    def d_sigma(self, t):  # diverges as t -> 0
        return -self.alpha(t) * self.d_alpha(t) / self.sigma(t)
# [/snippet]


SCHEDULES = {"linear": Linear, "cosine": Cosine, "linear_beta": LinearBeta}


def get_schedule(name):
    return SCHEDULES[name]()


# [snippet:add_noise]
def coefficients(schedule, t, x):
    """alpha_t and sigma_t, shaped to broadcast against a batch x of shape (B, ...)."""
    shape = (-1,) + (1,) * (x.ndim - 1)
    return schedule.alpha(t).view(shape), schedule.sigma(t).view(shape)


def d_coefficients(schedule, t, x):
    """Time derivatives of alpha_t and sigma_t, shaped like `coefficients`."""
    shape = (-1,) + (1,) * (x.ndim - 1)
    return schedule.d_alpha(t).view(shape), schedule.d_sigma(t).view(shape)


def add_noise(schedule, x0, eps, t):
    """Sample x_t given x_0: x_t = alpha_t x_0 + sigma_t eps."""
    alpha, sigma = coefficients(schedule, t, x0)
    return alpha * x0 + sigma * eps
# [/snippet]


# [snippet:target]
def target(schedule, pred_type, x0, eps, t):
    """Regression target for a network that predicts `pred_type`."""
    if pred_type == "eps":  # the noise
        return eps
    if pred_type == "x0":  # the clean sample
        return x0
    if pred_type == "v":  # the velocity d x_t / dt (unbounded at t = 0 for LinearBeta)
        d_alpha, d_sigma = d_coefficients(schedule, t, x0)
        return d_alpha * x0 + d_sigma * eps
    raise ValueError(pred_type)
# [/snippet]


# [snippet:to_x0_eps]
def to_x0_eps(schedule, pred_type, pred, x_t, t):
    """Convert a prediction of any type into estimates of both x_0 and eps.

    x_t = alpha x_0 + sigma eps is one linear equation in (x_0, eps). The
    prediction supplies a second one, so the pair can be solved for.
    """
    alpha, sigma = coefficients(schedule, t, x_t)
    if pred_type == "eps":
        eps = pred
        x0 = (x_t - sigma * eps) / alpha  # ill-conditioned as alpha -> 0 (t -> 1)
    elif pred_type == "x0":
        x0 = pred
        eps = (x_t - alpha * x0) / sigma  # ill-conditioned as sigma -> 0 (t -> 0)
    elif pred_type == "v":
        d_alpha, d_sigma = d_coefficients(schedule, t, x_t)
        det = alpha * d_sigma - d_alpha * sigma  # = 1 for Linear, pi/2 for Cosine
        x0 = (d_sigma * x_t - sigma * pred) / det
        eps = (alpha * pred - d_alpha * x_t) / det
    else:
        raise ValueError(pred_type)
    return x0, eps
# [/snippet]


def to_velocity(schedule, pred_type, pred, x_t, t):
    """Convert a prediction of any type into the velocity d x_t / dt."""
    if pred_type == "v":
        return pred
    x0, eps = to_x0_eps(schedule, pred_type, pred, x_t, t)
    d_alpha, d_sigma = d_coefficients(schedule, t, x_t)
    return d_alpha * x0 + d_sigma * eps


def log_snr(schedule, t):
    """log(alpha_t^2 / sigma_t^2): how much signal is left at time t."""
    return 2 * (torch.log(schedule.alpha(t)) - torch.log(schedule.sigma(t)))
