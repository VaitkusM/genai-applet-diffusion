"""Identities that every schedule and every prediction type must satisfy."""

import pytest
import torch

from diffusion.paths import SCHEDULES, add_noise, get_schedule, target, to_velocity, to_x0_eps

torch.manual_seed(0)
PRED_TYPES = ["eps", "x0", "v"]


@pytest.mark.parametrize("name", SCHEDULES)
def test_boundary_values(name):
    s = get_schedule(name)
    zero, one = torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    assert torch.allclose(s.alpha(zero), one) and torch.allclose(s.sigma(zero), zero)
    # The DDPM schedule only approaches pure noise: alpha_1 = exp(-5.025) > 0.
    tolerance = 1e-2 if name == "linear_beta" else 1e-12
    assert s.alpha(one).abs().item() < tolerance and (s.sigma(one) - 1).abs().item() < tolerance


@pytest.mark.parametrize("name", SCHEDULES)
def test_derivatives_match_autograd(name):
    s = get_schedule(name)
    t = torch.linspace(0.05, 0.95, 19, dtype=torch.float64, requires_grad=True)
    d_alpha = torch.autograd.grad(s.alpha(t).sum(), t)[0]
    d_sigma = torch.autograd.grad(s.sigma(t).sum(), t)[0]
    assert torch.allclose(d_alpha, s.d_alpha(t)) and torch.allclose(d_sigma, s.d_sigma(t))


@pytest.mark.parametrize("name", ["cosine", "linear_beta"])
def test_variance_preserving(name):
    s = get_schedule(name)
    t = torch.linspace(0, 1, 11, dtype=torch.float64)
    assert torch.allclose(s.alpha(t) ** 2 + s.sigma(t) ** 2, torch.ones_like(t))


@pytest.mark.parametrize("name", SCHEDULES)
@pytest.mark.parametrize("pred_type", PRED_TYPES)
def test_exact_prediction_recovers_x0_and_eps(name, pred_type):
    s = get_schedule(name)
    x0, eps = torch.randn(16, 3, 4, 4, dtype=torch.float64), torch.randn(16, 3, 4, 4, dtype=torch.float64)
    t = torch.linspace(0.05, 0.95, 16, dtype=torch.float64)
    x_t = add_noise(s, x0, eps, t)
    pred = target(s, pred_type, x0, eps, t)
    x0_hat, eps_hat = to_x0_eps(s, pred_type, pred, x_t, t)
    assert torch.allclose(x0_hat, x0, atol=1e-9) and torch.allclose(eps_hat, eps, atol=1e-9)
    assert torch.allclose(to_velocity(s, pred_type, pred, x_t, t), target(s, "v", x0, eps, t), atol=1e-9)


def test_linear_velocity_is_eps_minus_x0():
    x0, eps, t = torch.randn(8, 2), torch.randn(8, 2), torch.rand(8)
    assert torch.allclose(target(get_schedule("linear"), "v", x0, eps, t), eps - x0)


def test_cosine_velocity_is_scaled_salimans_ho_v():
    """Salimans & Ho define v = alpha eps - sigma x0; the cosine-schedule velocity is pi/2 times that."""
    s = get_schedule("cosine")
    x0, eps, t = torch.randn(8, 2), torch.randn(8, 2), torch.rand(8)
    v = s.alpha(t)[:, None] * eps - s.sigma(t)[:, None] * x0
    assert torch.allclose(target(s, "v", x0, eps, t), 0.5 * torch.pi * v, atol=1e-6)
