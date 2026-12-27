"""Samplers against cases with a known answer.

For Gaussian data x_0 ~ N(mu, s^2 I) the optimal denoiser is linear and the
probability-flow ODE has the closed-form solution
    x_0 = mu + s * (x_t - alpha_t mu) / sqrt(alpha_t^2 s^2 + sigma_t^2).
"""

import pytest
import torch

from diffusion.paths import add_noise, coefficients, d_coefficients, get_schedule
from diffusion.samplers import T_START, guided, inpaint, sample, sample_heun, sdedit, step

MU, S = 1.5, 0.5


def gaussian_model(schedule, pred_type):
    """The exact minimiser of the training loss for data N(MU, S^2 I)."""
    def model(x, t, cond=None):
        alpha, sigma = coefficients(schedule, t, x)
        var = alpha**2 * S**2 + sigma**2
        x0 = MU + alpha * S**2 / var * (x - alpha * MU)
        eps = sigma / var * (x - alpha * MU)
        if pred_type == "x0":
            return x0
        if pred_type == "eps":
            return eps
        d_alpha, d_sigma = d_coefficients(schedule, t, x)
        return d_alpha * x0 + d_sigma * eps
    return model


def exact_solution(schedule, x, t_start):
    t = torch.full((x.shape[0],), t_start, dtype=x.dtype)
    alpha, sigma = coefficients(schedule, t, x)
    return MU + S * (x - alpha * MU) / torch.sqrt(alpha**2 * S**2 + sigma**2)


@pytest.mark.parametrize("name", ["linear", "cosine"])
@pytest.mark.parametrize("pred_type", ["eps", "x0", "v"])
@pytest.mark.parametrize("sampler", [sample, sample_heun])
def test_ode_samplers_converge_to_exact_solution(name, pred_type, sampler):
    torch.manual_seed(0)
    schedule = get_schedule(name)
    x = torch.randn(256, 2, dtype=torch.float64)
    out = sampler(gaussian_model(schedule, pred_type), schedule, pred_type, x, steps=400)
    assert (out - exact_solution(schedule, x, T_START[pred_type])).abs().max() < 2e-2


def test_heun_is_second_order():
    schedule = get_schedule("linear")
    x = torch.randn(64, 2, dtype=torch.float64)
    exact = exact_solution(schedule, x, 1.0)
    errors = {}
    for sampler in (sample, sample_heun):
        errors[sampler] = [(sampler(gaussian_model(schedule, "v"), schedule, "v", x, steps=n) - exact).abs().max().item()
                           for n in (20, 40)]
    assert 1.6 < errors[sample][0] / errors[sample][1] < 2.4  # error ~ 1/n
    assert errors[sample_heun][0] / errors[sample_heun][1] > 2.8  # error ~ 1/n^2 (one Euler step at the end)
    assert errors[sample_heun][1] < errors[sample][1]


def test_linear_ddim_step_is_euler_step():
    schedule = get_schedule("linear")
    x0, eps = torch.randn(8, 2, dtype=torch.float64), torch.randn(8, 2, dtype=torch.float64)
    t, s = torch.full((8,), 0.7, dtype=torch.float64), torch.full((8,), 0.55, dtype=torch.float64)
    x_t = add_noise(schedule, x0, eps, t)
    assert torch.allclose(step(schedule, x0, eps, t, s), x_t + (0.55 - 0.7) * (eps - x0))


@pytest.mark.parametrize("name", ["linear", "cosine"])
@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_stochastic_sampler_has_correct_marginal(name, eta):
    """With the exact model, samples follow N(MU, S^2) for every eta."""
    torch.manual_seed(0)
    schedule = get_schedule(name)
    x = torch.randn(40000, 1, dtype=torch.float64)
    out = sample(gaussian_model(schedule, "x0"), schedule, "x0", x, steps=200, eta=eta)
    assert abs(out.mean().item() - MU) < 0.02 and abs(out.std().item() - S) < 0.02


def test_eta_one_is_ddpm_posterior():
    """For a variance-preserving schedule, eta = 1 reproduces the DDPM posterior q(x_s | x_t, x_0)."""
    torch.manual_seed(0)
    schedule = get_schedule("cosine")
    n = 200000
    t, s = torch.full((n,), 0.6, dtype=torch.float64), torch.full((n,), 0.5, dtype=torch.float64)
    x0, x_t = torch.full((n, 1), 0.3, dtype=torch.float64), torch.full((n, 1), -0.4, dtype=torch.float64)
    a_t, s_t = coefficients(schedule, t, x0)
    a_s, s_s = coefficients(schedule, s, x0)
    eps = (x_t - a_t * x0) / s_t
    out = step(schedule, x0, eps, t, s, eta=1.0)
    a_ts = a_t / a_s  # DDPM notation: alpha_t = a_ts^2, beta_t = 1 - a_ts^2, alpha_bar = a^2
    beta = 1 - a_ts**2
    mean = (a_s * beta * x0 + a_ts * (1 - a_s**2) * x_t) / (1 - a_t**2)
    var = (1 - a_s**2) / (1 - a_t**2) * beta
    assert abs(out.mean().item() - mean[0].item()) < 2e-3
    assert abs(out.var().item() - var[0].item()) < 2e-3


def test_guidance_extrapolates():
    model = lambda x, t, cond: torch.where(cond[:, None] == 0, 3.0, 1.0) * torch.ones_like(x)  # cond -> 3, null (5) -> 1
    x, t, cond = torch.zeros(4, 2), torch.zeros(4), torch.zeros(4, dtype=torch.long)
    for w, expected in [(0.0, 1.0), (1.0, 3.0), (2.5, 6.0)]:
        assert torch.allclose(guided(model, x, t, cond, null=5, guidance=w), torch.full_like(x, expected))


def test_sdedit_strength_limits():
    torch.manual_seed(0)
    schedule = get_schedule("linear")
    image = MU + S * torch.randn(512, 2, dtype=torch.float64)
    model = gaussian_model(schedule, "v")
    near = sdedit(model, schedule, "v", image, strength=0.02, steps=100)
    far = sdedit(model, schedule, "v", image, strength=1.0, steps=100)
    assert (near - image).abs().mean() < 0.05
    assert (far - image).abs().mean() > 0.3  # unrelated to the input, but still a sample of the data
    assert abs(far.mean().item() - MU) < 0.1


def test_inpaint_keeps_known_region():
    torch.manual_seed(0)
    schedule = get_schedule("linear")
    image = torch.full((16, 2), 9.0, dtype=torch.float64)
    mask = torch.tensor([1.0, 0.0], dtype=torch.float64).expand(16, 2)
    out = inpaint(gaussian_model(schedule, "v"), schedule, "v", image, mask, steps=20)
    assert torch.allclose(out[:, 1], image[:, 1])  # kept
    assert (out[:, 0] - 9.0).abs().min() > 1.0  # generated
