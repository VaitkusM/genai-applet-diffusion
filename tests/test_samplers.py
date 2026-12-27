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


@pytest.mark.parametrize("name", ["linear", "cosine", "linear_beta"])
@pytest.mark.parametrize("pred_type", ["eps", "x0", "v"])
@pytest.mark.parametrize("sampler", [sample, sample_heun])
def test_ode_samplers_converge_to_exact_solution(name, pred_type, sampler):
    torch.manual_seed(0)
    schedule = get_schedule(name)
    x = torch.randn(256, 2, dtype=torch.float64)
    steps, tolerance = (4000, 3e-2) if name == "linear_beta" else (400, 2e-2)  # the DDPM schedule converges slowly
    out = sampler(gaussian_model(schedule, pred_type), schedule, pred_type, x, steps=steps)
    assert (out - exact_solution(schedule, x, T_START[pred_type])).abs().max() < tolerance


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


@pytest.mark.parametrize("name", ["linear", "cosine", "linear_beta"])
def test_eta_one_is_the_forward_posterior(name, monkeypatch):
    """eta = 1 samples q(x_s | x_t, x_0) of the Markov forward process
    x_t = k x_s + sqrt(sigma_t^2 - k^2 sigma_s^2) n, with k = alpha_t / alpha_s.
    Checked exactly, by reading off the mean (noise = 0) and the noise scale (noise = 1)."""
    schedule = get_schedule(name)
    t, s = torch.tensor([0.6], dtype=torch.float64), torch.tensor([0.45], dtype=torch.float64)
    x0, x_t = torch.tensor([[0.3]], dtype=torch.float64), torch.tensor([[-0.4]], dtype=torch.float64)
    a_t, s_t = coefficients(schedule, t, x0)
    a_s, s_s = coefficients(schedule, s, x0)
    eps = (x_t - a_t * x0) / s_t
    k = a_t / a_s
    var_step = s_t**2 - k**2 * s_s**2  # variance added between s and t
    # Gaussian posterior: prior N(a_s x0, s_s^2), likelihood x_t ~ N(k x_s, var_step).
    var = 1 / (1 / s_s**2 + k**2 / var_step)
    mean = var * (a_s * x0 / s_s**2 + k * x_t / var_step)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    assert torch.allclose(step(schedule, x0, eps, t, s, eta=1.0), mean)
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    assert torch.allclose(step(schedule, x0, eps, t, s, eta=1.0) - mean, var.sqrt())


@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_ddim_step_is_euler_in_changed_variables(name):
    """x_s = alpha_s x0 + sigma_s eps is an Euler step of d(x/alpha) / d(sigma/alpha) = eps."""
    schedule = get_schedule(name)
    x0, eps = torch.randn(8, 2, dtype=torch.float64), torch.randn(8, 2, dtype=torch.float64)
    t, s = torch.full((8,), 0.7, dtype=torch.float64), torch.full((8,), 0.5, dtype=torch.float64)
    a_t, s_t = coefficients(schedule, t, x0)
    a_s, s_s = coefficients(schedule, s, x0)
    x_t = add_noise(schedule, x0, eps, t)
    euler = x_t / a_t + (s_s / a_s - s_t / a_t) * eps
    assert torch.allclose(step(schedule, x0, eps, t, s) / a_s, euler)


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


@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_sdedit_full_strength_is_finite_for_eps_prediction(name):
    """At strength 1 an eps-prediction model must start at T_START, not at t = 1 where alpha = 0."""
    torch.manual_seed(0)
    schedule = get_schedule(name)
    image = MU + S * torch.randn(512, 2)
    out = sdedit(gaussian_model(schedule, "eps"), schedule, "eps", image, strength=1.0, steps=50)
    assert torch.isfinite(out).all() and abs(out.mean().item() - MU) < 0.1 and abs(out.std().item() - S) < 0.1


def test_heun_ends_on_the_x0_estimate():
    """The last step is the DDIM step, which returns the x_0 estimate exactly, as `sample` does."""
    schedule = get_schedule("cosine")
    model = gaussian_model(schedule, "x0")
    x = torch.randn(16, 2, dtype=torch.float64)
    assert torch.allclose(sample_heun(model, schedule, "x0", x, steps=1), model(x, torch.ones(16, dtype=torch.float64)))


def test_inpaint_keeps_known_region():
    torch.manual_seed(0)
    schedule = get_schedule("linear")
    image = torch.full((16, 2), 9.0, dtype=torch.float64)
    mask = torch.tensor([1.0, 0.0], dtype=torch.float64).expand(16, 2)
    out = inpaint(gaussian_model(schedule, "v"), schedule, "v", image, mask, steps=20)
    assert torch.allclose(out[:, 1], image[:, 1])  # kept
    assert (out[:, 0] - 9.0).abs().min() > 1.0  # generated
