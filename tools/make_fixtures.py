"""Write tests/fixtures/js_parity.json: reference values computed with the
Python package, against which tests/test_browser.py checks the JavaScript
mirror (site/js/core).

    uv run python tools/make_fixtures.py
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from diffusion.models.embed import timestep_embedding
from diffusion.models.mlp import MLP
from diffusion.paths import SCHEDULES, add_noise, get_schedule, target, to_x0_eps
from diffusion.samplers import T_START, sample, sample_heun

L = lambda tensor: tensor.detach().flatten().tolist()


def main():
    torch.manual_seed(0)
    fx = {}

    times = [0.05, 0.3, 0.5, 0.77, 0.99]
    fx["schedules"] = {}
    for name in SCHEDULES:
        s, t = get_schedule(name), torch.tensor(times, dtype=torch.float64)
        fx["schedules"][name] = dict(t=times, alpha=L(s.alpha(t)), sigma=L(s.sigma(t)),
                                     dAlpha=L(s.d_alpha(t)), dSigma=L(s.d_sigma(t)))

    x0, eps = torch.randn(6, 2), torch.randn(6, 2)
    fx["conversions"] = []
    for name in SCHEDULES:
        for pred_type in ("eps", "x0", "v"):
            s, t = get_schedule(name), torch.full((6,), 0.37)
            x_t = add_noise(s, x0, eps, t)
            pred = torch.randn(6, 2)
            x0_hat, eps_hat = to_x0_eps(s, pred_type, pred, x_t, t)
            fx["conversions"].append(dict(schedule=name, predType=pred_type, t=0.37, x0=L(x0), eps=L(eps), xt=L(x_t),
                                          target=L(target(s, pred_type, x0, eps, t)), pred=L(pred),
                                          x0Hat=L(x0_hat), epsHat=L(eps_hat)))

    fx["timestepEmbedding"] = dict(t=[0.0, 0.123, 1.0], dim=32,
                                   out=[L(timestep_embedding(torch.tensor([t]), 32)) for t in (0.0, 0.123, 1.0)])

    model = MLP(num_classes=2, hidden=16, layers=2)
    weights = [v for layer in model.layers for p in (layer.weight, layer.bias) for v in L(p)]
    x, t, label = torch.randn(5, 2), torch.rand(5), torch.tensor([0, 1, 2, 2, 0])
    tgt = torch.randn(5, 2)
    out = model(x, t, label)
    loss = F.mse_loss(out, tgt)
    loss.backward()
    grads = [v for layer in model.layers for p in (layer.weight, layer.bias) for v in L(p.grad)]
    # One Adam step, to check the optimiser as well.
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt.step()
    stepped = [v for layer in model.layers for p in (layer.weight, layer.bias) for v in L(p)]
    fx["mlp"] = dict(numClasses=2, hidden=16, layers=2, weights=weights, x=L(x), t=L(t), label=label.tolist(),
                     target=L(tgt), out=L(out), loss=loss.item(), grads=grads, lr=1e-2, weightsAfterAdam=stepped)

    # Samplers, using the (random, already stepped) MLP as the model.
    model.requires_grad_(False)
    fx["samplers"] = []
    noise = torch.randn(4, 2)
    cond = torch.tensor([0, 1, 0, 1])
    for schedule, pred_type in (("linear", "v"), ("cosine", "eps"), ("cosine", "x0"), ("linear_beta", "eps")):
        s = get_schedule(schedule)
        kwargs = dict(cond=cond, null=2, guidance=2.5)
        ddim = sample(model, s, pred_type, noise, steps=12, **kwargs)
        heun = sample_heun(model, s, pred_type, noise, steps=6, **kwargs)
        fx["samplers"].append(dict(schedule=schedule, predType=pred_type, tStart=T_START[pred_type], noise=L(noise),
                                   cond=cond.tolist(), null=2, guidance=2.5, ddim=L(ddim), heun=L(heun)))

    path = Path("tests/fixtures/js_parity.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(fx))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
