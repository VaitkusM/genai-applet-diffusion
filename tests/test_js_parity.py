"""The JavaScript core (site/js/core) must compute what the Python package computes.

Reference values come from tools/make_fixtures.py.
"""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser
FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "js_parity.json").read_text())


def max_diff(a, b):
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b))


@pytest.fixture
def js(page, server):
    page.goto(f"{server}/tests/fixtures/blank.html")
    return lambda body, arg=None: page.evaluate(f"async (fx) => {{ {body} }}", arg)


def test_schedules(js):
    for name, ref in FIXTURES["schedules"].items():
        out = js("""
            const { getSchedule } = await import('/site/js/core/paths.js');
            const s = getSchedule(fx.name);
            return { alpha: fx.t.map(t => s.alpha(t)), sigma: fx.t.map(t => s.sigma(t)),
                     dAlpha: fx.t.map(t => s.dAlpha(t)), dSigma: fx.t.map(t => s.dSigma(t)) };
        """, {"name": name, "t": ref["t"]})
        for key in ("alpha", "sigma", "dAlpha", "dSigma"):
            assert max_diff(out[key], ref[key]) < 1e-9, (name, key)


def test_conversions(js):
    for ref in FIXTURES["conversions"]:
        out = js("""
            const p = await import('/site/js/core/paths.js');
            const s = p.getSchedule(fx.schedule), f = (a) => Float32Array.from(a);
            const [x0Hat, epsHat] = p.toX0Eps(s, fx.predType, f(fx.pred), f(fx.xt), fx.t);
            return { xt: [...p.addNoise(s, f(fx.x0), f(fx.eps), fx.t)],
                     target: [...p.target(s, fx.predType, f(fx.x0), f(fx.eps), fx.t)],
                     x0Hat: [...x0Hat], epsHat: [...epsHat] };
        """, ref)
        for key in ("xt", "target", "x0Hat", "epsHat"):
            scale = 1 + max(abs(v) for v in ref[key])
            assert max_diff(out[key], ref[key]) < 1e-5 * scale, (ref["schedule"], ref["predType"], key)


def test_timestep_embedding(js):
    ref = FIXTURES["timestepEmbedding"]
    out = js("""
        const { timestepEmbedding } = await import('/site/js/core/mlp.js');
        return fx.t.map(t => { const o = new Float32Array(fx.dim); timestepEmbedding(t, fx.dim, o, 0); return [...o]; });
    """, ref)
    for a, b in zip(out, ref["out"]):
        assert max_diff(a, b) < 2e-4  # torch evaluates the angles in float32


def test_mlp_forward_backward_adam(js):
    ref = FIXTURES["mlp"]
    out = js("""
        const { MLP, Adam, mseLoss } = await import('/site/js/core/mlp.js');
        const f = (a) => Float32Array.from(a);
        const model = new MLP({ numClasses: fx.numClasses, hidden: fx.hidden, layers: fx.layers }).load(f(fx.weights));
        const out = model.forward(f(fx.x), fx.t, fx.label);
        const { loss, grad } = mseLoss(out, f(fx.target));
        const grads = model.backward(grad);
        new Adam(model, fx.lr).step(grads);
        const flat = (ls) => ls.flatMap(l => [...l.W, ...l.b]);
        return { out: [...out], loss, grads: flat(grads), weightsAfterAdam: flat(model.layers) };
    """, ref)
    assert max_diff(out["out"], ref["out"]) < 1e-4
    assert abs(out["loss"] - ref["loss"]) < 1e-4
    assert max_diff(out["grads"], ref["grads"]) < 1e-4
    assert max_diff(out["weightsAfterAdam"], ref["weightsAfterAdam"]) < 1e-4


def test_samplers(js):
    for ref in FIXTURES["samplers"]:
        out = js("""
            const { MLP } = await import('/site/js/core/mlp.js');
            const { getSchedule } = await import('/site/js/core/paths.js');
            const { sample, sampleHeun, T_START } = await import('/site/js/core/samplers.js');
            const m = fx.mlp, f = (a) => Float32Array.from(a);
            const mlp = new MLP({ numClasses: m.numClasses, hidden: m.hidden, layers: m.layers }).load(f(m.weightsAfterAdam));
            const model = (x, t, label) => mlp.forward(x, t, label);
            const s = getSchedule(fx.ref.schedule);
            const n = fx.ref.cond.length;
            const options = { cond: fx.ref.cond, nullCond: Array(n).fill(fx.ref.null), guidance: fx.ref.guidance };
            const last = async (gen) => { let x; for await (const state of gen) x = state.x; return [...x]; };
            return { tStart: T_START[fx.ref.predType],
                     ddim: await last(sample(model, s, fx.ref.predType, f(fx.ref.noise), { ...options, steps: 12 })),
                     heun: await last(sampleHeun(model, s, fx.ref.predType, f(fx.ref.noise), { ...options, steps: 6 })) };
        """, {"mlp": FIXTURES["mlp"], "ref": ref})
        assert out["tStart"] == ref["tStart"]
        for key in ("ddim", "heun"):
            scale = 1 + max(abs(v) for v in ref[key])
            assert max_diff(out[key], ref[key]) < 2e-3 * scale, (ref["schedule"], ref["predType"], key)


def test_seeded_normals_are_standard(js):
    stats = js("""
        const { makeRng } = await import('/site/js/core/rng.js');
        const z = makeRng(7).normals(200000), again = makeRng(7).normals(5);
        const mean = z.reduce((a, b) => a + b) / z.length;
        const variance = z.reduce((a, b) => a + (b - mean) ** 2, 0) / z.length;
        return { mean, variance, same: again.every((v, i) => v === z[i]) };
    """)
    assert abs(stats["mean"]) < 0.01 and abs(stats["variance"] - 1) < 0.02 and stats["same"]


def test_2d_datasets_match_python_statistics(js):
    import torch
    from diffusion.data import DATASETS_2D

    for name, (generate, classes) in DATASETS_2D.items():
        torch.manual_seed(0)
        x, label = generate(100000)
        out = js("""
            const { DATASETS_2D } = await import('/site/js/core/data2d.js');
            const { makeRng } = await import('/site/js/core/rng.js');
            const n = 100000, { x, label } = DATASETS_2D[fx].generate(n, makeRng(1));
            const stats = { classes: DATASETS_2D[fx].classes, maxLabel: Math.max(...label.slice(0, 5000)), byClass: [] };
            for (let c = 0; c < stats.classes; c++) {
                let k = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
                for (let i = 0; i < n; i++) if (label[i] === c) { k++; sx += x[2*i]; sy += x[2*i+1]; sxx += x[2*i]**2; syy += x[2*i+1]**2; }
                stats.byClass.push([sx / k, sy / k, sxx / k, syy / k]);
            }
            return stats;
        """, name)
        assert out["classes"] == classes and out["maxLabel"] == classes - 1
        for c in range(classes):
            pts = x[label == c]
            ref = [pts[:, 0].mean(), pts[:, 1].mean(), (pts[:, 0] ** 2).mean(), (pts[:, 1] ** 2).mean()]
            assert max_diff(out["byClass"][c], [v.item() for v in ref]) < 0.03, (name, c)


def test_browser_training_reduces_loss(js):
    losses = js("""
        const { Trainer2D } = await import('/site/js/core/train2d.js');
        const trainer = new Trainer2D({ dataset: 'ring', hidden: 64 });
        const losses = [];
        for (let i = 0; i < 400; i++) losses.push(trainer.step());
        return losses;
    """)
    assert sum(losses[-50:]) < 0.6 * sum(losses[:50])
