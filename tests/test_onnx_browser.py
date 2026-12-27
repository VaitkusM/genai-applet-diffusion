"""The exported image models, run by ONNX Runtime Web in the browser, must
reproduce the PyTorch outputs stored by tools/export_models.py."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser
FIXTURE = Path(__file__).parent / "fixtures" / "onnx_parity.json"
MANIFEST = Path(__file__).parent.parent / "site" / "models" / "manifest.json"
MODELS = list(json.loads(MANIFEST.read_text())["models"]) if MANIFEST.exists() else []


@pytest.mark.parametrize("name", MODELS)
def test_browser_output_matches_pytorch(page, server, name):
    page.goto(f"{server}/tests/fixtures/blank.html")
    result = page.evaluate("""async (name) => {
        const { loadModel, getBackend } = await import('/site/js/core/onnx.js');
        const fx = (await (await fetch('/tests/fixtures/onnx_parity.json')).json())[name];
        const model = await loadModel(name);
        const net = fx.network, batch = net.inputs.x.shape[0], f = (a) => Float32Array.from(a);
        const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
        const errors = {};
        let cond;
        if (model.info.cond === 'label') cond = net.inputs.label.data;
        else if (model.info.cond === 'sketch') cond = f(net.inputs.image.data);
        else {
            const enc = fx.encoder, rows = [];
            for (let i = 0; i < batch; i++) rows.push(enc.inputs.tokens.data.slice(i * 8, (i + 1) * 8));
            cond = await model.encode(rows);
            errors.encoder = maxDiff(cond, enc.outputs.context.data);
            cond = f(net.inputs.context.data);
        }
        // The fixture uses a different time for every sample; the browser API takes one time per batch.
        const size = 3 * 32 * 32;
        errors.network = 0;
        for (let i = 0; i < batch; i++) {
            const one = (arr, n) => arr.slice(i * n, (i + 1) * n);
            const c = model.info.cond === 'label' ? [cond[i]] : one(cond, cond.length / batch);
            const out = await model.predict(one(f(net.inputs.x.data), size), net.inputs.t.data[i], c);
            errors.network = Math.max(errors.network, maxDiff(out, one(net.outputs.out.data, size)));
            if (net.outputs.attention) {
                const n = net.outputs.attention.data.length / batch;
                errors.attention = Math.max(errors.attention ?? 0, maxDiff(model.attention.data, one(net.outputs.attention.data, n)));
            }
        }
        const x = f(net.inputs.x.data).slice(0, size), c1 = model.info.cond === 'label' ? [cond[0]] : cond.slice(0, cond.length / batch);
        const start = performance.now();
        for (let i = 0; i < 5; i++) await model.predict(x, 0.5, c1);
        return { errors, backend: await getBackend(), ms: (performance.now() - start) / 5 };
    }""", name)
    print(name, result)
    assert all(e < 1e-3 for e in result["errors"].values()), result
