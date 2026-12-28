"""Shapes, initialisation properties and conditioning paths of the networks."""

import pytest
import torch

from diffusion.models.dit import DiT, patchify, unpatchify
from diffusion.models.embed import timestep_embedding
from diffusion.models.mlp import MLP
from diffusion.models.text_encoder import MAX_TOKENS, PAD, TextConditioned, TextEncoder, VOCAB, tokenize
from diffusion.models.unet import ImageConditioned, UNet
from diffusion.train import EMA, diffusion_loss, drop_condition, sample_time
from diffusion.paths import get_schedule

torch.manual_seed(0)
X, T = torch.randn(3, 3, 32, 32), torch.rand(3)
LABEL = torch.tensor([0, 9, 10])
TOKENS = tokenize(["a thick red seven on a blue background", "green 3", ""])


def test_timestep_embedding_distinguishes_times():
    emb = timestep_embedding(torch.tensor([0.0, 0.5, 0.51, 1.0]), 128)
    assert emb.shape == (4, 128)
    assert (emb[1] - emb[2]).norm() > 1.0


def test_patchify_roundtrip_and_layout():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).view(2, 3, 8, 8)
    patches = patchify(x, 4)
    assert patches.shape == (2, 4, 48)
    assert torch.equal(patches[0, 1].view(3, 4, 4), x[0, :, 0:4, 4:8])  # row-major patch order
    assert torch.equal(unpatchify(patches, 4, 3), x)


def test_tokenize():
    assert TOKENS.shape == (3, MAX_TOKENS)
    assert [VOCAB[i] for i in TOKENS[1, :2]] == ["green", "three"]
    assert (TOKENS[2] == PAD).all()
    assert tokenize(["unknown words here seven"])[0, 0] == VOCAB.index("seven")
    assert tokenize(["Red seven."])[0, :2].tolist() == [VOCAB.index("red"), VOCAB.index("seven")]  # punctuation is ignored


@pytest.mark.parametrize("make", [lambda: UNet(num_classes=10), lambda: DiT(num_classes=10)])
def test_label_models(make):
    model = make()
    assert model(X, T, LABEL).shape == X.shape
    assert torch.equal(model(X, T, None), model(X, T, torch.full((3,), 10)))  # None means the null label
    for p in model.parameters():  # undo the zero initialisations so that the output depends on the input
        if p.abs().max() == 0:
            torch.nn.init.normal_(p, std=0.05)
    assert not torch.allclose(model(X, T, torch.tensor([1, 1, 1])), model(X, T, torch.tensor([2, 2, 2])), atol=1e-5)


def test_zero_initialisations():
    assert DiT(num_classes=10)(X, T, LABEL).abs().max() == 0  # the DiT output starts at zero
    unet = UNet(num_classes=10)
    blocks = [level[0] for level in list(unet.down) + list(unet.up)] + [unet.mid[0], unet.mid[2]]
    assert all(block.conv2.weight.abs().max() == 0 for block in blocks)  # every residual branch starts at zero


def test_dit_block_is_identity_at_init():
    block = DiT().blocks[0]
    tokens = torch.randn(2, 64, 128)
    assert torch.equal(block(tokens, torch.randn(2, 128)), tokens)


@pytest.mark.parametrize("make", [
    lambda: UNet(context_dim=128),
    lambda: DiT(text="joint", context_dim=128),
    lambda: DiT(text="cross", context_dim=128),
])
def test_text_models_use_the_text(make):
    model = TextConditioned(TextEncoder(dim=128), make())
    for p in model.parameters():  # undo the zero initialisations so that the output depends on the input
        if p.abs().max() == 0:
            torch.nn.init.normal_(p, std=0.05)
    out = model(X, T, TOKENS)
    assert out.shape == X.shape
    assert not torch.allclose(out[0], model(X[:1], T[:1], TOKENS[1:2])[0], atol=1e-5)


def test_image_conditioned_model_uses_the_image():
    model = ImageConditioned(UNet(in_channels=4))
    torch.nn.init.normal_(model.network.conv_out.weight, std=0.05)
    for level in list(model.network.down) + list(model.network.up) + [model.network.mid]:
        for block in level:
            if hasattr(block, "conv2"):
                torch.nn.init.normal_(block.conv2.weight, std=0.05)
    sketch = torch.rand(3, 1, 32, 32)
    assert not torch.allclose(model(X, T, sketch), model(X, T, torch.zeros_like(sketch)), atol=1e-5)


def test_mlp_layout():
    model = MLP(num_classes=2)
    x, t = torch.randn(5, 2), torch.rand(5)
    assert model(x, t, torch.tensor([0, 1, 2, 0, 1])).shape == (5, 2)
    assert model.layers[0].in_features == 2 + 32 + 3
    assert torch.equal(model(x, t), model(x, t, torch.full((5,), 2)))


def test_drop_condition_rate_and_shapes():
    labels = torch.zeros(20000, dtype=torch.long)
    assert abs((drop_condition(labels, 10, 0.1) == 10).float().mean().item() - 0.1) < 0.01
    tokens = torch.ones(1000, MAX_TOKENS, dtype=torch.long)
    dropped = drop_condition(tokens, PAD, 0.5)
    rows = (dropped == PAD).all(dim=1) | (dropped == 1).all(dim=1)  # whole captions are dropped, never single tokens
    assert rows.all() and 0.4 < (dropped == PAD).all(dim=1).float().mean() < 0.6
    assert drop_condition(torch.ones(4, 1, 32, 32), 0.0, 1.0).abs().max() == 0


def test_sample_time_ranges():
    for kind in ("uniform", "logit_normal"):
        t = sample_time(10000, kind)
        assert t.min() >= 0 and t.max() <= 1
    assert sample_time(10000, "logit_normal").sub(0.5).abs().mean() < sample_time(10000, "uniform").sub(0.5).abs().mean()


def test_loss_decreases_and_ema_tracks():
    torch.manual_seed(0)
    model, schedule = MLP(), get_schedule("linear")
    ema = EMA(model, decay=0.9)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    data = torch.randn(256, 2) * 0.1 + 1.0
    losses = []
    for _ in range(200):
        loss = diffusion_loss(model, schedule, "v", data)
        opt.zero_grad(); loss.backward(); opt.step(); ema.update(model)
        losses.append(loss.item())
    assert sum(losses[-20:]) < 0.5 * sum(losses[:20])
    gap = sum((a - b).abs().sum() for a, b in zip(ema.model.parameters(), model.parameters()))
    assert gap < 0.1 * sum(p.abs().sum() for p in model.parameters())


def test_train_returns_the_averaged_model_and_drops_conditions():
    torch.manual_seed(0)
    from diffusion.train import train

    seen = []

    class Probe(MLP):
        def forward(self, x, t, label=None):
            seen.append(label.clone())
            return super().forward(x, t, label)

    model = Probe(num_classes=2, hidden=8, layers=1)
    batches = lambda: (torch.randn(64, 2), torch.zeros(64, dtype=torch.long))
    averaged = train(model, batches, get_schedule("linear"), "v", steps=50, null=2, p_drop=0.25, log_every=1000)
    labels = torch.cat(seen)
    assert set(labels.tolist()) == {0, 2} and 0.18 < (labels == 2).float().mean() < 0.32
    assert averaged is not model and not any(p.requires_grad for p in averaged.parameters())


@pytest.mark.parametrize("name", ["unet_label", "unet_label_vp", "dit_label", "unet_text", "dit_text", "unet_sketch"])
def test_every_shipped_config_builds_and_runs(name):
    from diffusion.configs import CONFIGS, NULL, build_model

    cond = {"label": LABEL, "text": TOKENS, "sketch": torch.rand(3, 1, 32, 32)}[CONFIGS[name]["cond"]]
    model = build_model(name)
    assert model(X, T, cond).shape == X.shape
    assert model(X, T, torch.full_like(cond, NULL[CONFIGS[name]["cond"]])).shape == X.shape


def test_written_out_convolution_matches_torch():
    from diffusion.models.basics import conv2d

    conv = torch.nn.Conv2d(3, 5, 3, padding=1)
    assert torch.allclose(conv2d(X, conv.weight, conv.bias), conv(X), atol=1e-5)


def test_attention_weights_are_a_distribution_and_output_is_their_mean_of_values():
    from diffusion.models.attention import Attention

    attention = Attention(8, heads=1)
    tokens = torch.randn(2, 5, 8)
    out = attention(tokens)
    weights = attention.weights[:, 0]  # (B, N, N)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-6)
    expected = attention.to_out(weights @ attention.to_v(tokens))
    assert torch.allclose(out, expected, atol=1e-6)


def test_written_out_layer_norms_match_torch():
    from diffusion.models.basics import adaptive_layer_norm, layer_norm

    tokens, emb = torch.randn(2, 5, 16), torch.randn(2, 8)
    reference = torch.nn.LayerNorm(16, elementwise_affine=False)
    assert torch.allclose(layer_norm(tokens), reference(tokens), atol=1e-5)
    linear = torch.nn.Linear(8, 32)
    scale, shift = linear(emb)[:, None].chunk(2, dim=-1)  # as in DiTBlock
    assert torch.allclose(adaptive_layer_norm(tokens, emb, linear), reference(tokens) * (1 + scale) + shift, atol=1e-5)
