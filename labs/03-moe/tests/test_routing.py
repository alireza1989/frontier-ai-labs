"""The router hooks of step 2, on a tiny random OLMoE built from mlx-lm's own model code.

These need MLX, so they run only on a Mac with Apple silicon. They download nothing.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
olmoe = pytest.importorskip("mlx_lm.models.olmoe")

pytestmark = pytest.mark.mac

LAYERS, EXPERTS, K, HIDDEN = 3, 8, 2, 64


def tiny_model(seed=0):
    mx.random.seed(seed)
    args = olmoe.ModelArgs(
        model_type="olmoe",
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        intermediate_size=32,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=100,
        num_experts=EXPERTS,
        num_experts_per_tok=K,
    )
    model = olmoe.Model(args)
    mx.eval(model.parameters())
    return model


def tokens(n_windows=3, length=10, seed=0):
    return np.random.default_rng(seed).integers(0, 100, size=(n_windows, length))


class Capture(nn.Module):
    """Wraps a block's switch_mlp and keeps the expert indices the block passed to it."""

    def __init__(self, inner, store):
        super().__init__()
        self.inner = inner
        self.store = store

    def __call__(self, x, indices):
        self.store.append(indices)
        return self.inner(x, indices)


def test_recorders_leave_the_output_unchanged(routing):
    model = tiny_model()
    x = mx.array(tokens())
    before = model(x)
    routing.install_recorders(model)
    after = model(x)
    assert mx.array_equal(before, after).item()


def test_recorded_experts_are_the_ones_the_model_used(routing):
    model = tiny_model()
    used = [[] for _ in range(LAYERS)]
    for layer, store in zip(model.layers, used, strict=True):
        layer.mlp.switch_mlp = Capture(layer.mlp.switch_mlp, store)
    logs = routing.install_recorders(model)
    windows = tokens()
    out = routing.record(model, logs, windows, batch=2)
    experts = out["experts"]
    assert experts.shape == (windows.size, LAYERS, K)
    for layer in range(LAYERS):
        model_used = np.concatenate([np.array(a) for a in used[layer]])
        assert (np.sort(experts[:, layer], axis=-1) == np.sort(model_used, axis=-1)).all()


def test_top_experts_are_ordered_by_probability(routing):
    mx.random.seed(1)
    logits = mx.random.normal((50, EXPERTS))
    top = np.array(routing.top_experts(logits, 3))
    probs = np.array(mx.softmax(logits, axis=-1))
    chosen = np.take_along_axis(probs, top, axis=-1)
    assert (np.diff(chosen, axis=-1) <= 0).all()
    assert (np.sort(top, axis=-1) == np.sort(np.argsort(-probs, axis=-1)[:, :3], axis=-1)).all()


def test_record_keeps_token_order(routing):
    model = tiny_model()
    logs = routing.install_recorders(model)
    windows = tokens(n_windows=4)
    together = routing.record(model, logs, windows, batch=4)["experts"]
    one_by_one = np.concatenate(
        [routing.record(model, logs, windows[i : i + 1], batch=1)["experts"] for i in range(4)]
    )
    assert (together == one_by_one).all()


def test_a_reference_equal_to_the_router_agrees_everywhere(routing, analysis):

    model = tiny_model()
    weights = np.stack([np.array(layer.mlp.gate.weight) for layer in model.layers])
    logs = routing.install_recorders(model, weights)
    out = routing.record(model, logs, tokens(), batch=3)
    result = analysis.agreement(out["experts"], out["reference_experts"])
    assert result["same_set"] == 1.0


def test_a_quantized_router_can_be_compared_with_the_original(routing, analysis):

    model = tiny_model()
    weights = np.stack([np.array(layer.mlp.gate.weight) for layer in model.layers])
    nn.quantize(model, group_size=32, bits=4)
    assert isinstance(model.layers[0].mlp.gate, nn.QuantizedLinear)
    logs = routing.install_recorders(model, weights)
    out = routing.record(model, logs, tokens(n_windows=8), batch=4)
    result = analysis.agreement(out["experts"], out["reference_experts"])
    # 4 bits move the router's scores a little, so the two choices mostly agree. A
    # reference router unrelated to the model's would share about 8/64 of the experts.
    assert 0.5 < result["overlap"] <= 1.0
    assert len(result["overlap_per_layer"]) == LAYERS


def test_installing_twice_does_not_wrap_twice(routing):
    model = tiny_model()
    routing.install_recorders(model)
    logs = routing.install_recorders(model)
    assert not hasattr(model.layers[0].mlp.gate.gate, "log")
    out = routing.record(model, logs, tokens(), batch=3)
    assert out["experts"].shape[1:] == (LAYERS, K)
