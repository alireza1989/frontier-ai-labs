"""Step 1's MoE layer: routing, the two balancing methods and the course's checks."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.cpu


def layer(moe, balance="aux", dim=16, hidden=24, n_experts=8, top_k=2, n_shared=1, seed=0):
    torch.manual_seed(seed)
    cfg = moe.MoEConfig(
        dim=dim,
        expert_hidden=hidden,
        n_experts=n_experts,
        top_k=top_k,
        n_shared=n_shared,
        balance=balance,
    )
    return moe.MoELayer(cfg)


def test_swiglu_matches_its_formula(moe):
    torch.manual_seed(0)
    expert = moe.SwiGLU(8, 12)
    x = torch.randn(5, 8)
    a, b = x @ expert.gate.weight.T, x @ expert.up.weight.T
    want = (a * torch.sigmoid(a) * b) @ expert.down.weight.T
    torch.testing.assert_close(expert(x), want)


def test_route_picks_top_k_by_score_plus_bias(moe):
    scores = torch.tensor([[0.9, 0.1, 0.5, 0.7], [0.2, 0.8, 0.6, 0.1]])
    idx, w = moe.route(scores, torch.zeros(4), 2)
    assert idx.tolist() == [[0, 3], [1, 2]]
    torch.testing.assert_close(w, torch.tensor([[0.9 / 1.6, 0.7 / 1.6], [0.8 / 1.4, 0.6 / 1.4]]))
    # A bias changes which experts are chosen ...
    idx, w = moe.route(scores, torch.tensor([0.0, 1.0, 0.0, 0.0]), 2)
    assert idx.tolist() == [[1, 0], [1, 2]]
    # ... but the weights are the chosen experts' scores without it.
    torch.testing.assert_close(w[0], torch.tensor([0.1 / 1.0, 0.9 / 1.0]))


def test_route_weights_add_up_to_one(moe):
    torch.manual_seed(0)
    scores = torch.rand(50, 8)
    _, w = moe.route(scores, torch.randn(8), 3)
    torch.testing.assert_close(w.sum(-1), torch.ones(50))


def test_balanced_layer_gives_each_expert_k_over_e(moe):
    """The course's check: top-k of 2 over 8 experts, balanced, is a quarter each."""
    # 8 tokens, expert pairs (0,1), (2,3), ..., each pair twice: every expert gets 2 of 8.
    pairs = [[2 * (i % 4), 2 * (i % 4) + 1] for i in range(8)]
    load = moe.expert_load(torch.tensor(pairs), 8)
    torch.testing.assert_close(load, torch.full((8,), 0.25))
    assert moe.max_violation(load) == 0.0
    # Any routing: the shares add up to top_k.
    torch.manual_seed(0)
    idx = torch.stack([torch.randperm(8)[:2] for _ in range(100)])
    assert moe.expert_load(idx, 8).sum().item() == pytest.approx(2.0)


def test_max_violation(moe):
    load = torch.tensor([0.5, 0.25, 0.25, 0.0])  # mean 0.25, busiest 0.5
    assert moe.max_violation(load) == pytest.approx(1.0)
    two_layers = torch.stack([load, torch.full((4,), 0.25)])
    assert moe.max_violation(two_layers) == pytest.approx(0.5)  # the mean over layers


def test_balancing_loss_by_hand(moe):
    scores = torch.tensor([[0.8, 0.4, 0.2, 0.6], [0.3, 0.9, 0.5, 0.3]], requires_grad=True)
    idx = torch.tensor([[0, 1], [0, 2]])
    loss = moe.load_balancing_loss(scores, idx, top_k=2)
    # Shares 1, 1/2, 1/2, 0 times 4 / 2 give f = 2, 1, 1, 0. Each token's scores add up
    # to 2, so the loss is the mean of (2*0.8 + 0.4 + 0.2) / 2 and (2*0.3 + 0.9 + 0.5) / 2.
    assert loss.item() == pytest.approx((1.1 + 1.0) / 2)
    loss.backward()
    # The gradient lowers the busiest expert's scores and raises the idle one's.
    assert (scores.grad[:, 0] > 0).all() and (scores.grad[:, 3] < 0).all()
    # f has no gradient, so d(loss)/d(score) is f times the derivative of the normalized
    # score: for token 0 and expert 0, (f0 - sum of f * normalized scores) / (sum of scores) / 2.
    torch.testing.assert_close(scores.grad[0, 0], torch.tensor((2 - 1.1) / 2 / 2))


def test_balancing_loss_has_no_gradient_when_load_is_even(moe):
    """With f = 1 for every expert the loss is the sum of normalized scores, always 1."""
    scores = torch.rand(6, 4, requires_grad=True)
    idx = torch.tensor([[0, 1], [2, 3]] * 3)
    loss = moe.load_balancing_loss(scores, idx, top_k=2)
    assert loss.item() == pytest.approx(1.0)
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.zeros(6, 4), atol=1e-7, rtol=0)


def test_balancing_loss_is_one_when_uniform_and_larger_when_skewed(moe):
    uniform = torch.full((8, 4), 0.5)
    idx = torch.tensor([[0, 1], [2, 3]] * 4)
    assert moe.load_balancing_loss(uniform, idx, 2).item() == pytest.approx(1.0)
    skewed = torch.tensor([[0.9, 0.9, 0.1, 0.1]] * 8)
    busy = torch.tensor([[0, 1]] * 8)
    assert moe.load_balancing_loss(skewed, busy, 2).item() > 1.5


def test_update_bias_moves_toward_balance(moe):
    bias = torch.zeros(4)
    moe.update_bias(bias, torch.tensor([0.75, 0.5, 0.25, 0.5]), rate=0.01)
    torch.testing.assert_close(bias, torch.tensor([-0.01, 0.0, 0.01, 0.0]))


def reference_forward(lay, x):
    """The MoE output one token at a time, written out the slow way."""
    out = []
    for tok in x:
        scores = torch.sigmoid(lay.router(tok).float())
        bias = lay.expert_bias if lay.cfg.balance == "bias" else 0
        top = torch.topk(scores + bias, lay.cfg.top_k).indices
        w = scores[top] / scores[top].sum()
        y = sum(w[j] * lay.experts[int(e)](tok) for j, e in enumerate(top))
        y = y + sum(s(tok) for s in lay.shared)
        out.append(y)
    return torch.stack(out)


@pytest.mark.parametrize("balance", ["aux", "bias", "none"])
def test_moe_forward_matches_one_token_at_a_time(moe, balance):
    lay = layer(moe, balance)
    if balance == "bias":
        lay.expert_bias.copy_(torch.linspace(-0.3, 0.3, 8))
    x = torch.randn(2, 7, 16)
    y = lay(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y.reshape(-1, 16), reference_forward(lay, x.reshape(-1, 16)))
    assert lay.last_indices.shape == (14, 2)
    assert lay.last_load.sum().item() == pytest.approx(2.0)


@pytest.mark.parametrize("pad_to", [1, 4, 128])
def test_padding_expert_batches_changes_nothing(moe, pad_to):
    lay = layer(moe, "none")
    lay.cfg.pad_to = pad_to
    x = torch.randn(13, 16)
    torch.testing.assert_close(lay(x), reference_forward(lay, x))


def test_run_expert_pads_and_trims(moe):
    calls = []

    def expert(x):
        calls.append(x.shape[0])
        return x * 2

    x = torch.randn(5, 3)
    torch.testing.assert_close(moe.run_expert(expert, x, 4), x * 2)
    torch.testing.assert_close(moe.run_expert(expert, x, 1), x * 2)
    assert calls == [8, 5]


def test_moe_with_no_shared_expert(moe):
    lay = layer(moe, n_shared=0)
    x = torch.randn(9, 16)
    torch.testing.assert_close(lay(x), reference_forward(lay, x))


def tiny_gpt(model, balance, aux_weight=0.01):
    torch.manual_seed(0)
    cfg = model.GPTConfig(
        vocab_size=50,
        context=12,
        dim=16,
        layers=2,
        heads=2,
        expert_hidden=24,
        balance=balance,
        aux_weight=aux_weight,
    )
    return model.MoEGPT(cfg)


def grads(net, x, y):
    net.zero_grad()
    loss, _ = net.loss(x, y)
    loss.backward()
    return {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}


def test_bias_balancing_puts_no_aux_loss_in_the_gradient(model):
    """The course's check: with the bias switch on, no auxiliary loss enters the gradient."""
    torch.manual_seed(1)
    x, y = torch.randint(0, 50, (3, 12)), torch.randint(0, 50, (3, 12))
    net = tiny_gpt(model, "bias")
    with torch.no_grad():
        for layer in net.moe_layers():
            layer.expert_bias.copy_(torch.linspace(-0.2, 0.2, 8))
    loss, parts = net.loss(x, y)
    assert loss.item() == parts["lm_loss"]
    assert parts["aux_loss"] > 0  # computed and logged ...
    assert all(not layer.aux_loss.requires_grad for layer in net.moe_layers())  # ... but detached
    # The gradient is that of the language-model loss alone, whatever the aux weight.
    g1 = grads(net, x, y)
    net.cfg.aux_weight = 100.0
    g2 = grads(net, x, y)
    _, lm_loss, _ = net(x, y)
    net.zero_grad()
    lm_loss.backward()
    for name, g in g1.items():
        torch.testing.assert_close(g, g2[name])
        torch.testing.assert_close(g, dict(net.named_parameters())[name].grad)


def test_aux_balancing_puts_the_loss_in_the_gradient(model):
    torch.manual_seed(1)
    x, y = torch.randint(0, 50, (3, 12)), torch.randint(0, 50, (3, 12))
    net = tiny_gpt(model, "aux")
    loss, parts = net.loss(x, y)
    # The weight applies to each of the 2 layers' losses: 0.01 times their sum.
    assert loss.item() == pytest.approx(parts["lm_loss"] + 0.01 * 2 * parts["aux_loss"])
    g1 = grads(net, x, y)
    net.cfg.aux_weight = 1.0
    g2 = grads(net, x, y)
    router = "blocks.0.moe.router.weight"
    assert not torch.allclose(g1[router], g2[router])


def test_only_the_bias_moves_when_balancing(model):
    """The course's check: in bias mode, balancing moves only the per-expert bias. It is a
    buffer, not a parameter, so no optimizer step touches it and update_biases touches
    nothing else."""
    net = tiny_gpt(model, "bias")
    names = {n for n, _ in net.named_parameters()}
    assert not any("expert_bias" in n for n in names)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    net(torch.randint(0, 50, (4, 12)))
    net.update_biases()
    assert any(layer.expert_bias.abs().sum() > 0 for layer in net.moe_layers())
    for n, p in net.named_parameters():
        torch.testing.assert_close(p, before[n])


@pytest.mark.parametrize("balance", ["aux", "none"])
def test_other_methods_leave_the_bias_at_zero(model, balance):
    net = tiny_gpt(model, balance)
    net(torch.randint(0, 50, (4, 12)))
    net.update_biases()
    assert all(layer.expert_bias.abs().sum() == 0 for layer in net.moe_layers())


def test_bias_balancing_flattens_a_skewed_router(moe):
    """Run the bias update on its own against a router that prefers expert 0 for every
    token: the load ends up close to balanced."""
    lay = layer(moe, "bias", n_experts=8, top_k=2)
    lay.cfg.bias_rate = 0.01
    torch.manual_seed(0)
    x = torch.randn(512, 16)
    x[:, 0] = 1.0  # a feature every token has
    with torch.no_grad():
        lay.router.weight.normal_(std=0.1)
        lay.router.weight[0, 0] = 2.0  # expert 0 scores about 0.88, the others about 0.5
    lay(x)
    assert lay.last_load[0] > 0.99
    for _ in range(300):
        lay(x)
        lay.update_bias()
    lay(x)
    assert lay.last_load[0] < 0.4
    assert moe.max_violation(lay.last_load) < 0.3


def test_gpt_shapes_and_parameter_counts(model):
    net = tiny_gpt(model, "aux")
    x, y = torch.randint(0, 50, (2, 12)), torch.randint(0, 50, (2, 12))
    logits, lm_loss, aux = net(x, y)
    assert logits.shape == (2, 12, 50)
    torch.testing.assert_close(lm_loss, F.cross_entropy(logits.reshape(-1, 50), y.reshape(-1)))
    torch.testing.assert_close(aux, torch.stack([m.aux_loss for m in net.moe_layers()]).mean())
    counts = net.parameter_counts()
    assert counts["per_expert"] == 3 * 16 * 24
    assert counts["total"] - counts["active"] == 2 * (8 - 2) * 3 * 16 * 24
    assert net.loads().shape == (2, 8)
