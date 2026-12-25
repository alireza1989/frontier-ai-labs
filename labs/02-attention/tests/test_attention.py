"""Step 3 checks: every variant matches the MHA reference, and its cache has the right size.

Small shapes and float64, so the whole file runs in a second or two on a CPU.
"""

import pytest
import torch
import torch.nn.functional as F

D_MODEL, N_HEADS, HEAD_DIM, N_KV_HEADS = 64, 4, 16, 2
KV_RANK, ROPE_DIM, WINDOW, TOKENS = 32, 8, 8, 24
TOL = 1e-10

pytestmark = pytest.mark.cpu


@pytest.fixture
def x():
    torch.manual_seed(0)
    return torch.randn(2, TOKENS, D_MODEL, dtype=torch.float64)


def make(attention, name):
    torch.manual_seed(1)
    module = {
        "mha": lambda: attention.MHA(D_MODEL, N_HEADS, HEAD_DIM),
        "gqa": lambda: attention.GQA(D_MODEL, N_HEADS, N_KV_HEADS, HEAD_DIM),
        "mla": lambda: attention.MLA(
            D_MODEL, N_HEADS, nope_dim=HEAD_DIM, rope_dim=ROPE_DIM, v_dim=HEAD_DIM, kv_rank=KV_RANK
        ),
        "swa": lambda: attention.SlidingWindow(D_MODEL, N_HEADS, HEAD_DIM, window=WINDOW),
    }[name]()
    return module.double()


def one_token_at_a_time(module, x, **kwargs):
    cache, outs = None, []
    for t in range(x.shape[1]):
        y, cache = module(x[:, t : t + 1], cache, **kwargs)
        outs.append(y)
    return torch.cat(outs, dim=1), cache


def test_reference_matches_torch_sdpa(attention, x):
    # Anchor the reference to PyTorch's own attention (RoPE off, so nothing else differs).
    torch.manual_seed(2)
    h, d = N_HEADS, HEAD_DIM
    w = attention.MHAWeights(
        *(torch.randn(h, D_MODEL, d, dtype=torch.float64) for _ in range(3)),
        wo=torch.randn(h, d, D_MODEL, dtype=torch.float64),
        rope_dim=0,
    )
    q, k, v = (torch.einsum("btd,hde->bhte", x, m) for m in (w.wq, w.wk, w.wv))
    want = torch.einsum(
        "bhte,hed->btd", F.scaled_dot_product_attention(q, k, v, is_causal=True), w.wo
    )
    assert (attention.mha_reference(x, w) - want).abs().max() < TOL


def test_window_mask(attention):
    pos = torch.arange(5)
    mask = attention.attention_mask(pos, pos, window=2)
    assert mask.tolist() == [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [False, True, True, False, False],
        [False, False, True, True, False],
        [False, False, False, True, True],
    ]


@pytest.mark.parametrize("name", ["mha", "gqa", "mla", "swa"])
def test_variant_matches_mha_reference(attention, x, name):
    module = make(attention, name)
    with torch.no_grad():
        ref = attention.mha_reference(
            x, module.mha_weights(), window=getattr(module, "window", None)
        )
        whole, _ = module(x)
        stepped, _ = one_token_at_a_time(module, x)
    assert (whole - ref).abs().max() < TOL
    assert (stepped - ref).abs().max() < TOL


def test_absorbed_weights_give_the_same_scores_and_outputs(attention):
    # For one query token x and one cached latent c, per head h:
    #   score   q_nope[h] . (W_UK[h] c)  must equal  (q_to_latent[h] x) . c
    #   output  W_O applied to every head's W_UV[h] c  must equal  sum_h latent_to_out[h] c
    mla = make(attention, "mla")
    torch.manual_seed(3)
    x, c = torch.randn(D_MODEL, dtype=torch.float64), torch.randn(KV_RANK, dtype=torch.float64)
    with torch.no_grad():
        q_to_latent, latent_to_out = mla.absorbed_weights()
        wq = mla.wq.weight.view(N_HEADS, HEAD_DIM + ROPE_DIM, D_MODEL)[:, :HEAD_DIM]
        want_scores = ((wq @ x) * (mla.w_uk @ c)).sum(dim=-1)
        assert ((q_to_latent @ x) @ c - want_scores).abs().max() < TOL
        want_out = mla.wo((mla.w_uv @ c).reshape(-1))
        assert ((latent_to_out @ c).sum(dim=0) - want_out).abs().max() < TOL


@pytest.mark.parametrize(
    ("name", "window"), [("swa", 1), ("swa", 3), ("swa", WINDOW), ("gqa", 5), ("mla", None)]
)
@pytest.mark.parametrize("chunks", [[3, 17, 1, 3], [9, 15], [1] * 4 + [20]])
def test_chunks_on_a_filled_cache_match_the_reference(attention, x, name, window, chunks):
    module = make(attention, name)
    if name == "swa":
        module = attention.SlidingWindow(D_MODEL, N_HEADS, HEAD_DIM, window=window).double()
    elif window is not None:
        module = attention.GQA(D_MODEL, N_HEADS, N_KV_HEADS, HEAD_DIM, window=window).double()
    cache, outs, start = None, [], 0
    with torch.no_grad():
        for size in chunks:
            y, cache = module(x[:, start : start + size], cache)
            outs.append(y)
            start += size
        ref = attention.mha_reference(x, module.mha_weights(), window=window)
    assert start == TOKENS
    assert (torch.cat(outs, dim=1) - ref).abs().max() < TOL


def test_mla_absorbed_and_rebuilt_agree(attention, x):
    module = make(attention, "mla")
    with torch.no_grad():
        absorbed, _ = one_token_at_a_time(module, x, absorb=True)
        rebuilt, _ = one_token_at_a_time(module, x, absorb=False)
    assert (absorbed - rebuilt).abs().max() < TOL


def test_gqa_with_every_head_its_own_kv_is_mha(attention, x):
    torch.manual_seed(1)
    gqa = attention.GQA(D_MODEL, N_HEADS, N_HEADS, HEAD_DIM).double()
    mha = attention.MHA(D_MODEL, N_HEADS, HEAD_DIM).double()
    mha.load_state_dict(gqa.state_dict())
    with torch.no_grad():
        assert (gqa(x)[0] - mha(x)[0]).abs().max() < TOL


def test_sliding_window_equals_mha_inside_the_window(attention, x):
    swa, mha = make(attention, "swa"), make(attention, "mha")
    mha.load_state_dict(swa.state_dict())
    short = x[:, :WINDOW]
    with torch.no_grad():
        assert (swa(short)[0] - mha(short)[0]).abs().max() < TOL


def test_cache_holds_what_the_formulas_say(attention, x):
    per_token = {
        "mha": 2 * N_HEADS * HEAD_DIM,
        "gqa": 2 * N_KV_HEADS * HEAD_DIM,
        "mla": KV_RANK + ROPE_DIM,
    }
    sizes = {}
    for name, numbers in per_token.items():
        with torch.no_grad():
            _, cache = make(attention, name)(x)
        assert cache.pos == TOKENS
        assert cache.nbytes() == x.shape[0] * TOKENS * numbers * 8  # float64
        sizes[name] = cache.nbytes()
    assert sizes["mha"] > sizes["gqa"] > sizes["mla"]


def test_sliding_window_cache_stops_growing(attention, x):
    module = make(attention, "swa")
    with torch.no_grad():
        _, cache = one_token_at_a_time(module, x)
        _, whole = module(x)
    assert cache.tensors["k"].shape[2] == WINDOW
    assert whole.tensors["k"].shape[2] == WINDOW
    assert cache.nbytes() == x.shape[0] * WINDOW * 2 * N_HEADS * HEAD_DIM * 8
