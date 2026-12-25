"""Step 1: the memory calculator against the course's check, the playbook and PyTorch."""

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.cpu

# Parameter counts the Hugging Face Hub lists for each model (safetensors metadata).
HUB_PARAMS = {
    "Llama-3.2-1B": 1_235_814_400,
    "Llama-3.1-8B": 8_030_261_248,
    "Llama-3.1-70B": 70_553_706_496,
}


def test_param_counts_match_the_hub(memory):
    for m in memory.MODELS:
        assert memory.param_count(m) == HUB_PARAMS[m.name]


def test_course_check_16_bytes_per_param(memory):
    """The course: about 16 bytes per parameter, so 8B is about 128 GB under DDP and
    about 16 GB under ZeRO-3 on 8 GPUs, before activations."""
    assert memory.MIXED_ADAMW.bytes_per_param == 16
    m = memory.LLAMA_8B
    ddp = memory.static_bytes(m, memory.Layout("DDP", dp=8))
    zero3 = memory.static_bytes(m, memory.Layout("ZeRO-3", dp=8, zero=3))
    assert sum(ddp.values()) / memory.GB == pytest.approx(128, rel=0.02)
    assert sum(zero3.values()) / memory.GB == pytest.approx(16, rel=0.02)


def test_each_zero_stage_shards_one_more_part(memory):
    m, n = memory.LLAMA_8B, memory.param_count(memory.LLAMA_8B)
    ddp = memory.static_bytes(m, memory.Layout("DDP", dp=8))
    assert ddp == {"weights": 2 * n, "gradients": 2 * n, "optimizer": 12 * n}
    stages = [memory.static_bytes(m, memory.Layout("z", dp=8, zero=z)) for z in (1, 2, 3)]
    assert stages[0] == {"weights": 2 * n, "gradients": 2 * n, "optimizer": 12 * n / 8}
    assert stages[1] == {"weights": 2 * n, "gradients": 2 * n / 8, "optimizer": 12 * n / 8}
    assert stages[2] == {"weights": 2 * n / 8, "gradients": 2 * n / 8, "optimizer": 12 * n / 8}


def test_zero_on_one_gpu_is_plain_training(memory):
    m = memory.LLAMA_1B
    one = memory.static_bytes(m, memory.Layout("one GPU"))
    for zero in (1, 2, 3):
        assert memory.static_bytes(m, memory.Layout("z", dp=1, zero=zero)) == one


def test_tensor_parallel_splits_matrices_and_keeps_norms(memory):
    m = memory.LLAMA_70B
    assert memory.params_per_gpu(m, 1) == memory.param_count(m)
    expected = memory.matrix_params(m) / 8 + memory.norm_params(m)
    assert memory.params_per_gpu(m, 8) == expected
    assert memory.norm_params(m) == (2 * 80 + 1) * 8192


def test_activation_formulas(memory):
    m, s = memory.LLAMA_8B, 4096
    sbh = s * m.hidden
    act = memory.activation_bytes
    assert act(m, s, recompute="none") == m.layers * sbh * (34 + 5 * m.heads * s / m.hidden)
    assert act(m, s, recompute="selective") == m.layers * sbh * 34
    assert act(m, s, recompute="full") == m.layers * sbh * 2
    assert act(m, s, tp=8, recompute="selective") == m.layers * sbh * (10 + 24 / 8)
    assert act(m, s, tp=8, sp=True, recompute="selective") == m.layers * sbh * 34 / 8
    # Activations grow linearly with the micro-batch.
    assert act(m, s, micro_batch=4) == 4 * act(m, s)
    with pytest.raises(ValueError):
        act(m, s, recompute="some")


def test_reproduces_the_playbook_charts(memory, playbook_figures):
    """Every bar of the four playbook charts, with the charts' assumptions: no FP32
    master copy, selective recomputation, micro-batch 1, GiB."""
    recipe = memory.Recipe(master_bytes=0)
    by_name = {m.name: m for m in memory.MODELS}
    for _chart, panel, model, settings, seqs, bars in playbook_figures.CASES:
        m, layout = by_name[model], memory.Layout(panel, **settings)
        static = memory.static_bytes(m, layout, recipe)
        for part in ("weights", "gradients", "optimizer"):
            # The playbook rounds the 8B model's weights to 15.0 GiB (0.3% high).
            assert static[part] / memory.GiB == pytest.approx(bars[part], rel=0.005), panel
        for seq, expected in zip(seqs, bars["activations"], strict=True):
            got = memory.activation_bytes(m, seq, 1, layout.tp, layout.sp, "selective")
            assert got / memory.GiB == pytest.approx(expected, rel=1e-9), (panel, seq)


def tiny_llama(shape) -> nn.Module:
    """A Llama-shaped set of PyTorch layers with the sizes in `shape` (no forward pass)."""
    h, d = shape.hidden, shape.head_dim
    layers = nn.ModuleList()
    for _ in range(shape.layers):
        layers.append(
            nn.ModuleDict(
                {
                    "q": nn.Linear(h, shape.heads * d, bias=False),
                    "k": nn.Linear(h, shape.kv_heads * d, bias=False),
                    "v": nn.Linear(h, shape.kv_heads * d, bias=False),
                    "o": nn.Linear(shape.heads * d, h, bias=False),
                    "gate": nn.Linear(h, shape.ffn, bias=False),
                    "up": nn.Linear(h, shape.ffn, bias=False),
                    "down": nn.Linear(shape.ffn, h, bias=False),
                    "attn_norm": nn.RMSNorm(h),
                    "mlp_norm": nn.RMSNorm(h),
                }
            )
        )
    model = nn.ModuleDict(
        {"embed": nn.Embedding(shape.vocab, h), "layers": layers, "norm": nn.RMSNorm(h)}
    )
    if not shape.tied_embeddings:
        model["head"] = nn.Linear(h, shape.vocab, bias=False)
    return model


@pytest.mark.parametrize("tied", [True, False])
def test_param_count_matches_pytorch_layers(memory, tied):
    shape = memory.ModelShape("tiny", 1000, 64, 3, 8, 2, 8, 176, tied)
    model = tiny_llama(shape)
    assert sum(p.numel() for p in model.parameters()) == memory.param_count(shape)


def test_adamw_keeps_two_fp32_moments_per_parameter(memory):
    """The 8 bytes of moments per parameter are what torch.optim.AdamW really stores."""
    shape = memory.ModelShape("tiny", 1000, 64, 3, 8, 2, 8, 176, False)
    model = tiny_llama(shape)
    opt = torch.optim.AdamW(model.parameters())
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    moments = sum(
        t.numel() * t.element_size()
        for state in opt.state.values()
        for name, t in state.items()
        if name in ("exp_avg", "exp_avg_sq")
    )
    assert moments == memory.MIXED_ADAMW.moment_bytes * memory.param_count(shape)
