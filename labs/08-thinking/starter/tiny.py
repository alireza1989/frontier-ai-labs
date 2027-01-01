# Same as solution/tiny.py: nothing to write in this file.
"""Tiny random stand-ins for Qwen3-1.7B-Base and Qwen3-8B, for smoke runs and the CPU tests.

They have Qwen3's architecture (two or three layers of width 128, with 32-dimensional attention
heads, a size vLLM's attention kernels accept), a byte-level BPE tokenizer trained on the spot on
a few lines of text, and the special tokens the real tokenizer has. Their weights are random, so
they write nonsense: they exist so that every training loop, checkpoint, resume and evaluation in
Tier 1 runs on a laptop CPU in seconds with no download.
"""

from __future__ import annotations

from pathlib import Path

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
CORPUS = [
    "A conversation between User and Assistant. The user asks a question, and the Assistant",
    "solves it. <think> reasoning process here </think> <answer> answer here </answer>",
    "User: What is 3 plus 4? Assistant: <think> 3 + 4 = 7. Wait, let me verify. </think>",
    "Using the numbers [1, 2, 3], write an equation that equals 6. 0123456789 (1 + 2) * 3",
    "Put only the final answer inside the answer tags, for example <answer> 42 </answer>.",
]


def tokenizer():
    """A byte-level BPE tokenizer with Qwen3's special tokens; eos and pad are <|endoftext|>,
    as in Qwen3-1.7B-Base."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast

    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(CORPUS * 4, vocab_size=500, min_frequency=1, special_tokens=SPECIAL)
    return PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<|endoftext|>", pad_token="<|endoftext|>"
    )


def make(out: Path, seed: int, hidden: int = 128, layers: int = 2) -> Path:
    """Save a random Qwen3 model and the tiny tokenizer to `out` (once) and return `out`."""
    if (out / "config.json").exists():
        return out
    import torch
    from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM

    tok = tokenizer()
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        bos_token_id=None,
    )
    model = Qwen3ForCausalLM(config)
    model.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, do_sample=False)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def models(root: Path) -> dict[str, Path]:
    """Paths of the tiny base model and the tiny teacher (one layer deeper) under `root`."""
    return {
        "base": make(root / "tiny" / "base", seed=0),
        "teacher": make(root / "tiny" / "teacher", seed=1, layers=3),
    }
