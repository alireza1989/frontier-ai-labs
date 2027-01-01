# Same as solution/tiny.py: nothing to write in this file.
"""A tiny random stand-in for Qwen3-1.7B, for smoke runs and the CPU tests.

It has Qwen3's architecture (two layers of width 128, 32-dimensional attention heads, a size
vLLM's attention kernels accept), a byte-level BPE tokenizer trained on the spot on the lab's
prompt text, the special tokens the prompts and the tool calls use, and a small chat template
that writes tool results and the reply prompt the way Qwen3's template does. Its weights are
random, so it writes nonsense: it exists so the rollouts, the training loop, checkpoints, resumes
and evaluations of Tier 1 run on a laptop CPU in seconds with no download.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import db as shop
from . import session
from . import tasks as T

SPECIAL = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]

# Enough of Qwen3's chat format for this lab: a tools block, user, assistant and tool turns, and
# the reply prompt with an empty thinking block when thinking is off.
CHAT_TEMPLATE = (
    "{% if tools %}<|im_start|>system\n# Tools\n<tools>"
    "{% for tool in tools %}\n{{ tool | tojson }}{% endfor %}\n</tools><|im_end|>\n{% endif %}"
    "{% for message in messages %}"
    "{% if message.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ message.content }}"
    "\n</tool_response><|im_end|>\n"
    "{% elif message.role == 'assistant' %}<|im_start|>assistant\n{{ message.content }}"
    "{% for call in message.tool_calls or [] %}<tool_call>\n"
    '{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}'
    "\n</tool_call>{% endfor %}<|im_end|>\n"
    "{% else %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
    "{% endif %}{% endif %}"
)


def corpus() -> list[str]:
    """Text the tokenizer is trained on: the schema, a prompt, the tool and some SQL."""
    task = {"question": "How many customers are from Norway?"}
    return [
        shop.SCHEMA,
        T.prompt(task) + session.MULTI_TURN_NOTE,
        json.dumps(session.RUN_SQL_TOOL),
        "SELECT name, COUNT(*) FROM customers WHERE country = 'Norway' GROUP BY name",
        "```sql\nSELECT 1\n``` 0123456789 [[1, 2.5]] error: no such table",
    ]


def tokenizer():
    """A byte-level BPE tokenizer with the special tokens above; eos is <|im_end|> and pad is
    <|endoftext|>, as in Qwen3-1.7B."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast

    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus() * 4, vocab_size=1200, min_frequency=1, special_tokens=SPECIAL)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    tok.chat_template = CHAT_TEMPLATE
    return tok


def make(out: Path, seed: int = 0, hidden: int = 128, layers: int = 2) -> Path:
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
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        bos_token_id=None,
    )
    model = Qwen3ForCausalLM(config)
    model.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, do_sample=False)
    tmp = out.with_name(out.name + ".tmp")
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    tmp.rename(out)
    return out
