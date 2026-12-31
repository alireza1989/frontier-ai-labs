# Same as solution/backends.py: nothing to write in this file.
"""The two samplers: vLLM on the GPU, and transformers' `generate` for smoke runs on a CPU.

Both have the same three methods, so the rollouts and the training loop do not know which one
they drive:

- `set_adapter(path, version)` makes the sampler use the LoRA adapter saved in `path` (None for
  the base model). This is the weight sync: the trainer saves its adapter, the sampler loads it.
- `generate(prompts, max_tokens, stop_ids, temperature)` samples one reply per prompt (a list of
  token ids, with one token budget per prompt) and returns `rollout.Sample`s with the sampled
  token ids and the sampler's log-probability of each.

vLLM's behaviour here was checked against its source at v0.36.0
(https://github.com/vllm-project/vllm/tree/v0.36.0): `SamplingParams(logprobs=0)` returns the
sampled token's log-probability (vllm/sampling_params.py), computed from the raw logits unless
`logprobs_mode` says otherwise (vllm/config/model.py, default "raw_logprobs"), which is why the
training sampling uses temperature 1 with no top-p or top-k; a `LoRARequest` with a new
`lora_int_id` makes vLLM load the adapter from its path (vllm/lora/request.py); and
`LLM.generate` takes one SamplingParams per prompt (vllm/entrypoints/llm.py).
"""

from __future__ import annotations

from pathlib import Path

from .rollout import Sample


class VLLMSampler:
    """vLLM's offline engine with LoRA enabled. Its engine runs in a child process on the first
    visible GPU, so a trainer in this process can use another GPU (the split layout) or share it
    (the colocate layout, where `gpu_memory` leaves the trainer room)."""

    def __init__(
        self,
        model: str,
        revision: str | None,
        dtype: str,
        gpu_memory: float,
        max_model_len: int,
        lora_rank: int,
        seed: int,
    ):
        from vllm import LLM

        # vLLM's LoRA kernels take only float16 or bfloat16 inputs (lora_shrink_op.py), so a
        # float32 setting, used by the smoke run so it also works on a CPU, is served in bfloat16.
        self.llm = LLM(
            model=model,
            revision=revision,
            tokenizer_revision=revision,
            dtype="bfloat16" if dtype == "float32" else dtype,
            gpu_memory_utilization=gpu_memory,
            max_model_len=max_model_len,
            enable_lora=True,
            max_lora_rank=lora_rank,
            max_loras=1,
            enable_prefix_caching=True,  # the 8 samples of a prompt share its prefix
            seed=seed,
        )
        self.lora = None

    def set_adapter(self, path: Path | None, version: int) -> None:
        from vllm.lora.request import LoRARequest

        if path is None:
            self.lora = None
            return
        # A new id per version: vLLM caches adapters by id and would otherwise keep the old one.
        self.lora = LoRARequest(f"v{version}", version + 1, str(path))
        # A one-token request loads the adapter now, so loading counts as sync, not generation.
        self.generate([[0]], [1], [], 1.0)

    def generate(self, prompts, max_tokens, stop_ids, temperature) -> list[Sample]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        params = [
            SamplingParams(
                temperature=temperature,
                top_p=1.0,
                top_k=0,
                max_tokens=m,
                logprobs=0,  # the sampled token's log-probability only
                stop_token_ids=stop_ids,
                detokenize=False,  # the rollout decodes; this keeps the engine's work on the GPU
            )
            for m in max_tokens
        ]
        outs = self.llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts],
            params,
            use_tqdm=False,
            lora_request=self.lora,
        )
        samples = []
        for out in outs:
            c = out.outputs[0]
            ids = list(c.token_ids)
            lps = [c.logprobs[i][t].logprob for i, t in enumerate(ids)]
            samples.append(Sample(ids, lps, "length" if c.finish_reason == "length" else "stop"))
        return samples


class HFSampler:
    """transformers' `generate` on a peft copy of the model, for smoke runs without vLLM. It
    computes each sampled token's log-probability from the raw logits, as vLLM does."""

    def __init__(self, model_path: str, dtype: str, lora_rank: int, lora_alpha: int, device):
        import torch
        from peft import get_peft_model
        from transformers import AutoModelForCausalLM

        from .loop import lora_config

        base = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype))
        self.model = get_peft_model(base, lora_config(lora_rank, lora_alpha)).to(device).eval()
        self.device = device
        self.pad = base.config.pad_token_id

    def set_adapter(self, path: Path | None, version: int) -> None:
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        if path is None:  # the base model: zero the adapter's B matrices
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    if "lora_B" in name:
                        p.zero_()
            return
        set_peft_model_state_dict(self.model, load_file(Path(path) / "adapter_model.safetensors"))

    def generate(self, prompts, max_tokens, stop_ids, temperature) -> list[Sample]:
        import torch

        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), self.pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, p in enumerate(prompts):  # left padding, as generation needs
            ids[i, width - len(p) :] = torch.tensor(p)
            att[i, width - len(p) :] = 1
        sample = temperature > 0
        with torch.no_grad():
            out = self.model.generate(
                input_ids=ids.to(self.device),
                attention_mask=att.to(self.device),
                max_new_tokens=max(max_tokens),
                do_sample=sample,
                temperature=temperature if sample else None,
                top_k=0 if sample else None,
                top_p=1.0 if sample else None,
                eos_token_id=stop_ids,
                pad_token_id=self.pad,
                output_logits=True,
                return_dict_in_generate=True,
            )
        new = out.sequences[:, width:].cpu()
        logp = torch.stack(out.logits, 1).float().log_softmax(-1).cpu()  # raw logits, as vLLM
        samples = []
        for i, limit in enumerate(max_tokens):
            toks, lps, finish = [], [], "length"
            for t in range(min(limit, new.shape[1])):
                tid = int(new[i, t])
                toks.append(tid)
                lps.append(float(logp[i, t, tid]))
                if tid in stop_ids:
                    finish = "stop"
                    break
            samples.append(Sample(toks, lps, finish))
        return samples
