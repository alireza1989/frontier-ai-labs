# Same as solution/mg.py: nothing to write in this file.
"""Run Matrix-Game 3.0 from Python, with scripted actions and a clock (steps 5 to 7).

These run in the `tier1-matrixgame/` environment on an NVIDIA GPU. torch and Matrix-Game's
own code are imported inside the functions, so the lab's CPU tests can import this file.

Matrix-Game 3.0 is not a pip package. `fetch_code` downloads its repository at a pinned
commit into vendor/ (which git ignores) and `fetch_weights` downloads the model from the
Hugging Face Hub at a pinned revision (no login needed; the repo is not gated). Only the
distilled model is downloaded, not the 13 GB base model, which needs 50 sampling steps.

`Runner` builds Matrix-Game's own pipeline (pipeline/inference_pipeline.py, the one
generate.py uses without --interactive) on one GPU and calls its `generate` method, with
four changes made from outside, without editing their code:

- the actions come from the arrays I pass instead of the random benchmark actions of
  `get_data` (utils/utils.py), and the camera path is computed from them with their own
  functions, exactly as `get_data` does;
- `process_video` (utils/visualize.py), which would draw the keys and a mouse icon on the
  frames and write an MP4, is replaced by a function that keeps the plain frames, since
  steps 6 and 7 measure the pictures;
- `exit()`, which `generate` calls at the end, raises an exception that `rollout` catches,
  so one loaded model can make many videos;
- the text encoder (umt5-xxl, 11 GB) encodes every prompt once and then moves to the CPU,
  so the GPU holds only the video model and the VAE while timing.

Timing: the pipeline makes one chunk of frames per iteration (57 frames, then 40), and
decodes each chunk with the VAE right after denoising it (no --use_async_vae, which needs a
second GPU). The clock stops after every decode, with the GPU synchronised, so the time of
chunk i is the wall time between the end of chunk i - 1 and the end of chunk i, everything
included. CUDA events around every call of the diffusion transformer (DiT) split that into
DiT time and the rest.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import logging
import sys
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
MG_COMMIT = "51913b2bfa78a6d54de912b8348b1d318f4d36e2"  # main on 29 October 2026
MG_URL = f"https://github.com/SkyworkAI/Matrix-Game/archive/{MG_COMMIT}.tar.gz"
MG_DIR = LAB / "vendor" / f"Matrix-Game-{MG_COMMIT}" / "Matrix-Game-3"
HF_REPO = "Skywork/Matrix-Game-3.0"
HF_REVISION = "d4c84ef2b8e9028a00a5d58b6be2df04f1cb6042"  # main on 26 October 2026
HF_FILES = [
    "base_distilled_model/*",
    "google/umt5-xxl/*",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "Wan2.2_VAE.pth",
    "MG-LightVAE.pth",
    "MG-LightVAE_v2.pth",
]
HEIGHT, WIDTH = 704, 1280
SIZE = "704*1280"
STEPS = 3  # sampling steps of the distilled model, as in Matrix-Game's README command

# The VAE options. Matrix-Game's README command uses mg_lightvae (decoder pruned by 50%);
# generate.py's default is mg_lightvae_v2 (75%), which the report's speed table uses.
VAE_TYPES = ("mg_lightvae", "mg_lightvae_v2", "wan")


def fetch_code() -> Path:
    """Matrix-Game's code at MG_COMMIT, downloaded once into vendor/. Returns the folder
    of Matrix-Game 3.0. Only that folder is unpacked from the archive."""
    if (MG_DIR / "generate.py").exists():
        return MG_DIR
    print(f"Downloading Matrix-Game {MG_COMMIT[:7]} into {MG_DIR.relative_to(LAB)}")
    prefix = f"Matrix-Game-{MG_COMMIT}/Matrix-Game-3/"
    MG_DIR.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "matrix-game.tar.gz"
        urllib.request.urlretrieve(MG_URL, archive)
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.name.startswith(prefix)]
            tar.extractall(MG_DIR.parent.parent, members=members, filter="data")
    return MG_DIR


def fetch_weights() -> Path:
    """The distilled model, the text encoder and the VAEs (about 44 GB), in the Hugging
    Face cache. Returns the folder to pass as Matrix-Game's --ckpt_dir."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(HF_REPO, revision=HF_REVISION, allow_patterns=HF_FILES))


def scene(name: str):
    """A demo picture and its prompt from Matrix-Game-3/demo_images/<name>, cropped to the
    model's 1,280 x 704 the way Matrix-Game's own transform does (CenterCropResizeVideo:
    the 1,280 x 720 pictures lose 8 rows at the top and 8 at the bottom)."""
    from PIL import Image

    folder = fetch_code() / "demo_images" / name
    image = Image.open(folder / "image.png").convert("RGB")
    prompt = (folder / "prompt.txt").read_text().strip()
    w, h = image.size
    scale = max(WIDTH / w, HEIGHT / h)
    image = image.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    left, top = (image.width - WIDTH) // 2, (image.height - HEIGHT) // 2
    return image.crop((left, top, left + WIDTH, top + HEIGHT)), prompt


def attention_choice(requested: str) -> str:
    """Matrix-Game's --fa_version: "2" for FlashAttention 2 if it imports, "0" for
    PyTorch's scaled_dot_product_attention. FlashAttention 3 (the report's choice on
    H-series GPUs) has no wheel for this torch, so it is not offered."""
    if requested == "sdpa":
        return "0"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        if requested == "flash2":
            raise
        return "0"
    return "2"


def make_args(ckpt_dir: Path, vae_type: str, use_int8: bool, fa_version: str, **over):
    """The argparse namespace Matrix-Game's generate.py would build, with the settings of
    its README command (3 steps, int8, compiled VAE decoder) unless overridden."""
    args = argparse.Namespace(
        size=SIZE,
        ckpt_dir=str(ckpt_dir),
        ulysses_size=1,
        t5_fsdp=False,
        t5_cpu=False,
        dit_fsdp=False,
        prompt="",
        seed=42,
        image="",
        num_iterations=12,
        convert_model_dtype=False,
        output_dir=str(LAB / "outputs" / "matrix-game"),
        save_name="video",
        sample_shift=5.0,  # wan/configs: matrix_game3.sample_shift
        sample_guide_scale=5.0,  # unused by the distilled model (no guidance)
        num_inference_steps=STEPS,
        lightvae_pruning_rate=None,
        use_async_vae=False,
        async_vae_warmup_iters=0,
        compile_vae=True,
        vae_type=vae_type,
        use_int8=use_int8,
        verify_quant=False,
        fa_version=fa_version,
        interactive=False,
        use_base_model=False,
    )
    for key, value in over.items():
        setattr(args, key, value)
    return args


class _Finished(Exception):
    """Raised in place of the exit() at the end of Matrix-Game's generate()."""


class DecodeFailed(RuntimeError):
    """Matrix-Game's VAE decode failed. Its `stream_decode` catches every exception, logs
    it and returns no frames, and `generate` would then crash on the missing frames; this
    error carries the message it logged instead (for example "CUDA out of memory")."""

    @property
    def out_of_memory(self) -> bool:
        return "out of memory" in str(self).lower()


class _LastError(logging.Handler):
    """Keeps the last ERROR message logged, so DecodeFailed can say what went wrong."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.message = ""

    def emit(self, record):
        self.message = record.getMessage()


@dataclass
class Rollout:
    frames: np.ndarray  # (T, 704, 1280, 3) uint8
    chunks: list[dict] = field(default_factory=list)  # frames, seconds, dit/vae seconds
    total_seconds: float = 0.0
    peak_gpu_gib: float = 0.0


class _CachedText:
    """Stands in for Matrix-Game's T5EncoderModel: returns embeddings made earlier."""

    def __init__(self, cache: dict):
        self.cache = cache

    def __call__(self, texts, device):
        return [self.cache[t].to(device) for t in texts]


class Runner:
    """One Matrix-Game 3.0 pipeline on GPU 0, ready to make many videos."""

    def __init__(
        self,
        prompts: list[str],
        use_int8: bool = True,
        vae_type: str = "mg_lightvae",
        attention: str = "auto",
        compile_vae: bool = True,
    ):
        import torch

        code = fetch_code()
        self.ckpt_dir = fetch_weights()
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        from pipeline import inference_pipeline
        from wan.configs import WAN_CONFIGS

        self.module = inference_pipeline
        self.config = WAN_CONFIGS["matrix_game3"]
        self.fa_version = attention_choice(attention)
        self.use_int8, self.compile_vae = use_int8, compile_vae
        self.args = make_args(
            self.ckpt_dir, vae_type, use_int8, self.fa_version, compile_vae=compile_vae
        )
        print(f"Loading Matrix-Game 3.0 (int8={use_int8}, vae={vae_type}, fa={self.fa_version})")
        t0 = time.perf_counter()
        self.pipe = inference_pipeline.MatrixGame3Pipeline(
            config=self.config,
            checkpoint_dir=str(self.ckpt_dir),
            device_id=0,
            rank=0,
            args=self.args,
            fa_version=self.fa_version,
        )
        self.load_seconds = time.perf_counter() - t0
        self.vae_type = vae_type
        texts = list(dict.fromkeys([*prompts, self.config.sample_neg_prompt]))
        with torch.no_grad():
            cache = {t: self.pipe.text_encoder([t], device=self.pipe.device)[0] for t in texts}
        self.pipe.text_encoder.model.to("cpu")
        self.pipe.text_encoder = _CachedText({t: v.cpu() for t, v in cache.items()})
        gc.collect()
        torch.cuda.empty_cache()
        self._install_dit_timer()

    def dit_parameters(self) -> int:
        """Parameters and buffers of the diffusion transformer (int8 weights are buffers)."""
        model = self.pipe.model
        return sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())

    def set_vae(self, vae_type: str) -> None:
        """Swap the VAE without reloading the video model."""
        import torch
        from pipeline.vae_config import get_vae_config, load_vae

        if vae_type == self.vae_type:
            return
        self.pipe.vae = None
        gc.collect()
        torch.cuda.empty_cache()
        # get_vae_config writes a pruning rate into args, so each VAE gets fresh args.
        self.args = make_args(
            self.ckpt_dir,
            vae_type,
            self.use_int8,
            self.fa_version,
            compile_vae=self.compile_vae,
        )
        self.pipe.vae = load_vae(device_id=0, args=self.args)
        self.pipe.vae_config_dict = get_vae_config(self.args)
        self.vae_type = vae_type

    def _install_dit_timer(self) -> None:
        import torch

        self._dit_events: list = []

        def before(module, args, kwargs):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._dit_events.append([start, None])

        def after(module, args, kwargs, output):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._dit_events[-1][1] = end

        self.pipe.model.register_forward_pre_hook(before, with_kwargs=True)
        self.pipe.model.register_forward_hook(after, with_kwargs=True)

    @contextlib.contextmanager
    def _patched(self, keyboard, mouse, clock: list, captured: dict):
        """Swap in scripted actions, frame capture, a timed VAE decode and no exit()."""
        import torch
        from utils.cam_utils import get_extrinsics
        from utils.utils import compute_all_poses_from_actions

        module = self.module
        original_get_data = module.get_data

        def scripted_get_data(num_frames, height, width, pil_image, device=None, dtype=None):
            image, _, _, _ = original_get_data(num_frames, height, width, pil_image, device, dtype)
            kb = torch.as_tensor(keyboard[:num_frames], dtype=torch.float32)
            ms = torch.as_tensor(mouse[:num_frames], dtype=torch.float32)
            poses = compute_all_poses_from_actions(kb, ms, first_pose=np.zeros(5))
            rotations = np.concatenate([np.zeros((len(poses), 1)), poses[:, 3:5]], axis=1)
            extrinsics = get_extrinsics(rotations.tolist(), poses[:, :3].tolist())
            return (
                image,
                extrinsics,
                kb.to(device, dtype).unsqueeze(0),
                ms.to(device, dtype).unsqueeze(0),
            )

        def capture(video, *args, **kwargs):
            captured["frames"] = video

        def finished(*args, **kwargs):
            raise _Finished

        vae = self.pipe.vae
        original_decode = vae.stream_decode
        last_error = _LastError()

        def timed_decode(*args, **kwargs):
            out = original_decode(*args, **kwargs)
            if out[0] is None:
                raise DecodeFailed(last_error.message or "stream_decode returned no frames")
            torch.cuda.synchronize()
            dit = sum(s.elapsed_time(e) for s, e in self._dit_events if e is not None) / 1000
            self._dit_events.clear()
            clock.append((time.perf_counter(), int(out[0].shape[2]), dit))
            return out

        saved = {"process_video": module.process_video}
        if keyboard is not None:
            module.get_data = scripted_get_data
        module.process_video = capture
        module.exit = finished
        vae.stream_decode = timed_decode
        logging.basicConfig()  # keeps Matrix-Game's own messages on stderr, as without us
        logging.getLogger().addHandler(last_error)
        try:
            yield
        finally:
            logging.getLogger().removeHandler(last_error)
            module.get_data = original_get_data
            module.process_video = saved["process_video"]
            del module.exit
            del vae.stream_decode  # back to the class's own method

    def rollout(self, image, prompt: str, seed: int, chunks: int, keyboard=None, mouse=None):
        """Make one video of `chunks` chunks from `image` and `prompt`.

        `keyboard` (T, 6) and `mouse` (T, 2) give the action of every frame, T at least
        the video's length; without them the pipeline draws its own random benchmark
        actions, as generate.py does. Returns a Rollout with the frames and the clock.
        """
        import torch
        from utils.misc import set_seed
        from wan.configs import MAX_AREA_CONFIGS

        n_frames = 57 + 40 * (chunks - 1)
        if keyboard is not None and (len(keyboard) < n_frames or len(mouse) < n_frames):
            raise ValueError(f"need actions for {n_frames} frames, got {len(keyboard)}")
        self.args.num_iterations = chunks
        self.args.seed = seed
        set_seed(seed)
        clock: list = []
        captured: dict = {}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self._dit_events.clear()
        start = time.perf_counter()
        with self._patched(keyboard, mouse, clock, captured):
            try:
                self.pipe.generate(
                    prompt,
                    image,
                    max_area=MAX_AREA_CONFIGS[SIZE],
                    shift=self.args.sample_shift,
                    num_inference_steps=self.args.num_inference_steps,
                    guide_scale=self.args.sample_guide_scale,
                    seed=seed,
                    use_base_model=False,
                    args=self.args,
                )
            except _Finished:
                pass
        total = time.perf_counter() - start
        frames = np.asarray(captured["frames"])
        if len(frames) != n_frames:
            raise RuntimeError(f"expected {n_frames} frames, got {len(frames)}")
        records, last = [], start
        for i, (stamp, count, dit) in enumerate(clock):
            records.append(
                {
                    "chunk": i,
                    "frames": count,
                    "seconds": stamp - last,
                    "dit_seconds": dit,
                }
            )
            last = stamp
        peak = torch.cuda.max_memory_allocated() / 2**30
        # Hand back the decoder's freed blocks, so the next video (or the DINOv2 and RAFT
        # models of steps 6 and 7) starts from an unfragmented pool.
        torch.cuda.empty_cache()
        return Rollout(frames=frames, chunks=records, total_seconds=total, peak_gpu_gib=peak)

    def close(self) -> None:
        import torch

        del self.pipe
        gc.collect()
        torch.cuda.empty_cache()


def steady_state(chunks: list[dict], skip: int = 2) -> dict:
    """Frames per second and latency from a rollout's chunk records.

    The first `skip` chunks are left out: the first is a different size (57 frames, no
    memory) and pays one-off costs (Triton compiles the int8 kernels for new shapes), and
    the VAE decoder is compiled with torch.compile during the second. For the rest:

    - fps: frames made divided by the time it took, over all those chunks.
    - chunk_seconds: the median time of one chunk. Matrix-Game turns a chunk's actions
      into all of its frames at once, so this is also the latency from an action to the
      first frame that shows it, in this serial setup.
    - seconds_per_frame: chunk time divided by the frames in a chunk.
    """
    rest = chunks[skip:]
    if not rest:
        raise ValueError(f"need more than {skip} chunks")
    frames = sum(c["frames"] for c in rest)
    seconds = sum(c["seconds"] for c in rest)
    median = float(np.median([c["seconds"] for c in rest]))
    return {
        "chunks_used": len(rest),
        "fps": frames / seconds,
        "chunk_seconds": median,
        "seconds_per_frame": median / float(np.median([c["frames"] for c in rest])),
        "dit_share": sum(c["dit_seconds"] for c in rest) / seconds,
    }
