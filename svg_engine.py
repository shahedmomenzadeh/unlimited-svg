"""Shared model loading, hardware detection, and fast streaming inference for baidu/Unlimited-SVG."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import struct
import sys
import threading
import time
import traceback
import types
from pathlib import Path
from typing import Iterator

import safetensors.torch as _st_torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.modeling_utils as _t_mu
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)
from transformers.models.llama.modeling_llama import LlamaSdpaAttention

MODEL_ID = os.environ.get("UNLIMITED_SVG_MODEL", "baidu/Unlimited-SVG")
PROMPT = "<image> SVG:"
INPUT_RESOLUTION = 2048
CONTEXT = 32768
DEFAULT_MAX_NEW_TOKENS = 12288
MAX_NEW_TOKENS = 30000
IMAGE_TOKEN_ID = 128815
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4

_ST_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_CUDA_GRAPH_BUCKETS = (2048, 4096, 8192)


def detect_hardware() -> dict:
    """Inspect system RAM, GPU VRAM, CUDA/MPS availability, and bitsandbytes support."""
    ram_total_gib = 0.0
    ram_avail_gib = 0.0
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total_gib = round(vm.total / (1024**3), 2)
        ram_avail_gib = round(vm.available / (1024**3), 2)
    except Exception:
        pass

    has_cuda = bool(torch.cuda.is_available())
    gpu_name = None
    vram_total_gib = 0.0
    vram_free_gib = 0.0
    if has_cuda:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_free_gib = round(free_b / (1024**3), 2)
            vram_total_gib = round(total_b / (1024**3), 2)
        except Exception:
            has_cuda = False

    has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    has_bnb = importlib.util.find_spec("bitsandbytes") is not None

    return {
        "ram_total_gib": ram_total_gib,
        "ram_avail_gib": ram_avail_gib,
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "vram_total_gib": vram_total_gib,
        "vram_free_gib": vram_free_gib,
        "has_mps": has_mps,
        "has_bnb": has_bnb,
    }


@contextlib.contextmanager
def _redirect_cuda_to(device: torch.device):
    """Redirect Tensor.cuda() to device when running on CPU or MPS so upstream
    modeling_unlimitedsvg.py's hardcoded .cuda() call works on non-CUDA hardware."""
    if device.type == "cuda":
        yield
        return
    orig_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *args, **kwargs: self.to(device)  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.Tensor.cuda = orig_cuda  # type: ignore[method-assign]


class _CancelCriteria(StoppingCriteria):
    """Stops token generation promptly when a threading.Event is set."""

    def __init__(self, cancel_event: threading.Event):
        self.cancel_event = cancel_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.cancel_event.is_set()


class StackedInt8MoE(nn.Module):
    """Fast MoE layer storing 64 routed experts as stacked per-channel INT8 tensors.

    Works uniformly on CUDA, Apple MPS, and CPU: eliminates the 64-expert Python loop
    and per-layer CPU-GPU sync in DeepseekV2MoE, and fuses gate+up projections.
    """

    def __init__(self, orig_moe: nn.Module, device: str | torch.device = "cuda", compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_experts_per_tok = orig_moe.num_experts_per_tok
        self.n_experts = len(orig_moe.experts)
        self.gate = orig_moe.gate
        self.shared_experts = orig_moe.shared_experts
        inter = orig_moe.config.moe_intermediate_size
        hidden = orig_moe.config.hidden_size
        self.register_buffer("gu_w", torch.empty((self.n_experts, 2 * inter, hidden), dtype=torch.int8, device=device))
        self.register_buffer("gu_s", torch.empty((self.n_experts, 2 * inter, 1), dtype=compute_dtype, device=device))
        self.register_buffer("d_w", torch.empty((self.n_experts, hidden, inter), dtype=torch.int8, device=device))
        self.register_buffer("d_s", torch.empty((self.n_experts, hidden, 1), dtype=compute_dtype, device=device))
        self.shared_gu: torch.Tensor | None = None

    def fuse_shared(self) -> None:
        if self.shared_experts is not None and hasattr(self.shared_experts, "gate_proj"):
            self.shared_gu = torch.cat(
                [self.shared_experts.gate_proj.weight.data, self.shared_experts.up_proj.weight.data], dim=0
            )
            del self.shared_experts.gate_proj
            del self.shared_experts.up_proj

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        identity = hidden_states
        orig_shape = hidden_states.shape
        compute_dtype = self.gu_s.dtype
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        x = hidden_states.view(-1, orig_shape[-1])
        if x.shape[0] == 1:
            ids = topk_idx[0]
            w_gu = self.gu_w[ids].to(compute_dtype).mul_(self.gu_s[ids])
            gu = torch.matmul(w_gu, x.T).squeeze(-1)
            gate, up = gu.chunk(2, dim=-1)
            h = F.silu(gate).mul_(up)
            w_d = self.d_w[ids].to(compute_dtype).mul_(self.d_s[ids])
            out = torch.bmm(w_d, h.unsqueeze(-1)).squeeze(-1)
            y = (out.to(topk_weight.dtype) * topk_weight[0].unsqueeze(-1)).sum(dim=0, keepdim=True)
            y = y.to(x.dtype).view(*orig_shape)
        else:
            T, H = x.shape
            K = topk_idx.shape[1]
            flat_ids = topk_idx.view(-1)
            order = flat_ids.argsort()
            sorted_ids = flat_ids[order]
            sorted_tok = order // K
            unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
            out_buf = torch.empty((T * K, H), dtype=x.dtype, device=x.device)
            offset = 0
            for eid, cnt in zip(unique_ids.tolist(), counts.tolist()):
                idx_slice = sorted_tok[offset : offset + cnt]
                tok_x = x[idx_slice]
                w_gu = self.gu_w[eid].to(compute_dtype) * self.gu_s[eid]
                gu = F.linear(tok_x, w_gu)
                g, u = gu.chunk(2, dim=-1)
                h = F.silu(g) * u
                w_d = self.d_w[eid].to(compute_dtype) * self.d_s[eid]
                out_buf[offset : offset + cnt] = F.linear(h, w_d)
                offset += cnt
            unsorted = torch.empty_like(out_buf)
            unsorted[order] = out_buf
            y = (unsorted.view(T, K, H).to(topk_weight.dtype) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.to(x.dtype).view(*orig_shape)

        if self.shared_experts is not None:
            if self.shared_gu is not None:
                s_gu = F.linear(identity, self.shared_gu)
                sg, su = s_gu.chunk(2, dim=-1)
                y = y + self.shared_experts.down_proj(F.silu(sg).mul_(su))
            else:
                y = y + self.shared_experts(identity)
        return y


def _quantize_int8_rowwise(t: torch.Tensor, scale_dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (t.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.round(t.float() / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(scale_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image_file(src_path: str | Path, dst_path: str | Path) -> Path:
    """Apply EXIF transpose, alpha flattening, and 2048x2048 gray padding."""
    dst = Path(dst_path)
    with Image.open(src_path) as img:
        padded = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(img)),
            (INPUT_RESOLUTION, INPUT_RESOLUTION),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
        padded.save(dst, "PNG")
    return dst


def resolve_mode(requested: str | None = None, hw: dict | None = None) -> str:
    """Choose precision/offload/device mode based on env var and detected RAM/VRAM."""
    mode = (requested or os.environ.get("UNLIMITED_SVG_MODE", "auto")).strip().lower()
    if mode == "cpu":
        return "cpu-int8"
    if mode != "auto":
        return mode

    hw = hw if hw is not None else detect_hardware()
    if hw["has_cuda"]:
        free_vram = hw["vram_free_gib"]
        ram_avail = hw["ram_avail_gib"]
        if free_vram >= 5.0:
            return "fast-int8"
        if free_vram >= 3.5 and hw["has_bnb"]:
            return "4bit"
        if free_vram >= 2.5 and (ram_avail == 0.0 or ram_avail >= 7.0):
            return "bf16-offload"
        return "cpu-int8"

    if hw["has_mps"] and (hw["ram_avail_gib"] == 0.0 or hw["ram_avail_gib"] >= 6.0):
        return "mps-int8"

    return "cpu-int8"


def _device_and_dtype_for_mode(mode: str, hw: dict) -> tuple[str, torch.dtype]:
    if mode in ("cpu-int8", "cpu", "cpu-fp32"):
        return "cpu", torch.float32
    if mode == "mps-int8":
        return ("mps" if hw.get("has_mps") else "cpu"), torch.float16
    if hw.get("has_cuda"):
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


class UnlimitedSVGEngine:
    """Manages local loading and optimized streaming generation for baidu/Unlimited-SVG."""

    def __init__(self, model_id: str = MODEL_ID, mode: str | None = None):
        self.model_id = model_id
        self.hardware = detect_hardware()
        self.requested_mode = mode or os.environ.get("UNLIMITED_SVG_MODE", "auto")
        self.active_mode = resolve_mode(self.requested_mode, self.hardware)
        self.device, self.dtype = _device_and_dtype_for_mode(self.active_mode, self.hardware)

        self.tokenizer = None
        self.model = None
        self.config = None
        self.format_messages = None
        self.text_encode = None
        self.load_pil_images = None
        self.BasicImageTransform = None
        self.ready = False
        self.load_error: str | None = None

        # Fast-decode state (used in fast-int8 / mps-int8 / cpu-int8 modes)
        self._fast_decode = False
        self._use_cuda_graphs = False
        self._cos_table: torch.Tensor | None = None
        self._sin_table: torch.Tensor | None = None
        self._k_cache: torch.Tensor | None = None
        self._v_cache: torch.Tensor | None = None
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._rate_history: list[float] = []

    @property
    def device_label(self) -> str:
        if not self.ready:
            return "loading…"
        if self.device == "cpu":
            return f"CPU · {self.active_mode}"
        if self.device == "mps":
            return f"Apple MPS · {self.active_mode}"
        gpu_name = torch.cuda.get_device_name(0)
        short = gpu_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        return f"{short} · {self.active_mode}"

    def load(self) -> None:
        """Download (if needed) and load tokenizer + model into memory."""
        t0 = time.perf_counter()
        hw = self.hardware
        print(
            f"[startup] hw: ram={hw['ram_avail_gib']}/{hw['ram_total_gib']} GiB, "
            f"cuda={hw['has_cuda']} ({hw['gpu_name']}, free={hw['vram_free_gib']}/{hw['vram_total_gib']} GiB), "
            f"mps={hw['has_mps']}, bnb={hw['has_bnb']} -> mode={self.active_mode}",
            flush=True,
        )
        model_path = snapshot_download(self.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

        weights = sorted(Path(model_path).glob("model*.safetensors"))
        needs_state_dict_trick = False
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                if shard.metadata() is None:
                    needs_state_dict_trick = True
        self._install_safetensors_compat()

        self.model = self._load_model(weights, model_path, needs_state_dict_trick)
        self.device, self.dtype = _device_and_dtype_for_mode(self.active_mode, self.hardware)

        module = sys.modules[type(self.model).__module__]
        self.format_messages = module.format_messages
        self.text_encode = module.text_encode
        self.load_pil_images = module.load_pil_images
        self.BasicImageTransform = module.BasicImageTransform
        self._install_chunked_sam_attention()
        self.ready = True
        dt = time.perf_counter() - t0
        vram = f", VRAM={torch.cuda.memory_allocated() / 1024**3:.2f} GiB" if self.device == "cuda" else ""
        print(f"[startup] model ready ({self.device_label}) in {dt:.1f}s{vram}", flush=True)

    @staticmethod
    def _install_safetensors_compat() -> None:
        """Fix Windows/transformers-4.46.3 safetensors loading issues on fallback paths."""
        if not getattr(_st_torch.load_file, "_unlimited_svg_patched", False):
            orig_st_load = _st_torch.load_file

            def _pread_load_file(filename, device="cpu", *, backend=None):
                chosen = backend if backend is not None else ("pread" if os.name == "nt" else "mmap")
                return orig_st_load(filename, device=device, backend=chosen)

            _pread_load_file._unlimited_svg_patched = True  # type: ignore[attr-defined]
            _st_torch.load_file = _pread_load_file
            _t_mu.safe_load_file = _pread_load_file

        if not getattr(_t_mu.load_state_dict, "_unlimited_svg_patched", False):
            orig_load_state_dict = _t_mu.load_state_dict

            def _compat_load_state_dict(checkpoint_file, *args, **kwargs):
                if isinstance(checkpoint_file, (str, os.PathLike)) and str(checkpoint_file).endswith(".safetensors"):
                    with safe_open(checkpoint_file, framework="pt") as shard:
                        if shard.metadata() is None:
                            return _st_torch.load_file(checkpoint_file)
                return orig_load_state_dict(checkpoint_file, *args, **kwargs)

            _compat_load_state_dict._unlimited_svg_patched = True  # type: ignore[attr-defined]
            _t_mu.load_state_dict = _compat_load_state_dict

    def _install_chunked_sam_attention(self) -> None:
        """Chunk SAM global attention along queries when H*W > 2048 to avoid 6 GiB attn_bias OOM."""
        sam = getattr(getattr(self.model, "model", None), "sam_model", None)
        if sam is None:
            return
        deepencoder_mod = sys.modules.get(type(sam).__module__)
        attn_cls = getattr(deepencoder_mod, "Attention", None)
        add_rel_pos = getattr(deepencoder_mod, "add_decomposed_rel_pos", None)
        if attn_cls is None or add_rel_pos is None or getattr(attn_cls.forward, "_chunked_patched", False):
            return

        orig_forward = attn_cls.forward

        def _chunked_attention_forward(attn_self, x: torch.Tensor) -> torch.Tensor:
            B, H, W, _ = x.shape
            seq_len = H * W
            if not attn_self.use_rel_pos or seq_len <= 2048:
                return orig_forward(attn_self, x)

            qkv = attn_self.qkv(x).reshape(B, seq_len, 3, attn_self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.reshape(3, B * attn_self.num_heads, seq_len, -1).unbind(0)
            rel_h, rel_w = add_rel_pos(q, attn_self.rel_pos_h, attn_self.rel_pos_w, (H, W), (H, W))
            q = q.view(B, attn_self.num_heads, seq_len, -1)
            k = k.view(B, attn_self.num_heads, seq_len, -1)
            v = v.view(B, attn_self.num_heads, seq_len, -1)
            rel_h = rel_h.view(B, attn_self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
            rel_w = rel_w.view(B, attn_self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))

            chunk_size = 512
            chunks = []
            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                bias = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).reshape(
                    B, attn_self.num_heads, end - start, seq_len
                )
                chunks.append(
                    torch.nn.functional.scaled_dot_product_attention(
                        q[:, :, start:end], k, v, attn_mask=bias
                    )
                )
            out = torch.cat(chunks, dim=2)
            out = out.view(B, attn_self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
            return attn_self.proj(out)

        _chunked_attention_forward._chunked_patched = True  # type: ignore[attr-defined]
        attn_cls.forward = _chunked_attention_forward
        for mod in sam.modules():
            if isinstance(mod, attn_cls) and hasattr(mod, "_old_forward"):
                mod._old_forward = types.MethodType(_chunked_attention_forward, mod)

    def _load_fast_int8(
        self,
        weights: list[Path],
        target_device: str,
        compute_dtype: torch.dtype,
        use_cuda_graphs: bool,
    ):
        """Stream safetensors directly to target_device (<0.5 GB peak CPU RAM overhead),
        quantize MoE experts to stacked per-channel INT8, swap to LlamaSdpaAttention,
        and fuse QKV/shared projections."""
        config = self.config
        config._attn_implementation = "eager"
        with init_empty_weights():
            model = AutoModel.from_config(config, trust_remote_code=True, torch_dtype=compute_dtype)

        for i, layer in enumerate(model.model.layers):
            layer.self_attn = LlamaSdpaAttention(config=config, layer_idx=i)

        moe_layers: dict[int, StackedInt8MoE] = {}
        for i, layer in enumerate(model.model.layers):
            if hasattr(layer.mlp, "experts"):
                layer.mlp = StackedInt8MoE(layer.mlp, device=target_device, compute_dtype=compute_dtype)
                moe_layers[i] = layer.mlp

        for shard_path in weights:
            with open(shard_path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
                data_start = 8 + header_len
                for name, info in header.items():
                    if name == "__metadata__":
                        continue
                    start, end = info["data_offsets"]
                    f.seek(data_start + start)
                    raw = bytearray(f.read(end - start))
                    t = torch.frombuffer(raw, dtype=_ST_DTYPE_MAP[info["dtype"]]).reshape(info["shape"])

                    if ".mlp.experts." in name:
                        parts = name.split(".")
                        layer_idx, exp_idx, proj = int(parts[2]), int(parts[5]), parts[6]
                        moe = moe_layers[layer_idx]
                        t_dev = t.to(device=target_device, dtype=compute_dtype)
                        q, s = _quantize_int8_rowwise(t_dev, scale_dtype=compute_dtype)
                        inter = moe.gu_w.shape[1] // 2
                        if proj == "gate_proj":
                            moe.gu_w[exp_idx, :inter] = q
                            moe.gu_s[exp_idx, :inter] = s
                        elif proj == "up_proj":
                            moe.gu_w[exp_idx, inter:] = q
                            moe.gu_s[exp_idx, inter:] = s
                        elif proj == "down_proj":
                            moe.d_w[exp_idx] = q
                            moe.d_s[exp_idx] = s
                        continue

                    parts = name.split(".")
                    mod = model
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    attr = parts[-1]
                    t_dev = t.to(device=target_device, dtype=compute_dtype if t.is_floating_point() else t.dtype)
                    if attr in mod._parameters:
                        mod._parameters[attr] = nn.Parameter(t_dev, requires_grad=False)
                    elif attr in mod._buffers:
                        mod._buffers[attr] = t_dev
                    else:
                        setattr(mod, attr, nn.Parameter(t_dev, requires_grad=False))

        # Materialize any non-checkpoint buffers (e.g. vision position_ids, rotary inv_freq)
        for name, buf in list(model.named_buffers()):
            if buf.device.type != target_device:
                parts = name.split(".")
                mod = model
                for p in parts[:-1]:
                    mod = getattr(mod, p)
                if buf.device.type == "meta":
                    if parts[-1] == "position_ids":
                        mod._buffers[parts[-1]] = torch.arange(buf.shape[-1], device=target_device).unsqueeze(0)
                    else:
                        mod._buffers[parts[-1]] = torch.zeros(buf.shape, dtype=buf.dtype, device=target_device)
                else:
                    mod._buffers[parts[-1]] = buf.to(target_device)

        for moe in moe_layers.values():
            moe.fuse_shared()

        # Precompute RoPE cos/sin table and fuse QKV weights for single-token decode
        base = config.rope_theta
        n_heads = config.num_attention_heads
        head_dim = config.hidden_size // n_heads
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=target_device).float() / head_dim)
        )
        t_pos = torch.arange(CONTEXT, device=target_device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_table = emb.cos().to(compute_dtype)
        self._sin_table = emb.sin().to(compute_dtype)

        for layer in model.model.layers:
            attn = layer.self_attn
            attn.qkv_w = torch.cat(
                [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0
            )
            attn.rotary_emb.register_buffer("inv_freq", inv_freq.clone(), persistent=False)

        self._graphs.clear()
        self._use_cuda_graphs = use_cuda_graphs
        if use_cuda_graphs:
            max_graph_len = _CUDA_GRAPH_BUCKETS[-1]
            n_layers = len(model.model.layers)
            self._k_cache = torch.zeros(
                (n_layers, 1, n_heads, max_graph_len, head_dim), dtype=compute_dtype, device=target_device
            )
            self._v_cache = torch.zeros(
                (n_layers, 1, n_heads, max_graph_len, head_dim), dtype=compute_dtype, device=target_device
            )
        else:
            self._k_cache = None
            self._v_cache = None
        self._fast_decode = True
        return model.eval()

    def _load_model(self, weights: list[Path], model_path: str, needs_state_dict_trick: bool):
        if self.active_mode == "fast-int8":
            try:
                return self._load_fast_int8(weights, "cuda", torch.bfloat16, use_cuda_graphs=True)
            except Exception as exc:
                traceback.print_exc()
                print(f"[startup] fast-int8 load failed ({exc!r}); falling back to 4bit", flush=True)
                self.active_mode = "4bit" if self.hardware.get("has_bnb") else "bf16-offload"
                self._fast_decode = False

        if self.active_mode == "mps-int8":
            try:
                return self._load_fast_int8(weights, "mps", torch.float16, use_cuda_graphs=False)
            except Exception as exc:
                traceback.print_exc()
                print(f"[startup] mps-int8 load failed ({exc!r}); falling back to cpu-int8", flush=True)
                self.active_mode = "cpu-int8"
                self._fast_decode = False

        common = dict(
            trust_remote_code=True,
            use_safetensors=True,
            attn_implementation="eager",
        )

        if self.active_mode == "4bit":
            if self.hardware.get("has_bnb"):
                try:
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        llm_int8_skip_modules=["sam_model", "vision_model", "projector", "lm_head"],
                    )
                    return AutoModel.from_pretrained(
                        model_path,
                        torch_dtype=torch.bfloat16,
                        quantization_config=bnb_config,
                        device_map={"": 0},
                        low_cpu_mem_usage=True,
                        **common,
                    ).eval()
                except Exception as exc:
                    print(f"[startup] 4bit load failed ({exc!r}); falling back to bf16-offload", flush=True)
            self.active_mode = "bf16-offload"

        if self.active_mode == "8bit":
            if self.hardware.get("has_bnb"):
                try:
                    bnb_config = BitsAndBytesConfig(
                        load_in_8bit=True,
                        llm_int8_skip_modules=["sam_model", "vision_model", "projector", "lm_head"],
                    )
                    return AutoModel.from_pretrained(
                        model_path,
                        torch_dtype=torch.bfloat16,
                        quantization_config=bnb_config,
                        device_map={"": 0},
                        low_cpu_mem_usage=True,
                        **common,
                    ).eval()
                except Exception as exc:
                    print(f"[startup] 8bit load failed ({exc!r}); falling back to bf16-offload", flush=True)
            self.active_mode = "bf16-offload"

        if self.active_mode == "bf16-offload":
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                gpu_budget_gib = max(2.5, (free_bytes / (1024**3)) - 2.0)
                device_map = self._build_offload_map(gpu_budget_gib)
                print(f"[startup] using bf16-offload (gpu budget ~{gpu_budget_gib:.1f} GiB)", flush=True)
                return AutoModel.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    device_map=device_map,
                    low_cpu_mem_usage=True,
                    **common,
                ).eval()
            except Exception as exc:
                print(f"[startup] bf16-offload failed ({exc!r}); falling back to cpu-int8", flush=True)
                self.active_mode = "cpu-int8"

        if self.active_mode in ("cpu-int8", "cpu"):
            try:
                return self._load_fast_int8(weights, "cpu", torch.float32, use_cuda_graphs=False)
            except Exception as exc:
                traceback.print_exc()
                print(f"[startup] cpu-int8 load failed ({exc!r}); falling back to cpu-fp32", flush=True)
                self.active_mode = "cpu-fp32"
                self._fast_decode = False

        if self.active_mode == "cpu-fp32":
            return AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                **common,
            ).eval()

        # Full GPU bfloat16 load
        load_options: dict = {"low_cpu_mem_usage": True}
        if needs_state_dict_trick and weights:
            load_options = {"low_cpu_mem_usage": False, "state_dict": _st_torch.load_file(weights[0])}
        try:
            return AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                **load_options,
                **common,
            ).eval().cuda()
        except Exception as exc:
            print(f"[startup] primary bf16 load failed ({exc!r}); retrying low_cpu_mem_usage", flush=True)
            return AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                **common,
            ).eval().cuda()

    @staticmethod
    def _build_offload_map(gpu_budget_gib: float) -> dict[str, int | str]:
        remaining_gib = max(0.0, gpu_budget_gib - 1.5)
        moe_layers_on_gpu = min(11, int(remaining_gib / 0.45))
        dmap: dict[str, int | str] = {
            "model.sam_model": 0,
            "model.vision_model": 0,
            "model.projector": 0,
            "model.embed_tokens": 0,
            "model.norm": 0,
            "lm_head": 0,
            "model.layers.0": 0,
        }
        for i in range(1, 12):
            dmap[f"model.layers.{i}"] = 0 if i <= moe_layers_on_gpu else "cpu"
        return dmap

    def build_inputs(self, image_path: str, partial_svg: str = ""):
        """Build token IDs, image mask, and tensor views for 2048x2048 global inference."""
        conversation = [
            {"role": "<|User|>", "content": PROMPT, "images": [image_path]},
            {"role": "<|Assistant|>", "content": partial_svg},
        ]
        prompt = self.format_messages(conversations=conversation, sft_format="plain", system_prompt="")
        images = self.load_pil_images(conversation)
        transform = self.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
        num_queries = math.ceil((INPUT_RESOLUTION // PATCH_SIZE) / DOWNSAMPLE_RATIO)
        text_splits = prompt.split("<image>")

        tokenized_str: list[int] = []
        seq_mask: list[bool] = []
        image_tensors = []
        spatial: list[list[int]] = []
        for text_sep, image in zip(text_splits, images):
            sep_tokens = self.text_encode(self.tokenizer, text_sep, bos=False, eos=False)
            tokenized_str += sep_tokens
            seq_mask += [False] * len(sep_tokens)
            global_view = ImageOps.pad(
                image,
                (INPUT_RESOLUTION, INPUT_RESOLUTION),
                color=tuple(int(x * 255) for x in transform.mean),
            )
            image_tensors.append(transform(global_view).to(self.dtype))
            spatial.append([1, 1])
            image_tokens = ([IMAGE_TOKEN_ID] * num_queries + [IMAGE_TOKEN_ID]) * num_queries
            image_tokens += [IMAGE_TOKEN_ID]
            tokenized_str += image_tokens
            seq_mask += [True] * len(image_tokens)

        sep_tokens = self.text_encode(self.tokenizer, text_splits[-1], bos=False, eos=False)
        while len(sep_tokens) > 1 and sep_tokens[-1] == self.tokenizer.eos_token_id:
            sep_tokens.pop()
        tokenized_str += sep_tokens
        seq_mask += [False] * len(sep_tokens)

        tokenized_str = [0] + tokenized_str
        seq_mask = [False] + seq_mask
        return (
            torch.LongTensor(tokenized_str),
            torch.tensor(seq_mask, dtype=torch.bool),
            torch.stack(image_tensors, dim=0),
            torch.tensor(spatial, dtype=torch.long),
            len(tokenized_str),
        )

    def cancel(self) -> None:
        """Signal any active generation to stop at the next token."""
        self._cancel_event.set()

    def _decode_step_static(
        self,
        tok_id: torch.Tensor,
        pos_idx: torch.Tensor,
        attn_mask: torch.Tensor,
        bucket_len: int,
    ) -> torch.Tensor:
        n_heads = self.config.num_attention_heads
        head_dim = self.config.hidden_size // n_heads
        h = self.model.model.embed_tokens(tok_id)
        cos = self._cos_table[pos_idx].view(1, 1, 1, head_dim)
        sin = self._sin_table[pos_idx].view(1, 1, 1, head_dim)
        for i, layer in enumerate(self.model.model.layers):
            residual = h
            hn = layer.input_layernorm(h)
            q, k, v = F.linear(hn, layer.self_attn.qkv_w).chunk(3, dim=-1)
            q = q.view(1, 1, n_heads, head_dim).transpose(1, 2)
            k = k.view(1, 1, n_heads, head_dim).transpose(1, 2)
            v = v.view(1, 1, n_heads, head_dim).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            self._k_cache[i].index_copy_(2, pos_idx, k)
            self._v_cache[i].index_copy_(2, pos_idx, v)
            attn_out = F.scaled_dot_product_attention(
                q,
                self._k_cache[i, :, :, :bucket_len, :],
                self._v_cache[i, :, :, :bucket_len, :],
                attn_mask=attn_mask,
            )
            h = residual + layer.self_attn.o_proj(attn_out.transpose(1, 2).reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.model.lm_head(self.model.model.norm(h))[:, 0, :]

    def _decode_step_dynamic(
        self,
        tok_id: torch.Tensor,
        pos: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
    ) -> torch.Tensor:
        n_heads = self.config.num_attention_heads
        head_dim = self.config.hidden_size // n_heads
        h = self.model.model.embed_tokens(tok_id)
        cos = self._cos_table[pos].view(1, 1, 1, head_dim)
        sin = self._sin_table[pos].view(1, 1, 1, head_dim)
        for i, layer in enumerate(self.model.model.layers):
            residual = h
            hn = layer.input_layernorm(h)
            q, k, v = F.linear(hn, layer.self_attn.qkv_w).chunk(3, dim=-1)
            q = q.view(1, 1, n_heads, head_dim).transpose(1, 2)
            k = k.view(1, 1, n_heads, head_dim).transpose(1, 2)
            v = v.view(1, 1, n_heads, head_dim).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            k_buf[i, :, :, pos : pos + 1, :] = k
            v_buf[i, :, :, pos : pos + 1, :] = v
            attn_out = F.scaled_dot_product_attention(
                q, k_buf[i, :, :, : pos + 1, :], v_buf[i, :, :, : pos + 1, :]
            )
            h = residual + layer.self_attn.o_proj(attn_out.transpose(1, 2).reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.model.lm_head(self.model.model.norm(h))[:, 0, :]

    def _get_or_capture_graph(self, bucket_len: int):
        if bucket_len in self._graphs:
            return self._graphs[bucket_len]
        g_tok = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        g_pos = torch.zeros((1,), dtype=torch.long, device="cuda")
        g_mask = torch.zeros((1, 1, 1, bucket_len), dtype=torch.bool, device="cuda")
        g_mask[0, 0, 0, 0] = True

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(2):
                g_logits = self._decode_step_static(g_tok, g_pos, g_mask, bucket_len)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            g_logits = self._decode_step_static(g_tok, g_pos, g_mask, bucket_len)
        torch.cuda.synchronize()
        entry = (graph, g_tok, g_pos, g_mask, g_logits)
        self._graphs[bucket_len] = entry
        return entry

    @staticmethod
    def _sample_next_token(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if temperature and temperature > 0.0:
            probs = F.softmax(logits.float() / float(temperature), dim=-1)
            return torch.multinomial(probs, num_samples=1)
        return logits.argmax(dim=-1, keepdim=True)

    def _stream_generate_fast(
        self,
        input_ids: torch.Tensor,
        images_seq_mask: torch.Tensor,
        images_ori: torch.Tensor,
        images_spatial_crop: torch.Tensor,
        temperature: float,
        budget: int,
    ) -> Iterator[dict]:
        """High-throughput prefill + CUDA-graph / dynamic-slice decode across CUDA, MPS, or CPU."""
        dev = torch.device("cuda:0" if self.device == "cuda" else self.device)
        is_cuda = dev.type == "cuda"
        prompt_tokens = input_ids.shape[0]
        input_ids_b = input_ids.unsqueeze(0).to(dev)
        images_ori_b = images_ori.to(dev)
        images_seq_mask_b = images_seq_mask.unsqueeze(0).to(dev)
        images_crop_b = torch.zeros((1, 3, INPUT_RESOLUTION, INPUT_RESOLUTION), dtype=self.dtype, device=dev)

        eos_id = self.tokenizer.eos_token_id
        eos_text = self.tokenizer.decode([eos_id], skip_special_tokens=False)
        n_layers = len(self.model.model.layers)
        n_heads = self.config.num_attention_heads
        head_dim = self.config.hidden_size // n_heads
        max_graph_len = _CUDA_GRAPH_BUCKETS[-1]

        t_prefill0 = time.perf_counter()
        autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if is_cuda else contextlib.nullcontext()
        with torch.inference_mode(), autocast_ctx, _redirect_cuda_to(dev):
            out_prefill = self.model.model(
                input_ids=input_ids_b,
                images=[(images_crop_b, images_ori_b)],
                images_seq_mask=images_seq_mask_b,
                images_spatial_crop=images_spatial_crop,
                use_cache=True,
                return_dict=True,
            )
            past = out_prefill.past_key_values
            first_logits = self.model.lm_head(out_prefill.last_hidden_state[:, -1:, :])[:, 0, :]
            cur_tok = self._sample_next_token(first_logits, temperature)

            dyn_k: torch.Tensor | None = None
            dyn_v: torch.Tensor | None = None
            if self._use_cuda_graphs and prompt_tokens < max_graph_len:
                for i in range(n_layers):
                    self._k_cache[i, :, :, :prompt_tokens, :] = past[i][0]
                    self._v_cache[i, :, :, :prompt_tokens, :] = past[i][1]
            else:
                alloc_len = min(CONTEXT, prompt_tokens + budget + 1)
                dyn_k = torch.empty((n_layers, 1, n_heads, alloc_len, head_dim), dtype=self.dtype, device=dev)
                dyn_v = torch.empty((n_layers, 1, n_heads, alloc_len, head_dim), dtype=self.dtype, device=dev)
                for i in range(n_layers):
                    dyn_k[i, :, :, :prompt_tokens, :] = past[i][0]
                    dyn_v[i, :, :, :prompt_tokens, :] = past[i][1]
            del past, out_prefill
        if is_cuda:
            torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t_prefill0

        t_decode0 = time.perf_counter()
        produced = 0
        pending_ids: list[int] = []
        active_bucket: int | None = None
        graph_entry = None

        def _flush_pending(force: bool = False) -> str | None:
            if not pending_ids:
                return None
            if not force and len(pending_ids) < 4:
                return None
            text = self.tokenizer.decode(pending_ids, skip_special_tokens=False)
            if not force and text.endswith("\ufffd"):
                return None
            pending_ids.clear()
            text = text.replace(eos_text, "")
            return text or None

        try:
            with torch.inference_mode():
                for step in range(budget):
                    tok_int = int(cur_tok.item())
                    if tok_int == eos_id:
                        break
                    produced += 1
                    pending_ids.append(tok_int)
                    chunk = _flush_pending(force=(step == 0))
                    if chunk:
                        yield {"add": chunk, "tokens": produced}

                    if self._cancel_event.is_set() or step + 1 >= budget:
                        break

                    pos = prompt_tokens + step
                    if pos >= CONTEXT:
                        break

                    if self._use_cuda_graphs and dyn_k is None and pos < max_graph_len:
                        target_bucket = next(b for b in _CUDA_GRAPH_BUCKETS if pos < b)
                        if target_bucket != active_bucket:
                            graph_entry = self._get_or_capture_graph(target_bucket)
                            active_bucket = target_bucket
                            _, _, _, g_mask, _ = graph_entry
                            g_mask.zero_()
                            g_mask[0, 0, 0, :pos] = True
                        graph, g_tok, g_pos, g_mask, g_logits = graph_entry
                        g_tok.copy_(cur_tok)
                        g_pos.fill_(pos)
                        g_mask[0, 0, 0, pos] = True
                        graph.replay()
                        cur_tok = self._sample_next_token(g_logits, temperature)
                    else:
                        if dyn_k is None:
                            alloc_len = min(CONTEXT, prompt_tokens + budget + 1)
                            dyn_k = torch.empty((n_layers, 1, n_heads, alloc_len, head_dim), dtype=self.dtype, device=dev)
                            dyn_v = torch.empty((n_layers, 1, n_heads, alloc_len, head_dim), dtype=self.dtype, device=dev)
                            dyn_k[:, :, :, :pos, :] = self._k_cache[:, :, :, :pos, :]
                            dyn_v[:, :, :, :pos, :] = self._v_cache[:, :, :, :pos, :]
                        logits = self._decode_step_dynamic(cur_tok, pos, dyn_k, dyn_v)
                        cur_tok = self._sample_next_token(logits, temperature)

            tail = _flush_pending(force=True)
            if tail:
                yield {"add": tail, "tokens": produced}
        finally:
            del dyn_k, dyn_v
            if is_cuda:
                torch.cuda.empty_cache()
            t_decode = max(time.perf_counter() - t_decode0, 1e-6)
            rate = produced / t_decode
            if produced:
                self._rate_history.append(rate)
            print(
                f"[perf] prompt_tokens={prompt_tokens} prefill={t_prefill:.2f}s "
                f"generated={produced} tokens in {t_decode:.2f}s ({rate:.1f} tok/s)",
                flush=True,
            )

        yield {
            "done": True,
            "tokens": produced,
            "limit": budget,
            "prompt_tokens": prompt_tokens,
            "cancelled": self._cancel_event.is_set(),
        }

    def stream_generate(
        self,
        image_path: str,
        temperature: float = 0.0,
        max_tokens: int = 0,
        partial_svg: str = "",
    ) -> Iterator[dict]:
        """Yield {"add": chunk, "tokens": n} dicts and a final {"done": True, ...} dict."""
        if not self.ready:
            raise RuntimeError(self.load_error or "Model is still loading — please wait a moment.")

        with self._lock:
            self._cancel_event.clear()
            input_ids, images_seq_mask, images_ori, images_spatial_crop, prompt_tokens = self.build_inputs(
                image_path, partial_svg
            )

            requested = max_tokens if max_tokens and max_tokens > 0 else DEFAULT_MAX_NEW_TOKENS
            budget = max(1, min(requested, MAX_NEW_TOKENS, CONTEXT - prompt_tokens))
            print(
                f"[gen] prompt_tokens={prompt_tokens} requested={max_tokens} budget={budget} "
                f"temperature={temperature} mode={self.active_mode}",
                flush=True,
            )

            if self._fast_decode:
                yield from self._stream_generate_fast(
                    input_ids, images_seq_mask, images_ori, images_spatial_crop, temperature, budget
                )
                return

            dev = torch.device("cuda:0" if self.device == "cuda" else self.device)
            input_ids = input_ids.to(dev)
            images_ori = images_ori.to(dev)
            images_seq_mask = images_seq_mask.to(dev)
            images_crop = torch.zeros((1, 3, INPUT_RESOLUTION, INPUT_RESOLUTION), dtype=self.dtype, device=dev)

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=False,
                timeout=600.0,
            )
            gen_kwargs: dict = dict(
                input_ids=input_ids.unsqueeze(0),
                images=[(images_crop, images_ori)],
                images_seq_mask=images_seq_mask.unsqueeze(0),
                images_spatial_crop=images_spatial_crop,
                eos_token_id=self.tokenizer.eos_token_id,
                streamer=streamer,
                max_new_tokens=budget,
                use_cache=True,
                stopping_criteria=StoppingCriteriaList([_CancelCriteria(self._cancel_event)]),
            )
            if temperature and temperature > 0:
                gen_kwargs.update(
                    do_sample=True,
                    temperature=float(temperature),
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=1.0,
                )
            else:
                gen_kwargs.update(do_sample=False, no_repeat_ngram_size=0, repetition_penalty=1.0)

            gen_error: list[BaseException] = []

            def _worker():
                try:
                    autocast_ctx = (
                        torch.autocast("cuda", dtype=torch.bfloat16)
                        if dev.type == "cuda"
                        else contextlib.nullcontext()
                    )
                    with torch.inference_mode(), autocast_ctx, _redirect_cuda_to(dev):
                        self.model.generate(**gen_kwargs)
                except BaseException as exc:
                    traceback.print_exc()
                    gen_error.append(exc)
                finally:
                    streamer.end()

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()

            eos_text = self.tokenizer.decode([self.tokenizer.eos_token_id], skip_special_tokens=False)
            produced = 0
            started = time.perf_counter()
            try:
                for chunk in streamer:
                    chunk = chunk.replace(eos_text, "")
                    if chunk:
                        produced += 1
                        yield {"add": chunk, "tokens": produced}
            finally:
                thread.join(timeout=60.0)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                elapsed = max(time.perf_counter() - started, 1e-6)
                if produced:
                    self._rate_history.append(produced / elapsed)
                print(
                    f"[perf] prompt_tokens={prompt_tokens} generated={produced} tokens "
                    f"in {elapsed:.1f}s ({produced / elapsed:.1f} tok/s)",
                    flush=True,
                )

            if gen_error:
                raise gen_error[0]

            yield {
                "done": True,
                "tokens": produced,
                "limit": budget,
                "prompt_tokens": prompt_tokens,
                "cancelled": self._cancel_event.is_set(),
            }
