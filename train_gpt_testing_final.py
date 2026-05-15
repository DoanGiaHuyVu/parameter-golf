"""
The `train_gpt.py` and `train_gpt_mlx.py` scripts are intended as good launching-off points for new participants, not SOTA configs. We'll accept PRs that tune, improve, or simplify these scripts without significantly increasing complexity, but competitive submissions should stay in the `/records` folder.

Hard stop: To keep readable for newcomers, let's make sure `train_gpt.py` and `train_gpt_mlx.py` never are longer than 1500 lines.
"""

from __future__ import annotations

import copy
import glob
import io
import math
import os
import random
import subprocess
import sys
import time
import uuid
import zlib
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

# ==============================================================================
# COMPUTE DTYPE
# ==============================================================================

COMPUTE_DTYPE = torch.bfloat16

# ==============================================================================
# HYPERPARAMETERS
# ==============================================================================
# Default Simple Baseline run:
# - 11 transformer blocks at width 512
# - 8 attention heads with 4 KV heads (GQA) and 4x MLP expansion
# - vocab size 8192, sequence length 1024, tied embeddings
# - 524,288 train tokens per step for 20,000 iterations with a ~10 minute cap

class Hyperparameters:
    # --- LOCAL TINY MODE (set LOCAL_TINY=1 for quick iteration) ---
    _tiny = bool(int(os.environ.get("LOCAL_TINY", "0")))

    # Data / tokenizer — SP8192 vocab.
    data_path: str = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp8192")
    tokenizer_path: str = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_8192_bpe.model")
    run_id: str = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed: int = int(os.environ.get("SEED", 1337))

    # Training loop.
    iterations: int = int(os.environ.get("ITERATIONS", 20_000))
    val_loss_every: int = int(os.environ.get("VAL_LOSS_EVERY", 0))
    val_batch_size: int = int(os.environ.get("VAL_BATCH_SIZE", 524_288))
    train_log_every: int = int(os.environ.get("TRAIN_LOG_EVERY", 200))
    train_batch_tokens: int = int(os.environ.get("TRAIN_BATCH_TOKENS", 524_288))
    train_seq_len: int = int(os.environ.get("TRAIN_SEQ_LEN", os.environ.get("TRAIN_MAX_SEQ_LEN", 1024)))
    warmup_steps: int = int(os.environ.get("WARMUP_STEPS", 20))
    # warmdown_iters > 0 takes priority; otherwise warmdown_frac * iterations is used.
    warmdown_iters: int = int(os.environ.get("WARMDOWN_ITERS", 0))
    warmdown_frac: float = float(os.environ.get("WARMDOWN_FRAC", 0.72))
    max_wallclock_seconds: float = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))

    # Model — 11L x 512d x 8H/4KV, MLP 4x, SP8192.
    vocab_size: int = int(os.environ.get("VOCAB_SIZE", 8192))
    num_layers:  int   = int(os.environ.get("NUM_LAYERS",  8   if _tiny else 11))
    model_dim:   int   = int(os.environ.get("MODEL_DIM",   256 if _tiny else 512))
    num_heads:   int   = int(os.environ.get("NUM_HEADS",    4   if _tiny else 8))
    num_kv_heads: int  = int(os.environ.get("NUM_KV_HEADS", 2   if _tiny else 4))
    mlp_mult:    int   = int(os.environ.get("MLP_MULT",     2   if _tiny else 4))
    recurrence_frac: float = float(os.environ.get("RECURRENCE_FRAC", 999.0 if bool(int(os.environ.get("LOCAL_TINY","0"))) else 0.35))
    tie_embeddings: bool = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))
    tied_embed_init_std: float = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))
    logit_softcap: float = float(os.environ.get("LOGIT_SOFTCAP", 30.0))
    rope_base: float = float(os.environ.get("ROPE_BASE", 10000.0))
    # QK-Gain 5.25 — learnable per-head query scaling.
    qk_gain_init: float = float(os.environ.get("QK_GAIN_INIT", 5.25))
    # Partial RoPE: apply rotary embeddings to only the first N dimensions of each head.
    rope_partial_dims: int = int(os.environ.get("ROPE_PARTIAL_DIMS", 16))

    # Optimizer — KL-Shampoo + AdamW with tuned hyperparameters.
    beta1: float = float(os.environ.get("BETA1", 0.9))
    beta2: float = float(os.environ.get("BETA2", 0.95))
    adam_eps: float = float(os.environ.get("ADAM_EPS", 1e-8))
    weight_decay: float = float(os.environ.get("WEIGHT_DECAY", 0.04))
    embed_lr: float = float(os.environ.get("EMBED_LR", 0.6))
    head_lr: float = float(os.environ.get("HEAD_LR", 0.008))
    tied_embed_lr: float = float(os.environ.get("TIED_EMBED_LR", 0.05))
    matrix_lr: float = float(os.environ.get("MATRIX_LR", 0.022))
    scalar_lr: float = float(os.environ.get("SCALAR_LR", 0.022))
    muon_momentum: float = float(os.environ.get("MUON_MOMENTUM", 0.95))
    muon_backend_steps: int = int(os.environ.get("MUON_BACKEND_STEPS", 5))
    muon_momentum_warmup_start: float = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.85))
    muon_momentum_warmup_steps: int = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS", 1000))
    grad_clip_norm: float = float(os.environ.get("GRAD_CLIP_NORM", 1.0))
    # EMA decay — applied to all trainable parameters after each optimizer step.
    ema_decay: float = float(os.environ.get("EMA_DECAY", 0.9965))

    # Legal Score-First TTT — SGD(lr=0.005, mom=0.9), 3 epochs per 32K-token chunk.
    ttt_enabled: bool = bool(int(os.environ.get("TTT_ENABLED", "0")))
    ttt_lr: float = float(os.environ.get("TTT_LR", 0.005))
    ttt_momentum: float = float(os.environ.get("TTT_MOMENTUM", 0.9))
    ttt_epochs: int = int(os.environ.get("TTT_EPOCHS", 3))
    ttt_chunk_tokens: int = int(os.environ.get("TTT_CHUNK_TOKENS", 32_768))
    ttt_grad_clip: float = float(os.environ.get("TTT_GRAD_CLIP", 1.0))

    out_dir: str = os.environ.get("OUT_DIR", "logs")

    @property
    def train_files(self) -> str:
        return f"{self.data_path}/fineweb_train_*.bin"

    @property
    def val_files(self) -> str:
        return f"{self.data_path}/fineweb_val_*.bin"

    def _effective_warmdown_iters(self) -> int:
        if self.warmdown_iters > 0:
            return self.warmdown_iters
        if self.warmdown_frac > 0:
            return int(self.warmdown_frac * self.iterations)
        return 0

    def lr_mul(self, step: int, elapsed_ms: float) -> float:
        """Cosine LR decay based on wallclock progress."""
        if self.max_wallclock_seconds <= 0:
            return 1.0
        progress = min(elapsed_ms / (1000.0 * self.max_wallclock_seconds), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))


CONTROL_TENSOR_NAME_PATTERNS = tuple(
    pattern
    for pattern in os.environ.get(
        "CONTROL_TENSOR_NAME_PATTERNS",
        "attn_scale,attn_scales,mlp_scale,mlp_scales,resid_mix,resid_mixes,q_gain,skip_weight,skip_weights",
    ).split(",")
    if pattern
)
INT8_KEEP_FLOAT_FP32_NAME_PATTERNS = tuple(
    pattern
    for pattern in os.environ.get(
        "INT8_KEEP_FLOAT_FP32_NAME_PATTERNS",
        ",".join(CONTROL_TENSOR_NAME_PATTERNS),
    ).split(",")
    if pattern
)


# ==============================================================================
# TOKENIZER-AGNOSTIC EVALUATION SETUP
# ==============================================================================

def build_sentencepiece_luts(
    sp: spm.SentencePieceProcessor, vocab_size: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes_np = np.zeros((table_size,), dtype=np.int16)
    has_leading_space_np = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token_np = np.ones((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_np[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_np[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space_np[token_id] = True
            piece = piece[1:]
        base_bytes_np[token_id] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_bytes_np, dtype=torch.int16, device=device),
        torch.tensor(has_leading_space_np, dtype=torch.bool, device=device),
        torch.tensor(is_boundary_token_np, dtype=torch.bool, device=device),
    )


def load_validation_tokens(pattern: str, seq_len: int) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    tokens = torch.cat([load_data_shard(file) for file in files]).contiguous()
    usable = ((tokens.numel() - 1) // seq_len) * seq_len
    if usable <= 0:
        raise ValueError(f"Validation split is too short for TRAIN_SEQ_LEN={seq_len}")
    return tokens[: usable + 1]


def eval_val(
    args: Hyperparameters,
    model: nn.Module,
    rank: int,
    world_size: int,
    device: torch.device,
    grad_accum_steps: int,
    val_tokens: Tensor,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> tuple[float, float]:
    local_batch_tokens = args.val_batch_size // (world_size * grad_accum_steps)
    if local_batch_tokens < args.train_seq_len:
        raise ValueError(
            "VAL_BATCH_SIZE must provide at least one sequence per rank; "
            f"got VAL_BATCH_SIZE={args.val_batch_size}, WORLD_SIZE={world_size}, "
            f"GRAD_ACCUM_STEPS={grad_accum_steps}, TRAIN_SEQ_LEN={args.train_seq_len}"
        )
    local_batch_seqs = local_batch_tokens // args.train_seq_len
    total_seqs = (val_tokens.numel() - 1) // args.train_seq_len
    seq_start = (total_seqs * rank) // world_size
    seq_end = (total_seqs * (rank + 1)) // world_size
    val_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=device, dtype=torch.float64)

    model.eval()
    with torch.inference_mode():
        for batch_seq_start in range(seq_start, seq_end, local_batch_seqs):
            batch_seq_end = min(batch_seq_start + local_batch_seqs, seq_end)
            raw_start = batch_seq_start * args.train_seq_len
            raw_end = batch_seq_end * args.train_seq_len + 1
            local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64, non_blocking=True)
            x = local[:-1].reshape(-1, args.train_seq_len)
            y = local[1:].reshape(-1, args.train_seq_len)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                batch_loss = model(x, y).detach()
            batch_token_count = float(y.numel())
            val_loss_sum += batch_loss.to(torch.float64) * batch_token_count
            val_token_count += batch_token_count
            prev_ids = x.reshape(-1)
            tgt_ids = y.reshape(-1)
            token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
            token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
            val_byte_count += token_bytes.to(torch.float64).sum()

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_byte_count, op=dist.ReduceOp.SUM)

    val_loss = val_loss_sum / val_token_count
    bits_per_token = val_loss.item() / math.log(2.0)
    tokens_per_byte = val_token_count.item() / val_byte_count.item()
    model.train()
    return float(val_loss.item()), float(bits_per_token * tokens_per_byte)


# ==============================================================================
# POST-TRAINING QUANTIZATION
# ==============================================================================

INT8_KEEP_FLOAT_MAX_NUMEL = 65_536
INT8_KEEP_FLOAT_STORE_DTYPE = torch.float16
INT8_PER_ROW_SCALE_DTYPE = torch.float16
INT8_CLIP_PERCENTILE = 99.99984
INT8_CLIP_Q = INT8_CLIP_PERCENTILE / 100.0

def tensor_nbytes(t: Tensor) -> int:
    return int(t.numel()) * int(t.element_size())

def keep_float_tensor(name: str, t: Tensor, passthrough_orig_dtypes: dict[str, str]) -> Tensor:
    if any(pattern in name for pattern in INT8_KEEP_FLOAT_FP32_NAME_PATTERNS):
        return t.float().contiguous()
    if t.dtype in {torch.float32, torch.bfloat16}:
        passthrough_orig_dtypes[name] = str(t.dtype).removeprefix("torch.")
        return t.to(dtype=INT8_KEEP_FLOAT_STORE_DTYPE).contiguous()
    return t

def quantize_float_tensor(t: Tensor) -> tuple[Tensor, Tensor]:
    t32 = t.float()
    if t32.ndim == 2:
        clip_abs = (
            torch.quantile(t32.abs(), INT8_CLIP_Q, dim=1)
            if t32.numel()
            else torch.empty((t32.shape[0],), dtype=torch.float32)
        )
        clipped = torch.maximum(torch.minimum(t32, clip_abs[:, None]), -clip_abs[:, None])
        scale = (clip_abs / 127.0).clamp_min(1.0 / 127.0)
        q = torch.clamp(torch.round(clipped / scale[:, None]), -127, 127).to(torch.int8).contiguous()
        return q, scale.to(dtype=INT8_PER_ROW_SCALE_DTYPE).contiguous()

    clip_abs = float(torch.quantile(t32.abs().flatten(), INT8_CLIP_Q).item()) if t32.numel() else 0.0
    scale = torch.tensor(clip_abs / 127.0 if clip_abs > 0 else 1.0, dtype=torch.float32)
    q = torch.clamp(torch.round(torch.clamp(t32, -clip_abs, clip_abs) / scale), -127, 127).to(torch.int8).contiguous()
    return q, scale

def quantize_state_dict_int8(state_dict: dict[str, Tensor]):
    quantized: dict[str, Tensor] = {}
    scales: dict[str, Tensor] = {}
    dtypes: dict[str, str] = {}
    passthrough: dict[str, Tensor] = {}
    passthrough_orig_dtypes: dict[str, str] = {}
    qmeta: dict[str, dict[str, object]] = {}
    stats = dict.fromkeys(
        ("param_count", "num_tensors", "num_float_tensors", "num_nonfloat_tensors", "baseline_tensor_bytes", "int8_payload_bytes"),
        0,
    )

    for name, tensor in state_dict.items():
        t = tensor.detach().to("cpu").contiguous()
        stats["param_count"] += int(t.numel())
        stats["num_tensors"] += 1
        stats["baseline_tensor_bytes"] += tensor_nbytes(t)

        if not t.is_floating_point():
            stats["num_nonfloat_tensors"] += 1
            passthrough[name] = t
            stats["int8_payload_bytes"] += tensor_nbytes(t)
            continue

        if t.numel() <= INT8_KEEP_FLOAT_MAX_NUMEL:
            kept = keep_float_tensor(name, t, passthrough_orig_dtypes)
            passthrough[name] = kept
            stats["int8_payload_bytes"] += tensor_nbytes(kept)
            continue

        stats["num_float_tensors"] += 1
        q, s = quantize_float_tensor(t)
        if s.ndim > 0:
            qmeta[name] = {"scheme": "per_row", "axis": 0}
        quantized[name] = q
        scales[name] = s
        dtypes[name] = str(t.dtype).removeprefix("torch.")
        stats["int8_payload_bytes"] += tensor_nbytes(q) + tensor_nbytes(s)

    obj: dict[str, object] = {
        "__quant_format__": "int8_clean_per_row_v1",
        "quantized": quantized,
        "scales": scales,
        "dtypes": dtypes,
        "passthrough": passthrough,
    }
    if qmeta:
        obj["qmeta"] = qmeta
    if passthrough_orig_dtypes:
        obj["passthrough_orig_dtypes"] = passthrough_orig_dtypes
    return obj, stats

def dequantize_state_dict_int8(obj: dict[str, object]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    qmeta = obj.get("qmeta", {})
    passthrough_orig_dtypes = obj.get("passthrough_orig_dtypes", {})
    for name, q in obj["quantized"].items():
        dtype = getattr(torch, obj["dtypes"][name])
        s = obj["scales"][name]
        if qmeta.get(name, {}).get("scheme") == "per_row" or s.ndim > 0:
            s = s.to(dtype=torch.float32)
            out[name] = (q.float() * s.view(q.shape[0], *([1] * (q.ndim - 1)))).to(dtype=dtype).contiguous()
        else:
            scale = float(s.item())
            out[name] = (q.float() * scale).to(dtype=dtype).contiguous()
    for name, t in obj["passthrough"].items():
        out_t = t.detach().to("cpu").contiguous()
        orig_dtype = passthrough_orig_dtypes.get(name)
        if isinstance(orig_dtype, str):
            out_t = out_t.to(dtype=getattr(torch, orig_dtype)).contiguous()
        out[name] = out_t
    return out


# ==============================================================================
# DATA LOADING
# ==============================================================================

def load_data_shard(file: Path) -> Tensor:
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(file, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"Unexpected shard header for {file}")
    num_tokens = int(header[2])
    expected_size = header_bytes + num_tokens * token_bytes
    if file.stat().st_size != expected_size:
        raise ValueError(f"Shard size mismatch for {file}: expected {expected_size} bytes")
    tokens_np = np.fromfile(file, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens_np.size != num_tokens:
        raise ValueError(f"Short read for {file}")
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))


class TokenStream:
    def __init__(self, pattern: str):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.epoch = 1
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def _advance_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        if self.file_idx == 0:
            self.epoch += 1
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> Tensor:
        chunks: list[Tensor] = []
        remaining = n
        while remaining > 0:
            avail = self.tokens.numel() - self.pos
            if avail <= 0:
                self._advance_file()
                continue
            k = min(remaining, avail)
            chunks.append(self.tokens[self.pos : self.pos + k])
            self.pos += k
            remaining -= k
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class DistributedTokenLoader:
    def __init__(self, pattern: str, rank: int, world_size: int, device: torch.device):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.stream = TokenStream(pattern)

    def next_batch(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        local_tokens = global_tokens // (self.world_size * grad_accum_steps)
        per_rank_span = local_tokens + 1
        chunk = self.stream.take(per_rank_span * self.world_size)
        start = self.rank * per_rank_span
        local = chunk[start : start + per_rank_span].to(dtype=torch.int64)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


# ==============================================================================
# TRANSFORMER MODULES
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, eps: float | None = None):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=self.eps)


class CastedLinear(nn.Linear):
    # Keep weights in fp32 for optimizer/state quality, cast at matmul time for bf16 compute.
    def forward(self, x: Tensor) -> Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(x.dtype), bias)


def restore_low_dim_params_to_fp32(module: nn.Module) -> None:
    with torch.no_grad():
        for name, param in module.named_parameters():
            if (param.ndim < 2 or any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)) and param.dtype != torch.float32:
                param.data = param.data.float()


class Rotary(nn.Module):
    """Partial RoPE: only rotates the first `dim` dimensions of each head."""
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or self._seq_len_cached != seq_len
            or self._cos_cached.device != device
        ):
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(device))
            self._cos_cached = freqs.cos()[None, None, :, :]
            self._sin_cached = freqs.sin()[None, None, :, :]
            self._seq_len_cached = seq_len
        return self._cos_cached.to(dtype=dtype), self._sin_cached.to(dtype=dtype)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    # - separate q/k/v projections
    # - RMSNorm on q and k before attention
    # - Partial RoPE: rotary embeddings applied to only the first rope_partial_dims of each head,
    #   leaving the remaining dims position-free (improves long-context extrapolation).
    # - causal masked SDPA
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float,
        qk_gain_init: float,
        rope_partial_dims: int = 16,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if rope_partial_dims > self.head_dim or rope_partial_dims % 2 != 0:
            raise ValueError(f"rope_partial_dims must be even and <= head_dim, got {rope_partial_dims}")
        self.rope_partial_dims = rope_partial_dims
        kv_dim = self.num_kv_heads * self.head_dim
        self.c_q = CastedLinear(dim, dim, bias=False)
        self.c_k = CastedLinear(dim, kv_dim, bias=False)
        self.c_v = CastedLinear(dim, kv_dim, bias=False)
        self.proj = CastedLinear(dim, dim, bias=False)
        self.proj._zero_init = True
        self.q_gain = nn.Parameter(torch.full((num_heads,), qk_gain_init, dtype=torch.float32))
        # RoPE is only instantiated for the rotated portion of the head.
        self.rotary = Rotary(rope_partial_dims, base=rope_base)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seqlen, dim = x.shape
        q = self.c_q(x).reshape(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.c_k(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.c_v(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RMSNorm to full q/k, then split into rotated + pass-through portions.
        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        rd = self.rope_partial_dims
        cos, sin = self.rotary(seqlen, x.device, q.dtype)
        q_rot = apply_rotary_emb(q[..., :rd], cos, sin)
        k_rot = apply_rotary_emb(k[..., :rd], cos, sin)
        q = torch.cat([q_rot, q[..., rd:]], dim=-1)
        k = torch.cat([k_rot, k[..., rd:]], dim=-1)
        q = q * self.q_gain.to(dtype=q.dtype)[None, :, None, None]
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            is_causal=True,
            enable_gqa=(self.num_kv_heads != self.num_heads),
        )
        y = y.transpose(1, 2).contiguous().reshape(bsz, seqlen, dim)
        return self.proj(y)


class MLP(nn.Module):
    # LeakyReLU(0.5)^2 — replaces relu^2, reduces dead-neuron risk with a non-zero
    # negative slope while keeping the squared nonlinearity for sharpness.
    def __init__(self, dim: int, mlp_mult: int):
        super().__init__()
        hidden = mlp_mult * dim
        self.fc = CastedLinear(dim, hidden, bias=False)
        self.proj = CastedLinear(hidden, dim, bias=False)
        self.proj._zero_init = True

    def forward(self, x: Tensor) -> Tensor:
        h = F.leaky_relu(self.fc(x), 0.5)
        return self.proj(h * h)


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_mult: int,
        rope_base: float,
        qk_gain_init: float,
        rope_partial_dims: int = 16,
        parallel: bool = False,
    ):
        super().__init__()
        # parallel=True → GPT-J style: attention and MLP both read from the same
        # pre-residual input and their outputs are summed into one residual add.
        # parallel=False → standard sequential residual.
        self.parallel = parallel
        self.attn_norm = RMSNorm()
        self.mlp_norm = RMSNorm()
        self.attn = CausalSelfAttention(dim, num_heads, num_kv_heads, rope_base, qk_gain_init, rope_partial_dims)
        self.mlp = MLP(dim, mlp_mult)
        self.attn_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.mlp_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.resid_mix = nn.Parameter(torch.stack((torch.ones(dim), torch.zeros(dim))).float())

    def forward(self, x: Tensor, x0: Tensor) -> Tensor:
        mix = self.resid_mix.to(dtype=x.dtype)
        x = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
        if self.parallel:
            attn_out = self.attn(self.attn_norm(x))
            mlp_out = self.mlp(self.mlp_norm(x))
            x = (x
                 + self.attn_scale.to(dtype=x.dtype)[None, None, :] * attn_out
                 + self.mlp_scale.to(dtype=x.dtype)[None, None, :] * mlp_out)
        else:
            attn_out = self.attn(self.attn_norm(x))
            x = x + self.attn_scale.to(dtype=x.dtype)[None, None, :] * attn_out
            x = x + self.mlp_scale.to(dtype=x.dtype)[None, None, :] * self.mlp(self.mlp_norm(x))
        return x


class GPT(nn.Module):
    # Architecture summary:
    #   11 physical layers (0-10), 17 virtual forward steps via depth recurrence.
    #   Encoder schedule [0,1,2,3,4,5,3,4] — accumulates 8 skip tensors (U-Net).
    #   Decoder schedule [5,3,4,5,6,7,8,9,10] — consumes skips with learned sigmoid-gated weights.
    #   Layers 7-10 use GPT-J parallel residuals (attn + MLP on same input).
    #   Tied embeddings for the LM head.

    ENCODER_SCHEDULE: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 3, 4)
    DECODER_SCHEDULE: tuple[int, ...] = (5, 3, 4, 5, 6, 7, 8, 9, 10)
    PARALLEL_FROM: int = 7

    @staticmethod
    def safe_schedules(num_layers):
        enc = tuple(min(i, num_layers - 1) for i in GPT.ENCODER_SCHEDULE)
        dec = tuple(min(i, num_layers - 1) for i in GPT.DECODER_SCHEDULE)
        parallel = min(GPT.PARALLEL_FROM, num_layers - 1)
        return enc, dec, parallel

    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_mult: int,
        tie_embeddings: bool,
        tied_embed_init_std: float,
        logit_softcap: float,
        rope_base: float,
        qk_gain_init: float,
        rope_partial_dims: int = 16,
    ):
        super().__init__()
        if logit_softcap <= 0.0:
            raise ValueError(f"logit_softcap must be positive, got {logit_softcap}")
        self.tie_embeddings = tie_embeddings
        self.tied_embed_init_std = tied_embed_init_std
        self.logit_softcap = logit_softcap
        self.tok_emb = nn.Embedding(vocab_size, model_dim)
        # skip_weights: one per encoder step (sigmoid-gated U-Net skip connections).
        num_skips = len(self.ENCODER_SCHEDULE)
        self.skip_weights = nn.Parameter(torch.ones(num_skips, model_dim, dtype=torch.float32))
        self.blocks = nn.ModuleList([
            Block(
                model_dim, num_heads, num_kv_heads, mlp_mult, rope_base, qk_gain_init,
                rope_partial_dims=rope_partial_dims,
                parallel=(i >= self.PARALLEL_FROM),
            )
            for i in range(num_layers)
        ])
        self.final_norm = RMSNorm()
        self.lm_head = None if tie_embeddings else CastedLinear(model_dim, vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head._zero_init = True
        self._init_weights()

    def _init_weights(self) -> None:
        if self.tie_embeddings:
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=self.tied_embed_init_std)
        for module in self.modules():
            if isinstance(module, nn.Linear) and getattr(module, "_zero_init", False):
                nn.init.zeros_(module.weight)

    def softcap(self, logits: Tensor) -> Tensor:
        c = self.logit_softcap
        return c * torch.tanh(logits / c)

    def forward(self, input_ids: Tensor, target_ids: Tensor) -> Tensor:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        skips: list[Tensor] = []

        # Encoder pass — push skip tensors at every step.
        for block_idx in self.ENCODER_SCHEDULE:
            block_idx = min(block_idx, len(self.blocks) - 1)
            x = self.blocks[block_idx](x, x0)
            skips.append(x)

        # Decoder pass — pop skips LIFO with learned sigmoid-gated weights.
        for i, block_idx in enumerate(self.DECODER_SCHEDULE):
            block_idx = min(block_idx, len(self.blocks) - 1)
            if skips:
                sw = torch.sigmoid(self.skip_weights[i]).to(dtype=x.dtype)
                x = x + sw[None, None, :] * skips.pop()
            x = self.blocks[block_idx](x, x0)

        x = self.final_norm(x).reshape(-1, x.size(-1))
        targets = target_ids.reshape(-1)
        if self.tie_embeddings:
            logits_proj = F.linear(x, self.tok_emb.weight)
        else:
            if self.lm_head is None:
                raise RuntimeError("lm_head is required when tie_embeddings=False")
            logits_proj = self.lm_head(x)
        logits = self.softcap(logits_proj)
        return F.cross_entropy(logits.float(), targets, reduction="mean")


# ==============================================================================
# MUON OPTIMIZER (kept for reference / fallback)
# ==============================================================================

def zeropower_via_newtonschulz5(G: Tensor, steps: int = 10, eps: float = 1e-7) -> Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= X.norm() + eps
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float, momentum: float, backend_steps: int, nesterov: bool = True):
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, backend_steps=backend_steps, nesterov=nesterov),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0

        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            lr = group["lr"]
            momentum = group["momentum"]
            backend_steps = group["backend_steps"]
            nesterov = group["nesterov"]

            total_params = sum(int(p.numel()) for p in params)
            updates_flat = torch.zeros(total_params, device=params[0].device, dtype=torch.bfloat16)

            curr = 0
            for i, p in enumerate(params):
                if i % world_size == rank and p.grad is not None:
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    if nesterov:
                        g = g.add(buf, alpha=momentum)
                    g = zeropower_via_newtonschulz5(g, steps=backend_steps)
                    g *= max(1, g.size(0) / g.size(1)) ** 0.5
                    updates_flat[curr : curr + p.numel()] = g.reshape(-1)
                curr += p.numel()

            if distributed:
                dist.all_reduce(updates_flat, op=dist.ReduceOp.SUM)

            curr = 0
            for p in params:
                g = updates_flat[curr : curr + p.numel()].view_as(p).to(dtype=p.dtype)
                p.add_(g, alpha=-lr)
                curr += p.numel()

        return loss


# ==============================================================================
# EMA
# ==============================================================================

class EMA:
    """Exponential Moving Average over all trainable model parameters.

    Shadow weights are stored in float32 regardless of compute dtype so
    precision is not lost during long runs.
    """

    def __init__(self, model: nn.Module, decay: float, device: torch.device):
        self.decay = decay
        self.shadow: dict[str, Tensor] = {}
        self._orig_dtypes: dict[str, torch.dtype] = {}
        for name, p in model.named_parameters():
            self.shadow[name] = p.data.float().clone().to(device)
            self._orig_dtypes[name] = p.dtype

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            self.shadow[name].mul_(d).add_(p.data.float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        """Load EMA weights into the model, restoring original dtypes."""
        for name, p in model.named_parameters():
            p.data.copy_(self.shadow[name].to(dtype=self._orig_dtypes[name]))

    def snapshot(self, model: nn.Module) -> dict[str, Tensor]:
        """Return a snapshot of current model parameters for later restoration."""
        return {name: p.data.clone() for name, p in model.named_parameters()}

    @staticmethod
    def restore(model: nn.Module, snapshot: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.data.copy_(snapshot[name])


# ==============================================================================
# LEGAL SCORE-FIRST TTT
# ==============================================================================

def eval_with_ttt(
    args: Hyperparameters,
    model: nn.Module,
    rank: int,
    world_size: int,
    device: torch.device,
    grad_accum_steps: int,
    val_tokens: Tensor,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
    log_fn=None,
) -> tuple[float, float]:
    """Score-first, chunk-based Test-Time Training evaluation.

    Compliance with Issue #1017 Track B:
      Condition 1 — Causality: sliding-window eval, each position scored from prefix only.
      Condition 2 — Normalized distribution: standard softmax, no logit biasing.
      Condition 3 — Score before update: entire chunk scored under no_grad BEFORE any SGD step.
      Condition 4 — Single pass: each token scored exactly once.
    """
    seq_len = args.train_seq_len
    chunk_tokens = args.ttt_chunk_tokens

    usable = ((val_tokens.numel() - 1) // seq_len) * seq_len
    n_chunks = max(usable // chunk_tokens, 1)

    # SGD momentum buffers
    sgd_buffers: dict[str, Tensor] = {
        name: torch.zeros_like(p, dtype=torch.float32)
        for name, p in model.named_parameters()
    }

    total_loss_sum = 0.0
    total_tokens_count = 0.0
    total_bytes = 0.0

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_tokens
        end = min(start + chunk_tokens, usable)
        chunk = val_tokens[start : end + 1]
        n_seqs = (chunk.numel() - 1) // seq_len
        if n_seqs == 0:
            continue
        x = chunk[: n_seqs * seq_len].reshape(n_seqs, seq_len).to(device=device, dtype=torch.int64)
        y = chunk[1 : n_seqs * seq_len + 1].reshape(n_seqs, seq_len).to(device=device, dtype=torch.int64)

        # ── CONDITION 3: SCORE FIRST (no gradient computation) ──────────────
        model.eval()
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                chunk_loss = model(x, y).detach()
        chunk_token_count = float(y.numel())
        total_loss_sum += float(chunk_loss.item()) * chunk_token_count
        total_tokens_count += chunk_token_count

        prev_ids = x.reshape(-1)
        tgt_ids = y.reshape(-1)
        token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
        token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
        total_bytes += float(token_bytes.to(torch.float64).sum().item())

        # ── SGD UPDATE on already-scored chunk tokens ────────────────────────
        t = chunk_idx / max(n_chunks - 1, 1)
        lr_cos = args.ttt_lr * 0.5 * (1.0 + math.cos(math.pi * t))

        model.train()
        for _ in range(args.ttt_epochs):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                ttt_loss = model(x, y)
            ttt_loss.backward()

            if args.ttt_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.ttt_grad_clip)

            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        g = p.grad.float()
                        buf = args.ttt_momentum * sgd_buffers[name] + g
                        sgd_buffers[name] = buf
                        p.data = (p.data.float() - lr_cos * buf).to(dtype=p.dtype)
                        p.grad = None

        if log_fn is not None and (chunk_idx == 0 or (chunk_idx + 1) % 10 == 0 or chunk_idx + 1 == n_chunks):
            log_fn(f"ttt_progress:{chunk_idx + 1}/{n_chunks}")

    val_loss = total_loss_sum / max(total_tokens_count, 1.0)
    bits_per_token = val_loss / math.log(2.0)
    val_bpb = bits_per_token * (total_tokens_count / max(total_bytes, 1.0))
    return val_loss, val_bpb


# ==============================================================================
# TRAINING
# ==============================================================================

def main() -> None:
    global zeropower_via_newtonschulz5

    code = Path(__file__).read_text(encoding="utf-8")
    args = Hyperparameters()
    zeropower_via_newtonschulz5 = torch.compile(zeropower_via_newtonschulz5)

    # ==============================================================================
    # DISTRIBUTED + CUDA SETUP
    # ==============================================================================

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 0:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}")
    if 8 % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide 8 so grad_accum_steps stays integral")
    grad_accum_steps = 8 // world_size
    grad_scale = 1.0 / grad_accum_steps
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    master_process = rank == 0

    # Fast math knobs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp

    enable_cudnn_sdp(False)
    enable_flash_sdp(True)
    enable_mem_efficient_sdp(False)
    enable_math_sdp(False)

    out_dir = Path(args.out_dir)
    logfile = None
    if master_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        logfile = str(out_dir / f"{args.run_id}.txt")
        print(logfile)

    def log0(msg: str, console: bool = True) -> None:
        if not master_process:
            return
        if console:
            print(msg)
        if logfile is not None:
            with open(logfile, "a", encoding="utf-8") as f:
                print(msg, file=f)

    log0(code, console=False)
    log0("=" * 100, console=False)
    log0(f"Running Python {sys.version}", console=False)
    log0(f"Running PyTorch {torch.__version__}", console=False)
    log0(
        subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False).stdout,
        console=False,
    )
    log0("=" * 100, console=False)

    # ==============================================================================
    # TOKENIZER + VALIDATION METRIC SETUP
    # ==============================================================================

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if not args.tokenizer_path.endswith(".model"):
        raise ValueError(f"Script only setup for SentencePiece .model file: {args.tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    if int(sp.vocab_size()) != args.vocab_size:
        raise ValueError(
            f"VOCAB_SIZE={args.vocab_size} does not match tokenizer vocab_size={int(sp.vocab_size())}"
        )
    dataset_dir = Path(args.data_path).resolve()
    actual_train_files = len(list(dataset_dir.glob("fineweb_train_*.bin")))
    val_tokens = load_validation_tokens(args.val_files, args.train_seq_len)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(
        sp, args.vocab_size, device
    )
    log0(f"val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path={args.tokenizer_path}")
    log0(f"train_loader:dataset:{dataset_dir.name} train_shards:{actual_train_files}")
    log0(f"val_loader:shards pattern={args.val_files} tokens:{val_tokens.numel() - 1}")

    # ==============================================================================
    # MODEL + OPTIMIZER SETUP
    # ==============================================================================

    base_model = GPT(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult,
        tie_embeddings=args.tie_embeddings,
        tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap,
        rope_base=args.rope_base,
        qk_gain_init=args.qk_gain_init,
        rope_partial_dims=args.rope_partial_dims,
    ).to(device).bfloat16()
    for module in base_model.modules():
        if isinstance(module, CastedLinear):
            module.float()
    restore_low_dim_params_to_fp32(base_model)
    compiled_model = torch.compile(base_model, dynamic=False, fullgraph=True)
    model: nn.Module = DDP(compiled_model, device_ids=[local_rank], broadcast_buffers=False) if distributed else compiled_model

    # KL-Shampoo optimizer (replaces Muon + Adam split) using kl_optimizer_final.py
    from kl_optimizer_final import KLOpt

    CONTROL_TENSOR_NAME_PATTERNS_OPT = (
        "attn_scale", "attn_scales", "mlp_scale", "mlp_scales",
        "resid_mix",  "resid_mixes",  "q_gain",
        "skip_weight", "skip_weights",
    )

    # Collect 2D block matrix params for KLOpt (same set Muon handled)
    block_named_params = list(base_model.blocks.named_parameters())
    matrix_params = [
        p for name, p in block_named_params
        if (p.ndim == 2
            and not any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS_OPT))
    ]
    matrix_param_names = [
        f"blocks.{name}" for name, p in block_named_params
        if (p.ndim == 2
            and not any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS_OPT))
    ]

    # 1D scalars + control tensors inside blocks
    scalar_params = [
        p for name, p in block_named_params
        if (p.ndim < 2
            or any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS_OPT))
    ]
    if base_model.skip_weights.numel() > 0:
        scalar_params.append(base_model.skip_weights)

    # KLOpt for 2D matrix params
    kl_optimizer = KLOpt(
        matrix_params,
        lr=args.matrix_lr,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=0.0,  # Muon also has no WD; keep parity
        precondition_frequency=10,
        using_klsoap=False,  # KL-Shampoo mode
        using_clamping=True,
        max_clamp_value=4000,
        cast_dtype=torch.bfloat16,
    )

    # Adam for tied embedding
    token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
    optimizer_tok = torch.optim.Adam(
        [{"params": [base_model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        fused=True,
    )

    # Adam for scalars
    optimizer_scalar = torch.optim.Adam(
        [{"params": scalar_params, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        fused=True,
    )

    # Adam for untied head (if exists)
    optimizer_head = None
    if hasattr(base_model, 'lm_head') and base_model.lm_head is not None:
        optimizer_head = torch.optim.Adam(
            [{"params": [base_model.lm_head.weight], "lr": args.head_lr, "base_lr": args.head_lr}],
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            fused=True,
        )

    _adam_optimizers = [optimizer_tok, optimizer_scalar]
    if optimizer_head is not None:
        _adam_optimizers.append(optimizer_head)

    class _OptWrapper:
        """Wraps KLOpt + Adam optimizers to match the opt.step(step, lr_mul) interface."""
        def __init__(self):
            self.matrix_param_names = matrix_param_names

        def zero_grad(self):
            kl_optimizer.zero_grad(set_to_none=True)
            for adam_opt in _adam_optimizers:
                adam_opt.zero_grad(set_to_none=True)

        def step(self, step: int, lr_mul: float):
            # Scale LR for KLOpt
            for group in kl_optimizer.param_groups:
                group["lr"] = args.matrix_lr * lr_mul

            # Scale LR for Adam optimizers
            for adam_opt in _adam_optimizers:
                for group in adam_opt.param_groups:
                    group["lr"] = group["base_lr"] * lr_mul

            # Step all optimizers
            kl_optimizer.step()
            for adam_opt in _adam_optimizers:
                adam_opt.step()

    opt = _OptWrapper()

    # EMA
    ema = EMA(base_model, args.ema_decay, device) if args.ema_decay > 0.0 else None

    n_params = sum(p.numel() for p in base_model.parameters())
    log0(f"model_params:{n_params}")
    log0(f"world_size:{world_size} grad_accum_steps:{grad_accum_steps}")
    log0("sdp_backends:cudnn=False flash=True mem_efficient=False math=False")
    log0(f"attention_mode:gqa num_heads:{args.num_heads} num_kv_heads:{args.num_kv_heads}")
    token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
    log0(
        f"tie_embeddings:{args.tie_embeddings} embed_lr:{token_lr} "
        f"head_lr:{args.head_lr if base_model.lm_head is not None else 0.0} "
        f"matrix_lr:{args.matrix_lr} scalar_lr:{args.scalar_lr}"
    )
    log0(
        f"train_batch_tokens:{args.train_batch_tokens} train_seq_len:{args.train_seq_len} "
        f"iterations:{args.iterations} warmup_steps:{args.warmup_steps} "
        f"max_wallclock_seconds:{args.max_wallclock_seconds:.3f}"
    )
    log0(
        f"optimizer:kl_shampoo+adamw matrix_params:{len(opt.matrix_param_names)} "
        f"weight_decay:{args.weight_decay} ema_decay:{args.ema_decay} "
        f"grad_clip_norm:{args.grad_clip_norm}"
    )
    log0(
        f"depth_recurrence encoder_schedule:{GPT.ENCODER_SCHEDULE} "
        f"decoder_schedule:{GPT.DECODER_SCHEDULE} "
        f"activate_frac:{args.recurrence_frac} parallel_from_layer:{GPT.PARALLEL_FROM}"
    )
    log0(f"seed:{args.seed}")

    # ==============================================================================
    # DATA LOADER & MODEL WARMUP
    # ==============================================================================

    train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    max_wallclock_ms = 1000.0 * args.max_wallclock_seconds if args.max_wallclock_seconds > 0 else None

    # Warmup primes the compiled forward/backward/optimizer paths, then we restore the
    # initial weights/optimizer state so measured training starts from the true init.
    if args.warmup_steps > 0:
        initial_model_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
        model.train()
        for warmup_step in range(args.warmup_steps):
            opt.zero_grad()
            for micro_step in range(grad_accum_steps):
                if distributed:
                    model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
                x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    warmup_loss = model(x, y)
                (warmup_loss * grad_scale).backward()
            opt.step(step=warmup_step, lr_mul=1.0)
            opt.zero_grad()
            if args.warmup_steps <= 20 or (warmup_step + 1) % 10 == 0 or warmup_step + 1 == args.warmup_steps:
                log0(f"warmup_step:{warmup_step + 1}/{args.warmup_steps}")
        base_model.load_state_dict(initial_model_state, strict=True)
        # Re-create optimizer and EMA with fresh state after restoring initial weights
        # Rebuild KLOpt + Adam wrapper (same setup as above)
        matrix_params_new = [
            p for name, p in base_model.blocks.named_parameters()
            if (p.ndim == 2
                and not any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS_OPT))
        ]
        scalar_params_new = [
            p for name, p in base_model.blocks.named_parameters()
            if (p.ndim < 2
                or any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS_OPT))
        ]
        if base_model.skip_weights.numel() > 0:
            scalar_params_new.append(base_model.skip_weights)

        kl_optimizer = KLOpt(
            matrix_params_new,
            lr=args.matrix_lr,
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            weight_decay=0.0,
            precondition_frequency=10,
            using_klsoap=False,
            using_clamping=True,
            max_clamp_value=4000,
            cast_dtype=torch.bfloat16,
        )
        optimizer_tok = torch.optim.Adam(
            [{"params": [base_model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
            betas=(args.beta1, args.beta2), eps=args.adam_eps, fused=True,
        )
        optimizer_scalar = torch.optim.Adam(
            [{"params": scalar_params_new, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
            betas=(args.beta1, args.beta2), eps=args.adam_eps, fused=True,
        )
        optimizer_head = None
        if hasattr(base_model, 'lm_head') and base_model.lm_head is not None:
            optimizer_head = torch.optim.Adam(
                [{"params": [base_model.lm_head.weight], "lr": args.head_lr, "base_lr": args.head_lr}],
                betas=(args.beta1, args.beta2), eps=args.adam_eps, fused=True,
            )
        _adam_optimizers = [optimizer_tok, optimizer_scalar]
        if optimizer_head is not None:
            _adam_optimizers.append(optimizer_head)
        opt = _OptWrapper()
        if ema is not None:
            ema = EMA(base_model, args.ema_decay, device)
        opt.zero_grad()
        if distributed:
            model.require_backward_grad_sync = True
        train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    # ==============================================================================
    # MAIN TRAINING LOOP
    # ==============================================================================

    training_time_ms = 0.0
    stop_after_step: int | None = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    while True:
        last_step = step == args.iterations or (stop_after_step is not None and step >= stop_after_step)

        should_validate = last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0)
        if should_validate:
            torch.cuda.synchronize()
            training_time_ms += 1000.0 * (time.perf_counter() - t0)
            val_loss, val_bpb = eval_val(
                args,
                model,
                rank,
                world_size,
                device,
                grad_accum_steps,
                val_tokens,
                base_bytes_lut,
                has_leading_space_lut,
                is_boundary_token_lut,
            )
            log0(
                f"step:{step}/{args.iterations} val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
                f"train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms / max(step, 1):.2f}ms"
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()

        if last_step:
            if stop_after_step is not None and step < args.iterations:
                log0(
                    f"stopping_early: wallclock_cap train_time:{training_time_ms:.0f}ms "
                    f"step:{step}/{args.iterations}"
                )
            break

        elapsed_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        scale = args.lr_mul(step, elapsed_ms)
        opt.zero_grad()
        train_loss = torch.zeros((), device=device)
        for micro_step in range(grad_accum_steps):
            if distributed:
                model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                loss = model(x, y)
            train_loss += loss.detach()
            (loss * grad_scale).backward()
        train_loss /= grad_accum_steps

        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip_norm)

        opt.step(step=step, lr_mul=scale)
        opt.zero_grad()

        # EMA update
        if ema is not None:
            ema.update(base_model)

        step += 1
        approx_training_time_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        should_log_train = (
            args.train_log_every > 0
            and (step <= 10 or step % args.train_log_every == 0 or stop_after_step is not None)
        )
        if should_log_train:
            log0(
                f"step:{step}/{args.iterations} train_loss:{train_loss.item():.4f} "
                f"train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms / step:.2f}ms"
            )

            # ── Validation loss at train log intervals ─────────────────────
            torch.cuda.synchronize()
            _diag_t0 = time.perf_counter()
            _val_loss, _val_bpb = eval_val(
                args, model, rank, world_size, device, grad_accum_steps,
                val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
            )
            _diag_ms = 1000.0 * (time.perf_counter() - _diag_t0)
            log0(f"  diag val_loss:{_val_loss:.4f} val_bpb:{_val_bpb:.4f} eval_time:{_diag_ms:.0f}ms")

            # ── Gradient statistics ────────────────────────────────────────
            # (gradients are zeroed after opt.step, so we report post-clip pre-step norms
            #  from the *next* iteration. For now, report param-level change magnitude.)
            _mat_grad_norms = []
            _scalar_grad_norms = []
            for name, p in base_model.named_parameters():
                if p.grad is not None:
                    _gn = p.grad.float().norm().item()
                    if p.ndim == 2 and "blocks." in name:
                        _mat_grad_norms.append(_gn)
                    else:
                        _scalar_grad_norms.append(_gn)

            # If grads are already zeroed, report parameter change norms instead
            if not _mat_grad_norms and not _scalar_grad_norms:
                # Compute L2 norms of parameters grouped by type as a proxy
                _mat_pnorms = []
                _scalar_pnorms = []
                for name, p in base_model.named_parameters():
                    _pn = p.float().norm().item()
                    if p.ndim == 2 and "blocks." in name and not any(
                        pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS_OPT
                    ):
                        _mat_pnorms.append(_pn)
                    else:
                        _scalar_pnorms.append(_pn)
                if _mat_pnorms:
                    log0(
                        f"  diag matrix_param_norm: mean={sum(_mat_pnorms)/len(_mat_pnorms):.4f} "
                        f"min={min(_mat_pnorms):.4f} max={max(_mat_pnorms):.4f} n={len(_mat_pnorms)}"
                    )
                if _scalar_pnorms:
                    log0(
                        f"  diag scalar_param_norm: mean={sum(_scalar_pnorms)/len(_scalar_pnorms):.4f} "
                        f"min={min(_scalar_pnorms):.4f} max={max(_scalar_pnorms):.4f} n={len(_scalar_pnorms)}"
                    )
            else:
                if _mat_grad_norms:
                    log0(
                        f"  diag matrix_grad_norm: mean={sum(_mat_grad_norms)/len(_mat_grad_norms):.6f} "
                        f"min={min(_mat_grad_norms):.6f} max={max(_mat_grad_norms):.6f} n={len(_mat_grad_norms)}"
                    )
                if _scalar_grad_norms:
                    log0(
                        f"  diag scalar_grad_norm: mean={sum(_scalar_grad_norms)/len(_scalar_grad_norms):.6f} "
                        f"min={min(_scalar_grad_norms):.6f} max={max(_scalar_grad_norms):.6f} n={len(_scalar_grad_norms)}"
                    )

            # ── KL-Shampoo covariance / preconditioner statistics ──────────
            _gg_traces = []       # Frobenius norms of GG (Kronecker factor) matrices
            _eigen_conds = []     # condition numbers from eigenvalue estimates
            _eigen_maxs = []
            _eigen_mins = []
            for p in matrix_params:
                if p not in kl_optimizer.state:
                    continue
                _st = kl_optimizer.state[p]
                # GG matrices: Kronecker factors (covariance accumulators)
                if 'GG' in _st:
                    for _gg in _st['GG']:
                        if isinstance(_gg, torch.Tensor) and _gg.numel() > 0:
                            _trace = _gg.float().trace().item()
                            _frob = _gg.float().norm().item()
                            _gg_traces.append((_trace, _frob))
                # Eigenvalue estimates (sqrt_inv stored, so eigenval ~ 1/sqrt_inv^2)
                if 'eigen_sqrt_inv' in _st:
                    for _inv_sq in _st['eigen_sqrt_inv']:
                        if isinstance(_inv_sq, torch.Tensor) and _inv_sq.numel() > 0:
                            _eig = (1.0 / (_inv_sq.float() ** 2)).clamp(max=1e12)
                            _emax = _eig.max().item()
                            _emin = _eig.min().item()
                            _eigen_maxs.append(_emax)
                            _eigen_mins.append(_emin)
                            _cond = _emax / max(_emin, 1e-30)
                            _eigen_conds.append(_cond)

            if _gg_traces:
                _avg_trace = sum(t for t, f in _gg_traces) / len(_gg_traces)
                _avg_frob = sum(f for t, f in _gg_traces) / len(_gg_traces)
                log0(
                    f"  diag GG_covariance: n={len(_gg_traces)} avg_trace={_avg_trace:.4f} "
                    f"avg_frobenius={_avg_frob:.4f}"
                )
            if _eigen_conds:
                _avg_cond = sum(_eigen_conds) / len(_eigen_conds)
                _max_cond = max(_eigen_conds)
                _avg_emax = sum(_eigen_maxs) / len(_eigen_maxs)
                _avg_emin = sum(_eigen_mins) / len(_eigen_mins)
                log0(
                    f"  diag eigenvalues: n={len(_eigen_conds)} avg_cond={_avg_cond:.1f} "
                    f"max_cond={_max_cond:.1f} avg_lambda_max={_avg_emax:.6f} avg_lambda_min={_avg_emin:.6f}"
                )

        reached_cap = max_wallclock_ms is not None and approx_training_time_ms >= max_wallclock_ms
        if distributed and max_wallclock_ms is not None:
            reached_cap_tensor = torch.tensor(int(reached_cap), device=device)
            dist.all_reduce(reached_cap_tensor, op=dist.ReduceOp.MAX)
            reached_cap = bool(reached_cap_tensor.item())
        if stop_after_step is None and reached_cap:
            stop_after_step = step

    log0(
        f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
        f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB"
    )

    # ==============================================================================
    # APPLY EMA FOR SERIALIZATION
    # ==============================================================================
    if ema is not None:
        pre_ema_snapshot = ema.snapshot(base_model)
        ema.apply_to(base_model)
        log0("ema_applied_for_serialization")

    # ==============================================================================
    # SERIALIZATION + ROUNDTRIP VALIDATION
    # ==============================================================================

    if master_process:
        torch.save(base_model.state_dict(), "final_model.pt")
        model_bytes = os.path.getsize("final_model.pt")
        code_bytes = len(code.encode("utf-8"))
        log0(f"Serialized model: {model_bytes} bytes")
        log0(f"Code size: {code_bytes} bytes")
        log0(f"Total submission size: {model_bytes + code_bytes} bytes")

    quant_obj, quant_stats = quantize_state_dict_int8(base_model.state_dict())
    quant_buf = io.BytesIO()
    torch.save(quant_obj, quant_buf)
    quant_raw = quant_buf.getvalue()
    quant_blob = zlib.compress(quant_raw, level=9)
    quant_raw_bytes = len(quant_raw)
    if master_process:
        with open("final_model.int8.ptz", "wb") as f:
            f.write(quant_blob)
        quant_file_bytes = os.path.getsize("final_model.int8.ptz")
        code_bytes = len(code.encode("utf-8"))
        ratio = quant_stats["baseline_tensor_bytes"] / max(quant_stats["int8_payload_bytes"], 1)
        log0(
            f"Serialized model int8+zlib: {quant_file_bytes} bytes "
            f"(payload:{quant_stats['int8_payload_bytes']} raw_torch:{quant_raw_bytes} payload_ratio:{ratio:.2f}x)"
        )
        log0(f"Total submission size int8+zlib: {quant_file_bytes + code_bytes} bytes")

    if distributed:
        dist.barrier()
    with open("final_model.int8.ptz", "rb") as f:
        quant_blob_disk = f.read()
    quant_state = torch.load(io.BytesIO(zlib.decompress(quant_blob_disk)), map_location="cpu")
    base_model.load_state_dict(dequantize_state_dict_int8(quant_state), strict=True)
    torch.cuda.synchronize()
    t_qeval = time.perf_counter()
    q_val_loss, q_val_bpb = eval_val(
        args,
        model,
        rank,
        world_size,
        device,
        grad_accum_steps,
        val_tokens,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )
    torch.cuda.synchronize()
    log0(
        f"final_int8_zlib_roundtrip val_loss:{q_val_loss:.4f} val_bpb:{q_val_bpb:.4f} "
        f"eval_time:{1000.0 * (time.perf_counter() - t_qeval):.0f}ms"
    )
    log0(f"final_int8_zlib_roundtrip_exact val_loss:{q_val_loss:.8f} val_bpb:{q_val_bpb:.8f}")

    # ==============================================================================
    # LEGAL SCORE-FIRST TTT EVAL (enabled with TTT_ENABLED=1)
    # ==============================================================================
    if args.ttt_enabled:
        log0(
            f"ttt_eval:starting chunk_tokens:{args.ttt_chunk_tokens} epochs:{args.ttt_epochs} "
            f"lr:{args.ttt_lr} momentum:{args.ttt_momentum} grad_clip:{args.ttt_grad_clip}"
        )
        ttt_t0 = time.perf_counter()
        ttt_val_loss, ttt_val_bpb = eval_with_ttt(
            args,
            base_model,  # Use base_model directly for TTT (modifies weights in-place)
            rank,
            world_size,
            device,
            grad_accum_steps,
            val_tokens,
            base_bytes_lut,
            has_leading_space_lut,
            is_boundary_token_lut,
            log_fn=log0,
        )
        ttt_eval_ms = 1000.0 * (time.perf_counter() - ttt_t0)
        log0(f"ttt_val_loss:{ttt_val_loss:.4f} ttt_val_bpb:{ttt_val_bpb:.4f} ttt_eval_time:{ttt_eval_ms:.0f}ms")
        log0(f"ttt_val_bpb_exact:{ttt_val_bpb:.8f}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
