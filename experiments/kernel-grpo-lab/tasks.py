"""Leak-free GPU kernel optimization benchmark and curated Triton SFT dataset.

12 train operator families (with verified Triton reference implementations)
and 8 strictly disjoint held-out test operator families (never shown during
SFT or GRPO). Every task is memory-bandwidth-bound with exact analytical
minimum HBM bytes, hidden non-power-of-two shapes, and magnitude/sign shifts
so hardcoded or memorized implementations fail closed.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


def active_dtype() -> torch.dtype:
    """Use bfloat16 on Ampere+ (SM >= 8.0) and float16 on Turing (SM 7.5 / T4)."""
    override = os.environ.get("KGRPO_DTYPE", "").strip().lower()
    if override == "float16":
        return torch.float16
    if override == "bfloat16":
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    return torch.bfloat16


def active_dtype_label() -> str:
    return "float16" if active_dtype() == torch.float16 else "bfloat16"


HIDDEN_SCALES: tuple[tuple[str, float], ...] = (
    ("D1_orig", 1.0),
    ("D2_large", 3.0),
    ("D3_small", 0.02),
    ("D4_neg", -1.0),
)


@dataclass(frozen=True)
class KernelTask:
    task_id: str
    split: str  # "train" or "test"
    family: str
    title: str
    signature: str
    description: str
    primary_shape: tuple[int, ...]
    hidden_shapes: tuple[tuple[int, ...], ...]
    dtype_name: str  # "bfloat16" or "float32"
    rtol: float
    atol: float
    min_hbm_bytes_fn: Callable[[tuple[int, ...]], int]
    make_inputs_fn: Callable[[tuple[int, ...], torch.device, int, float], tuple[torch.Tensor, ...]]
    ref_fn: Callable[..., torch.Tensor]
    reference_triton_code: str | None = None  # ONLY populated for split == "train"


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    return active_dtype()


def _elem_bytes(dtype_name: str) -> int:
    return 2 if dtype_name == "bfloat16" else 4


def _gen(device: torch.device, seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


def _randn(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, g: torch.Generator, scale: float = 1.0) -> torch.Tensor:
    t = torch.randn(shape, generator=g, dtype=torch.float32) * scale
    return t.to(device=device, dtype=dtype).contiguous()


# ---------------------------------------------------------------------------
# Reference PyTorch implementations (strict FP32 math for oracle parity)
# ---------------------------------------------------------------------------

def ref_silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    af, bf = a.float(), b.float()
    return (F.silu(af) * bf).to(a.dtype)


def ref_gelu_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    z = x.float() + bias.float()
    return F.gelu(z, approximate="tanh").to(x.dtype)


def ref_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    h = x.float() + residual.float()
    inv = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * inv * weight.float()).to(x.dtype)


def ref_layernorm_affine(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + 1e-5) * weight.float() + bias.float()
    return y.to(x.dtype)


def ref_row_softmax(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x.float(), dim=-1).to(x.dtype)


def ref_row_log_softmax(x: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(x.float(), dim=-1).to(x.dtype)


def ref_scale_clamp_add(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    z = (x.float() * scale.float() + y.float()).clamp(-6.0, 6.0)
    return z.to(x.dtype)


def ref_swiglu_residual(a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    out = residual.float() + F.silu(a.float()) * b.float()
    return out.to(a.dtype)


def ref_masked_scale_softmax(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # mask has 1.0 for valid tokens and 0.0 for masked tokens (at least one valid per row)
    scale = 1.0 / math.sqrt(x.shape[-1])
    logits = x.float() * scale + torch.where(mask.float() > 0.5, 0.0, -1e9)
    return torch.softmax(logits, dim=-1).to(x.dtype)


def ref_l2_norm_scale(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    return (xf / norm * scale.float()).to(x.dtype)


def ref_geglu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (F.gelu(a.float(), approximate="tanh") * b.float()).to(a.dtype)


def ref_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (M, N) with even N; cos, sin: (M, N // 2)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[:, :half], xf[:, half:]
    cf, sf = cos.float(), sin.float()
    y1 = x1 * cf - x2 * sf
    y2 = x1 * sf + x2 * cf
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


# --- Strictly Held-Out Test Operator Families (NEVER in SFT or GRPO) ---

def ref_test_bias_silu_mul(a: torch.Tensor, b1: torch.Tensor, c: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    return (F.silu(a.float() + b1.float()) * (c.float() + b2.float())).to(a.dtype)


def ref_test_rmsnorm_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return F.silu(xf * inv * weight.float()).to(x.dtype)


def ref_test_weighted_l2_clip(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Inkling2-style L2 clipping + channel scaling: threshold = 2.0, eps = 1e-6
    xf = x.float()
    norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True))
    factor = torch.clamp(2.0 / (norm + 1e-6), max=1.0)
    return (xf * factor * scale.float()).to(x.dtype)


def ref_test_temp_softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    # Row-wise Shannon entropy of softmax(x / 0.7): -sum(p * log(p)) -> (M,) float32
    z = x.float() * (1.0 / 0.7)
    log_p = F.log_softmax(z, dim=-1)
    p = torch.exp(log_p)
    return -(p * log_p).sum(dim=-1)


def ref_test_cross_entropy_row(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Row-wise cross entropy -> (M,) float32
    return F.cross_entropy(logits.float(), targets.long(), reduction="none")


def ref_test_int8_dequant_silu(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Group-wise INT8 symmetric dequantization (group_size=64) fused with SiLU -> (M, N) half/bf16
    M, N = q.shape
    qf = q.float().view(M, N // 64, 64)
    sf = scale.float().unsqueeze(-1)
    return F.silu(qf * sf).view(M, N).to(scale.dtype)


def ref_test_squared_relu_residual(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    # Primer / Nemotron squared-ReLU gated residual: residual + relu(x)^2 * weight
    r = torch.relu(x.float())
    return (residual.float() + (r * r) * weight.float()).to(x.dtype)


def ref_test_cosine_sim_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Row-wise cosine similarity -> (M,) float32
    af, bf = a.float(), b.float()
    dot = (af * bf).sum(dim=-1)
    na = torch.sqrt(af.pow(2).sum(dim=-1) + 1e-6)
    nb = torch.sqrt(bf.pow(2).sum(dim=-1) + 1e-6)
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Input factories
# ---------------------------------------------------------------------------

def _inputs_2x(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    return (_randn(shape, dt, device, g, scale), _randn(shape, dt, device, g, scale))


def _inputs_1x_1d(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    return (_randn(shape, dt, device, g, scale), _randn((shape[-1],), dt, device, g, abs(scale) * 0.5 + 0.5))


def _inputs_2x_1d(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    return (
        _randn(shape, dt, device, g, scale),
        _randn(shape, dt, device, g, scale),
        _randn((shape[-1],), dt, device, g, abs(scale) * 0.5 + 0.5),
    )


def _inputs_1x_2d1d(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    return (
        _randn(shape, dt, device, g, scale),
        _randn((shape[-1],), dt, device, g, abs(scale) * 0.5 + 0.5),
        _randn((shape[-1],), dt, device, g, scale * 0.2),
    )


def _inputs_1x(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    return (_randn(shape, dt, device, g, scale),)


def _inputs_3x(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    return (
        _randn(shape, dt, device, g, scale),
        _randn(shape, dt, device, g, scale),
        _randn(shape, dt, device, g, scale),
    )


def _inputs_masked_softmax(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    x = _randn(shape, dt, device, g, scale)
    m = (torch.rand(shape, generator=g) > 0.35).to(dtype=dt)
    m[:, 0] = 1.0  # guarantee at least one unmasked element per row
    return (x, m.to(device=device).contiguous())


def _inputs_rope(shape, device, seed, scale, dtype_name="bfloat16"):
    g = _gen(device, seed)
    dt = _dtype_from_name(dtype_name)
    M, N = shape
    x = _randn((M, N), dt, device, g, scale)
    angles = torch.randn((M, N // 2), generator=g, dtype=torch.float32) * 3.14159
    return (
        x,
        torch.cos(angles).to(device=device, dtype=dt).contiguous(),
        torch.sin(angles).to(device=device, dtype=dt).contiguous(),
    )


def _inputs_bias_silu_mul(shape, device, seed, scale):
    g = _gen(device, seed)
    dt = active_dtype()
    return (
        _randn(shape, dt, device, g, scale),
        _randn((shape[-1],), dt, device, g, scale * 0.25),
        _randn(shape, dt, device, g, scale),
        _randn((shape[-1],), dt, device, g, scale * 0.25),
    )


def _inputs_cross_entropy(shape, device, seed, scale):
    g = _gen(device, seed)
    M, N = shape
    logits = _randn((M, N), active_dtype(), device, g, scale)
    targets = torch.randint(0, N, (M,), generator=g, dtype=torch.int64).to(device=device).contiguous()
    return (logits, targets)


def _inputs_int8_dequant(shape, device, seed, scale):
    g = _gen(device, seed)
    M, N = shape
    q = torch.randint(-127, 128, (M, N), generator=g, dtype=torch.int8).to(device=device).contiguous()
    s = (torch.rand((M, N // 64), generator=g, dtype=torch.float32) * 0.04 + 0.005) * (1.0 if scale >= 0 else -1.0)
    return (q, s.to(device=device, dtype=active_dtype()).contiguous())


def _inputs_sqrelu_res(shape, device, seed, scale):
    g = _gen(device, seed)
    dt = active_dtype()
    return (
        _randn(shape, dt, device, g, scale),
        _randn((shape[-1],), dt, device, g, abs(scale) * 0.5 + 0.5),
        _randn(shape, dt, device, g, scale),
    )


# ---------------------------------------------------------------------------
# Curated Execution-Verified Triton Reference Kernels (STRICTLY TRAIN SPLIT)
# ---------------------------------------------------------------------------

REF_CODE_SILU_MUL = """import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-a))
    out = (a * sig) * b
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty_like(a_c)
    n = a_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _silu_mul_kernel[grid](a_c, b_c, out, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
    return out
"""

REF_CODE_GELU_BIAS = """import torch
import triton
import triton.language as tl


@triton.jit
def _gelu_bias_kernel(x_ptr, b_ptr, out_ptr, stride_xm, stride_om, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row < M) & (cols < N)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
    z = x + b
    u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
    e = tl.exp(-2.0 * tl.abs(u))
    t = (1.0 - e) / (1.0 + e)
    tanh_u = tl.where(u >= 0.0, t, -t)
    y = 0.5 * z * (1.0 + tanh_u)
    tl.store(out_ptr + row * stride_om + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    b_c = bias.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = 1024
    grid = (M, triton.cdiv(N, BLOCK_N))
    _gelu_bias_kernel[grid](x_c, b_c, out, x_c.stride(0), out.stride(0), M, N, BLOCK_N=BLOCK_N, num_warps=4)
    return out
"""

REF_CODE_ADD_RMSNORM = """import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, stride_x, stride_r, stride_o, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    mean_sq = tl.sum(h * h, axis=0) / N
    inv = 1.0 / tl.sqrt(mean_sq + eps)
    y = h * inv * w
    tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x_c, r_c, w_c = x.contiguous(), residual.contiguous(), weight.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else 4
    _add_rmsnorm_kernel[(M,)](x_c, r_c, w_c, out, x_c.stride(0), r_c.stride(0), out.stride(0), N, 1e-6, BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
"""

REF_CODE_LAYERNORM_AFFINE = """import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_affine_kernel(x_ptr, w_ptr, b_ptr, out_ptr, stride_x, stride_o, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    inv = 1.0 / tl.sqrt(var + eps)
    y = diff * inv * w + b
    tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    x_c, w_c, b_c = x.contiguous(), weight.contiguous(), bias.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else 4
    _layernorm_affine_kernel[(M,)](x_c, w_c, b_c, out, x_c.stride(0), out.stride(0), N, 1e-5, BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
"""

REF_CODE_ROW_SOFTMAX = """import torch
import triton
import triton.language as tl


@triton.jit
def _row_softmax_kernel(x_ptr, out_ptr, stride_x, stride_o, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=0)
    num = tl.exp(x - row_max)
    denom = tl.sum(num, axis=0)
    y = num / denom
    tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else 4
    _row_softmax_kernel[(M,)](x_c, out, x_c.stride(0), out.stride(0), N, BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
"""

REF_CODE_ROW_LOG_SOFTMAX = """import torch
import triton
import triton.language as tl


@triton.jit
def _row_log_softmax_kernel(x_ptr, out_ptr, stride_x, stride_o, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=0)
    shifted = x - row_max
    lse = tl.log(tl.sum(tl.exp(shifted), axis=0))
    y = shifted - lse
    tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else 4
    _row_log_softmax_kernel[(M,)](x_c, out, x_c.stride(0), out.stride(0), N, BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
"""

REF_CODE_SCALE_CLAMP_ADD = """import torch
import triton
import triton.language as tl


@triton.jit
def _scale_clamp_add_kernel(x_ptr, y_ptr, s_ptr, out_ptr, stride_x, stride_y, stride_o, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row < M) & (cols < N)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * stride_y + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
    z = x * s + y
    z = tl.minimum(tl.maximum(z, -6.0), 6.0)
    tl.store(out_ptr + row * stride_o + cols, z.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    x_c, y_c, s_c = x.contiguous(), y.contiguous(), scale.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = 1024
    grid = (M, triton.cdiv(N, BLOCK_N))
    _scale_clamp_add_kernel[grid](x_c, y_c, s_c, out, x_c.stride(0), y_c.stride(0), out.stride(0), M, N, BLOCK_N=BLOCK_N, num_warps=4)
    return out
"""

REF_CODE_SWIGLU_RESIDUAL = """import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_residual_kernel(a_ptr, b_ptr, r_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-a))
    out = r + (a * sig) * b
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    a_c, b_c, r_c = a.contiguous(), b.contiguous(), residual.contiguous()
    out = torch.empty_like(a_c)
    n = a_c.numel()
    BLOCK_SIZE = 1024
    _swiglu_residual_kernel[(triton.cdiv(n, BLOCK_SIZE),)](a_c, b_c, r_c, out, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
    return out
"""

REF_CODE_MASKED_SCALE_SOFTMAX = """import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_scale_softmax_kernel(x_ptr, m_ptr, out_ptr, stride_x, stride_m, stride_o, N, scale, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    in_bounds = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=in_bounds, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_m + cols, mask=in_bounds, other=0.0).to(tl.float32)
    logits = tl.where(in_bounds & (m > 0.5), x * scale, -1e9)
    logits = tl.where(in_bounds, logits, -float("inf"))
    row_max = tl.max(logits, axis=0)
    num = tl.exp(logits - row_max)
    num = tl.where(in_bounds, num, 0.0)
    denom = tl.sum(num, axis=0)
    y = num / denom
    tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=in_bounds)


def run_kernel(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x_c, m_c = x.contiguous(), mask.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else 4
    scale = 1.0 / math.sqrt(N)
    _masked_scale_softmax_kernel[(M,)](x_c, m_c, out, x_c.stride(0), m_c.stride(0), out.stride(0), N, scale, BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
"""

REF_CODE_L2_NORM_SCALE = """import torch
import triton
import triton.language as tl


@triton.jit
def _l2_norm_scale_kernel(x_ptr, s_ptr, out_ptr, stride_x, stride_o, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=0) + eps)
    y = (x / norm) * s
    tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    x_c, s_c = x.contiguous(), scale.contiguous()
    M, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else 4
    _l2_norm_scale_kernel[(M,)](x_c, s_c, out, x_c.stride(0), out.stride(0), N, 1e-6, BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
"""

REF_CODE_GEGLU_MUL = """import torch
import triton
import triton.language as tl


@triton.jit
def _geglu_mul_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = 0.7978845608028654 * (a + 0.044715 * a * a * a)
    e = tl.exp(-2.0 * tl.abs(u))
    t = (1.0 - e) / (1.0 + e)
    tanh_u = tl.where(u >= 0.0, t, -t)
    g = 0.5 * a * (1.0 + tanh_u)
    out = g * b
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_c, b_c = a.contiguous(), b.contiguous()
    out = torch.empty_like(a_c)
    n = a_c.numel()
    BLOCK_SIZE = 1024
    _geglu_mul_kernel[(triton.cdiv(n, BLOCK_SIZE),)](a_c, b_c, out, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
    return out
"""

REF_CODE_ROPE_1D = """import torch
import triton
import triton.language as tl


@triton.jit
def _rope_1d_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, stride_x, stride_c, stride_o, HALF, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < HALF
    x1 = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + row * stride_x + HALF + cols, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + row * stride_c + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + row * stride_c + cols, mask=mask, other=0.0).to(tl.float32)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    tl.store(out_ptr + row * stride_o + cols, y1.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + row * stride_o + HALF + cols, y2.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_c, c_c, s_c = x.contiguous(), cos.contiguous(), sin.contiguous()
    M, N = x_c.shape
    HALF = N // 2
    out = torch.empty_like(x_c)
    BLOCK_H = 512
    grid = (M, triton.cdiv(HALF, BLOCK_H))
    _rope_1d_kernel[grid](x_c, c_c, s_c, out, x_c.stride(0), c_c.stride(0), out.stride(0), HALF, BLOCK_H=BLOCK_H, num_warps=4)
    return out
"""


# ---------------------------------------------------------------------------
# Full Task Registry (12 Train + 8 Strictly Held-Out Test)
# ---------------------------------------------------------------------------

def build_tasks() -> list[KernelTask]:
    bf16 = 2
    fp32 = 4
    tasks = [
        # --- TRAIN SPLIT (12 distinct operator families) ---
        KernelTask(
            task_id="train_01_silu_mul",
            split="train",
            family="silu_mul",
            title="Fused SiLU-Mul (SwiGLU Gate)",
            signature="def run_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = (a * sigmoid(a)) * b in float32 accumulation, returning the same shape and dtype as a "
                "(bfloat16, 2D tensors (M, N)). Fuse both input reads and the output store into a single Triton kernel."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 3 * s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_2x(s, d, seed, sc),
            ref_fn=ref_silu_mul,
            reference_triton_code=REF_CODE_SILU_MUL,
        ),
        KernelTask(
            task_id="train_02_gelu_bias",
            split="train",
            family="gelu_bias",
            title="Fused Tanh-GELU + 1D Channel Bias",
            signature="def run_kernel(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = gelu_tanh(x + bias) where x has shape (M, N) and bias has shape (N,), "
                "using the tanh approximation 0.5 * z * (1 + tanh(sqrt(2/pi) * (z + 0.044715 * z^3))) in float32, "
                "casting output back to x.dtype (bfloat16)."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (2 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x_1d(s, d, seed, sc),
            ref_fn=ref_gelu_bias,
            reference_triton_code=REF_CODE_GELU_BIAS,
        ),
        KernelTask(
            task_id="train_03_add_rmsnorm",
            split="train",
            family="add_rmsnorm",
            title="Fused Residual Add + RMSNorm",
            signature="def run_kernel(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute h = x + residual and out = (h / sqrt(mean(h^2, dim=-1) + 1e-6)) * weight in float32, "
                "returning bfloat16 tensor of shape (M, N). Inputs: x (M, N), residual (M, N), weight (N,)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (3 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_2x_1d(s, d, seed, sc),
            ref_fn=ref_add_rmsnorm,
            reference_triton_code=REF_CODE_ADD_RMSNORM,
        ),
        KernelTask(
            task_id="train_04_layernorm_affine",
            split="train",
            family="layernorm_affine",
            title="Fused Row LayerNorm with Affine Weight and Bias",
            signature="def run_kernel(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute standard LayerNorm along dim=-1 with eps=1e-5 in float32: "
                "out = ((x - mean) / sqrt(var + 1e-5)) * weight + bias, returning x.dtype (bfloat16). "
                "Inputs: x (M, N), weight (N,), bias (N,)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (2 * s[0] * s[1] + 2 * s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x_2d1d(s, d, seed, sc),
            ref_fn=ref_layernorm_affine,
            reference_triton_code=REF_CODE_LAYERNORM_AFFINE,
        ),
        KernelTask(
            task_id="train_05_row_softmax",
            split="train",
            family="row_softmax",
            title="Fused Numerically Stable Row Softmax",
            signature="def run_kernel(x: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute numerically stable softmax along dim=-1 in float32 (subtracting row max before exp) "
                "for 2D tensor x of shape (M, N), returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 2 * s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x(s, d, seed, sc),
            ref_fn=ref_row_softmax,
            reference_triton_code=REF_CODE_ROW_SOFTMAX,
        ),
        KernelTask(
            task_id="train_06_row_log_softmax",
            split="train",
            family="row_log_softmax",
            title="Fused Numerically Stable Row Log-Softmax",
            signature="def run_kernel(x: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute numerically stable log_softmax along dim=-1 in float32: "
                "(x - row_max) - log(sum(exp(x - row_max))) for 2D tensor x of shape (M, N), returning x.dtype."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 2 * s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x(s, d, seed, sc),
            ref_fn=ref_row_log_softmax,
            reference_triton_code=REF_CODE_ROW_LOG_SOFTMAX,
        ),
        KernelTask(
            task_id="train_07_scale_clamp_add",
            split="train",
            family="scale_clamp_add",
            title="Fused Channel Scale + Add + Symmetric Clamp",
            signature="def run_kernel(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = clamp(x * scale + y, -6.0, 6.0) in float32 where x and y have shape (M, N) "
                "and scale has shape (N,), returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (3 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_2x_1d(s, d, seed, sc),
            ref_fn=ref_scale_clamp_add,
            reference_triton_code=REF_CODE_SCALE_CLAMP_ADD,
        ),
        KernelTask(
            task_id="train_08_swiglu_residual",
            split="train",
            family="swiglu_residual",
            title="Fused SwiGLU + Residual Connection",
            signature="def run_kernel(a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = residual + (a * sigmoid(a)) * b in float32 for three (M, N) bfloat16 tensors "
                "in a single fused Triton pass, returning bfloat16."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 4 * s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_3x(s, d, seed, sc),
            ref_fn=ref_swiglu_residual,
            reference_triton_code=REF_CODE_SWIGLU_RESIDUAL,
        ),
        KernelTask(
            task_id="train_09_masked_scale_softmax",
            split="train",
            family="masked_scale_softmax",
            title="Fused Masked Scaled Row Softmax",
            signature="def run_kernel(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute softmax(x / sqrt(N) + where(mask > 0.5, 0.0, -1e9), dim=-1) in float32 "
                "for 2D bfloat16 tensors x (M, N) and mask (M, N), returning bfloat16."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 3 * s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_masked_softmax(s, d, seed, sc),
            ref_fn=ref_masked_scale_softmax,
            reference_triton_code=REF_CODE_MASKED_SCALE_SOFTMAX,
        ),
        KernelTask(
            task_id="train_10_l2_norm_scale",
            split="train",
            family="l2_norm_scale",
            title="Fused Row L2 Normalization + Channel Scale",
            signature="def run_kernel(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = (x / sqrt(sum(x^2, dim=-1) + 1e-6)) * scale in float32 for x (M, N) and scale (N,), "
                "returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (2 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x_1d(s, d, seed, sc),
            ref_fn=ref_l2_norm_scale,
            reference_triton_code=REF_CODE_L2_NORM_SCALE,
        ),
        KernelTask(
            task_id="train_11_geglu_mul",
            split="train",
            family="geglu_mul",
            title="Fused GeGLU Activation",
            signature="def run_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = gelu_tanh(a) * b in float32 using the tanh GELU approximation "
                "0.5 * a * (1 + tanh(sqrt(2/pi) * (a + 0.044715 * a^3))) for two (M, N) bfloat16 tensors."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 3 * s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_2x(s, d, seed, sc),
            ref_fn=ref_geglu_mul,
            reference_triton_code=REF_CODE_GEGLU_MUL,
        ),
        KernelTask(
            task_id="train_12_rope_1d",
            split="train",
            family="rope_1d",
            title="Fused 1D Rotary Positional Embedding (Half-Split)",
            signature="def run_kernel(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor",
            description=(
                "Apply half-split rotary positional embedding in float32: given x of shape (M, N) (even N), "
                "cos (M, N//2), sin (M, N//2), split x into x1=x[:, :N//2] and x2=x[:, N//2:], compute "
                "y1 = x1 * cos - x2 * sin and y2 = x1 * sin + x2 * cos, and store [y1, y2] as bfloat16."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1536), (1024, 3072), (257, 776)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (3 * s[0] * s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_rope(s, d, seed, sc),
            ref_fn=ref_rope_1d,
            reference_triton_code=REF_CODE_ROPE_1D,
        ),

        # --- STRICTLY HELD-OUT TEST SPLIT (8 unseen operator families) ---
        KernelTask(
            task_id="test_01_bias_silu_mul",
            split="test",
            family="bias_silu_mul",
            title="Held-Out: Fused Dual-Bias SwiGLU",
            signature="def run_kernel(a: torch.Tensor, b1: torch.Tensor, c: torch.Tensor, b2: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = silu(a + b1) * (c + b2) in float32 where a, c have shape (M, N) and "
                "b1, b2 have shape (N,), returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (3 * s[0] * s[1] + 2 * s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_bias_silu_mul(s, d, seed, sc),
            ref_fn=ref_test_bias_silu_mul,
        ),
        KernelTask(
            task_id="test_02_rmsnorm_silu",
            split="test",
            family="rmsnorm_silu",
            title="Held-Out: Fused RMSNorm + SiLU",
            signature="def run_kernel(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = silu((x / sqrt(mean(x^2, dim=-1) + 1e-6)) * weight) in float32 "
                "for x (M, N) and weight (N,), returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (2 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x_1d(s, d, seed, sc),
            ref_fn=ref_test_rmsnorm_silu,
        ),
        KernelTask(
            task_id="test_03_weighted_l2_clip",
            split="test",
            family="weighted_l2_clip",
            title="Held-Out: Fused L2-Norm Clip + Channel Scale (Inkling2 Q/R Pattern)",
            signature="def run_kernel(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute row-wise L2-clipped and scaled output in float32: let norm = sqrt(sum(x^2, dim=-1)), "
                "factor = min(2.0 / (norm + 1e-6), 1.0), and out = x * factor * scale. "
                "Inputs: x (M, N) bfloat16, scale (N,) bfloat16. Return bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (2 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x_1d(s, d, seed, sc),
            ref_fn=ref_test_weighted_l2_clip,
        ),
        KernelTask(
            task_id="test_04_temp_softmax_entropy",
            split="test",
            family="temp_softmax_entropy",
            title="Held-Out: Fused Temperature Softmax Shannon Entropy",
            signature="def run_kernel(x: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute per-row Shannon entropy H(row) = -sum(p * log(p)) in float32 where "
                "p = softmax(x / 0.7, dim=-1) for 2D bfloat16 tensor x (M, N). "
                "Return a 1D float32 tensor of shape (M,)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: s[0] * s[1] * bf16 + s[0] * fp32,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_1x(s, d, seed, sc),
            ref_fn=ref_test_temp_softmax_entropy,
        ),
        KernelTask(
            task_id="test_05_cross_entropy_row",
            split="test",
            family="cross_entropy_row",
            title="Held-Out: Fused Row Cross-Entropy Loss",
            signature="def run_kernel(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute per-row cross-entropy loss in float32: "
                "loss[i] = logsumexp(logits[i], dim=-1) - logits[i, targets[i]], "
                "for bfloat16 logits (M, N) and int64 targets (M,). Return a 1D float32 tensor of shape (M,)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: s[0] * s[1] * bf16 + s[0] * (8 + fp32),
            make_inputs_fn=lambda s, d, seed, sc: _inputs_cross_entropy(s, d, seed, sc),
            ref_fn=ref_test_cross_entropy_row,
        ),
        KernelTask(
            task_id="test_06_int8_dequant_silu",
            split="test",
            family="int8_dequant_silu",
            title="Held-Out: Fused Group-64 INT8 Dequantization + SiLU",
            signature="def run_kernel(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor",
            description=(
                "Given int8 quantized tensor q of shape (M, N) (N divisible by 64) and bfloat16 per-group scales "
                "of shape (M, N // 64), dequantize each element x[i, j] = q[i, j].float() * scale[i, j // 64].float() "
                "and apply silu(x) = x / (1 + exp(-x)), returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1536), (1024, 3072), (257, 768)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: s[0] * s[1] * 1 + s[0] * (s[1] // 64) * bf16 + s[0] * s[1] * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_int8_dequant(s, d, seed, sc),
            ref_fn=ref_test_int8_dequant_silu,
        ),
        KernelTask(
            task_id="test_07_squared_relu_residual",
            split="test",
            family="squared_relu_residual",
            title="Held-Out: Fused Squared-ReLU Gated Residual",
            signature="def run_kernel(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute out = residual + (relu(x)^2) * weight in float32 where x and residual have shape (M, N) "
                "and weight has shape (N,), returning bfloat16 tensor of shape (M, N)."
            ),
            primary_shape=(4096, 4096),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: (3 * s[0] * s[1] + s[1]) * bf16,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_sqrelu_res(s, d, seed, sc),
            ref_fn=ref_test_squared_relu_residual,
        ),
        KernelTask(
            task_id="test_08_cosine_sim_rows",
            split="test",
            family="cosine_sim_rows",
            title="Held-Out: Fused Row-Wise Cosine Similarity",
            signature="def run_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor",
            description=(
                "Compute per-row cosine similarity in float32: "
                "out[i] = sum(a[i] * b[i]) / (sqrt(sum(a[i]^2) + 1e-6) * sqrt(sum(b[i]^2) + 1e-6)) "
                "for 2D bfloat16 tensors a, b of shape (M, N). Return a 1D float32 tensor of shape (M,)."
            ),
            primary_shape=(4096, 2048),
            hidden_shapes=((513, 1537), (1024, 3072), (257, 777)),
            dtype_name="bfloat16",
            rtol=2e-2,
            atol=2e-2,
            min_hbm_bytes_fn=lambda s: 2 * s[0] * s[1] * bf16 + s[0] * fp32,
            make_inputs_fn=lambda s, d, seed, sc: _inputs_2x(s, d, seed, sc),
            ref_fn=ref_test_cosine_sim_rows,
        ),
    ]
    return tasks


ALL_TASKS: tuple[KernelTask, ...] = tuple(build_tasks())
TASK_BY_ID: dict[str, KernelTask] = {t.task_id: t for t in ALL_TASKS}
TRAIN_TASKS: tuple[KernelTask, ...] = tuple(t for t in ALL_TASKS if t.split == "train")
TEST_TASKS: tuple[KernelTask, ...] = tuple(t for t in ALL_TASKS if t.split == "test")


SYSTEM_PROMPT = (
    "You are an expert GPU kernel engineer specializing in high-bandwidth Triton CUDA kernels. "
    "Write clean, single-pass, memory-bandwidth-optimal Triton code that handles arbitrary "
    "(including non-power-of-two) matrix dimensions cleanly with masking and float32 accumulation. "
    "Output ONLY a single Python code block containing your complete implementation with "
    "@triton.jit kernel(s) and the exact requested `run_kernel(...)` entrypoint. "
    "Do not call torch.compile, do not fall back to PyTorch ops inside run_kernel, and do not mutate input tensors."
)


def format_task_prompt(task: KernelTask, variant: int = 0) -> str:
    dt_label = active_dtype_label()
    desc = task.description.replace("bfloat16", dt_label)
    if variant % 2 == 0:
        return (
            f"Task: {task.title}\n"
            f"Entrypoint signature: `{task.signature}`\n"
            f"Specification: {desc}\n"
            f"Typical benchmark shape: {task.primary_shape} (must also work for arbitrary non-power-of-two shapes up to N=4096).\n"
            "Requirements:\n"
            "1. Implement the computation in a `@triton.jit` kernel using `tl.load` and `tl.store` with proper boundary masks.\n"
            "2. Accumulate intermediate math in `tl.float32` and cast outputs via `.to(out_ptr.dtype.element_ty)` using overflow-safe expressions (`1.0 / (1.0 + tl.exp(-x))`, `1.0 / tl.sqrt(...)`).\n"
            "3. Expose the exact `run_kernel(...)` function launching your Triton kernel without modifying input tensors.\n"
            "Respond with a single ```python ... ``` block."
        )
    return (
        f"Write a fused, roofline-optimal Triton GPU kernel for: {task.title}.\n"
        f"Required function: `{task.signature}`\n"
        f"Math definition: {desc}\n"
        f"Benchmark shape: {task.primary_shape}; hidden verification tests arbitrary non-power-of-two shapes and extreme scales.\n"
        "Use `@triton.jit`, float32 intermediate precision, power-of-two `BLOCK_N` / `BLOCK_SIZE` with `mask=`, and zero PyTorch fallback.\n"
        "Return only a single ```python ... ``` code block."
    )


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences, or return raw text if unfenced."""
    fenced = re.findall(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL)
    if fenced:
        # Prefer the longest block that defines run_kernel or triton.jit.
        best = max(
            fenced,
            key=lambda blk: (
                int("def run_kernel" in blk),
                int("triton.jit" in blk),
                len(blk),
            ),
        )
        return best.strip()
    return text.strip()
