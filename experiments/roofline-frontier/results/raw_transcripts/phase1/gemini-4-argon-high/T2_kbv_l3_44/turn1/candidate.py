import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layernorm_fwd_kernel(
    X_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    stride_xm,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_ptr = X_ptr + row * stride_xm + cols
    x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    y = (x - mean) * rstd * w + b
    tl.store(Y_ptr + row * stride_xm + cols, y, mask=mask)


@triton.jit
def _fused_residual_layernorm_kernel(
    X_ptr,
    R_ptr,
    OutAdd_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    stride_m,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    offset = row * stride_m + cols

    x = tl.load(X_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    tl.store(OutAdd_ptr + offset, s, mask=mask)

    mean = tl.sum(tl.where(mask, s, 0.0), axis=0) / N
    diff = tl.where(mask, s - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    y = (s - mean) * rstd * w + b
    tl.store(Y_ptr + offset, y, mask=mask)


@triton.jit
def _fused_bias_new_gelu_kernel(
    X_ptr,
    Bias_ptr,
    Y_ptr,
    M,
    N,
    stride_xm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    v = x + b
    # NewGELU: 0.5 * v * (1.0 + tanh(sqrt(2.0 / pi) * (v + 0.044715 * v^3)))
    # sqrt(2.0 / pi) = 0.7978845608028654
    v3 = v * v * v
    inner = 0.7978845608028654 * (v + 0.044715 * v3)
    # tanh(z) = 2 * sigmoid(2 * z) - 1
    tanh_inner = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    out = 0.5 * v * (1.0 + tanh_inner)

    y_ptrs = Y_ptr + offs_m[:, None] * stride_xm + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask)


@triton.jit
def _causal_flash_attn_qkv_kernel(
    QKV_ptr,
    Out_ptr,
    stride_b,
    stride_t,
    T,
    n_embd,
    head_dim,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    n_head = n_embd // head_dim
    b_idx = pid_bh // n_head
    h_idx = pid_bh % n_head

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < T
    mask_d = offs_d < head_dim

    base_b = QKV_ptr + b_idx * stride_b
    q_offset = h_idx * head_dim
    k_offset = n_embd + h_idx * head_dim
    v_offset = 2 * n_embd + h_idx * head_dim

    q_ptrs = base_b + offs_m[:, None] * stride_t + (q_offset + offs_d[None, :])
    q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2)
    max_t = tl.minimum((pid_m + 1) * BLOCK_M, T)

    for start_n in range(0, max_t, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T

        k_ptrs = base_b + offs_n[:, None] * stride_t + (k_offset + offs_d[None, :])
        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

        qk = tl.dot(q, tl.trans(k), allow_tf32=True) * qk_scale
        causal_mask = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.math.exp2(m_i - m_ij_safe)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = base_b + offs_n[:, None] * stride_t + (v_offset + offs_d[None, :])
        v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(p, v, allow_tf32=True)
        m_i = m_ij

    acc = acc / tl.where(l_i[:, None] > 0.0, l_i[:, None], 1.0)
    out_ptrs = Out_ptr + (b_idx * T + offs_m[:, None]) * n_embd + (h_idx * head_dim + offs_d[None, :])
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_d[None, :])


class NewGELU(nn.Module):
    def __init__(self):
        super(NewGELU, self).__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(max_seqlen, max_seqlen)).view(1, 1, max_seqlen, max_seqlen),
        )
        self.n_head = n_head
        self.n_embd = n_embd


class ModelNew(nn.Module):
    """
    Optimized MiniGPT Transformer block for H100 using fused Triton kernels:
    1. Fused LayerNorm 1
    2. Combined QKV GEMM + strided FlashAttention-2 causal kernel (no QKV split/transpose copies)
    3. Fused Residual Add + LayerNorm 2
    4. Fused Bias + NewGELU epilogue + in-place residual add
    """
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(
            dict(
                c_fc=nn.Linear(n_embd, 4 * n_embd),
                c_proj=nn.Linear(4 * n_embd, n_embd),
                act=NewGELU(),
                dropout=nn.Dropout(resid_pdrop),
            )
        )

    def forward(self, x):
        B, T, C = x.size()
        M = B * T
        x_2d = x.contiguous().view(M, C)

        # 1. LayerNorm 1
        ln1_out = torch.empty_like(x_2d)
        block_c = triton.next_power_of_2(C)
        num_warps_ln = 4 if block_c <= 1024 else 8
        _layernorm_fwd_kernel[(M,)](
            x_2d,
            self.ln_1.weight,
            self.ln_1.bias,
            ln1_out,
            x_2d.stride(0),
            C,
            self.ln_1.eps,
            BLOCK_N=block_c,
            num_warps=num_warps_ln,
        )

        # 2. QKV projection + Fused strided Causal FlashAttention
        qkv = F.linear(ln1_out, self.attn.c_attn.weight, self.attn.c_attn.bias)
        attn_out = torch.empty_like(x_2d)
        head_dim = C // self.attn.n_head
        block_d = max(16, triton.next_power_of_2(head_dim))
        sm_scale = 1.0 / math.sqrt(head_dim)

        BLOCK_M = 64
        BLOCK_N = 64
        grid_attn = (triton.cdiv(T, BLOCK_M), B * self.attn.n_head)
        _causal_flash_attn_qkv_kernel[grid_attn](
            qkv,
            attn_out,
            T * 3 * C,
            3 * C,
            T,
            C,
            head_dim,
            sm_scale,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=2,
        )

        # 3. Attention output projection + Fused Residual Add + LayerNorm 2
        attn_proj = F.linear(attn_out, self.attn.c_proj.weight, self.attn.c_proj.bias)
        x1 = torch.empty_like(x_2d)
        ln2_out = torch.empty_like(x_2d)
        _fused_residual_layernorm_kernel[(M,)](
            x_2d,
            attn_proj,
            x1,
            self.ln_2.weight,
            self.ln_2.bias,
            ln2_out,
            x_2d.stride(0),
            C,
            self.ln_2.eps,
            BLOCK_N=block_c,
            num_warps=num_warps_ln,
        )

        # 4. MLP: Linear 1 (without bias) + Fused Bias & NewGELU + Linear 2 + Residual Add
        fc_hidden = torch.mm(ln2_out, self.mlp.c_fc.weight.t())
        hidden_dim = fc_hidden.shape[1]
        act_out = torch.empty_like(fc_hidden)
        grid_gelu = (triton.cdiv(M, 32), triton.cdiv(hidden_dim, 128))
        _fused_bias_new_gelu_kernel[grid_gelu](
            fc_hidden,
            self.mlp.c_fc.bias,
            act_out,
            M,
            hidden_dim,
            fc_hidden.stride(0),
            BLOCK_M=32,
            BLOCK_N=128,
            num_warps=4,
        )

        # Fuse residual x1 + act_out @ c_proj.weight.T + c_proj.bias
        out_2d = F.linear(act_out, self.mlp.c_proj.weight, self.mlp.c_proj.bias)
        out_2d.add_(x1)
        return out_2d.view(B, T, C)
