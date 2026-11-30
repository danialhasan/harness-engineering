import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class NewGELU(nn.Module):
    def __init__(self):
        super(NewGELU, self).__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["C"],
)
@triton.jit
def _layernorm_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    stride_xm,
    stride_om,
    C,
    eps,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C

    x = tl.load(x_ptr + row * stride_xm + offs_c, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    normed = diff * rstd

    if HAS_W:
        w = tl.load(w_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        normed = normed * w
    if HAS_B:
        b = tl.load(b_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)
        normed = normed + b

    tl.store(out_ptr + row * stride_om + offs_c, normed, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_stages=3, num_warps=4),
    ],
    key=["C", "H"],
)
@triton.jit
def _flash_attn_causal_96_kernel(
    qkv_ptr,
    out_ptr,
    stride_qb,
    stride_qt,
    stride_ob,
    stride_ot,
    T,
    H: tl.constexpr,
    C: tl.constexpr,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    m_mask = offs_m < T

    d0 = tl.arange(0, 64)
    d1 = 64 + tl.arange(0, 32)

    q_base = qkv_ptr + b.to(tl.int64) * stride_qb + h * 96
    k_base = q_base + C
    v_base = q_base + 2 * C
    o_base = out_ptr + b.to(tl.int64) * stride_ob + h * 96

    q0 = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * stride_qt + d0[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ) * sm_scale
    q1 = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * stride_qt + d1[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ) * sm_scale

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, 32], dtype=tl.float32)

    # Strictly off-diagonal causal blocks: all keys < start_m <= T
    for start_n in range(0, start_m, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k0 = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_qt + d0[None, :])
        k1 = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_qt + d1[None, :])

        qk = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)

        v0 = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_qt + d0[None, :])
        v1 = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_qt + d1[None, :])
        acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
        m_i = m_ij

    # Diagonal blocks requiring causal and boundary masking
    hi = tl.minimum(start_m + BLOCK_M, T)
    for start_n in range(start_m, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < T
        k0 = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * stride_qt + d0[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        k1 = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * stride_qt + d1[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )

        qk = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))
        causal_mask = (offs_m[:, None] >= offs_n[None, :]) & n_mask[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)

        v0 = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * stride_qt + d0[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v1 = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * stride_qt + d1[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
        m_i = m_ij

    inv_l = 1.0 / l_i
    acc0 = acc0 * inv_l[:, None]
    acc1 = acc1 * inv_l[:, None]

    tl.store(
        o_base + offs_m[:, None].to(tl.int64) * stride_ot + d0[None, :],
        acc0,
        mask=m_mask[:, None],
    )
    tl.store(
        o_base + offs_m[:, None].to(tl.int64) * stride_ot + d1[None, :],
        acc1,
        mask=m_mask[:, None],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_stages=2, num_warps=4),
    ],
    key=["HEAD_DIM", "H"],
)
@triton.jit
def _flash_attn_causal_gen_kernel(
    qkv_ptr,
    out_ptr,
    stride_qb,
    stride_qt,
    stride_ob,
    stride_ot,
    T,
    H: tl.constexpr,
    C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_PAD)
    m_mask = offs_m < T
    d_mask = offs_d < HEAD_DIM

    q_base = qkv_ptr + b.to(tl.int64) * stride_qb + h * HEAD_DIM
    k_base = q_base + C
    v_base = q_base + 2 * C
    o_base = out_ptr + b.to(tl.int64) * stride_ob + h * HEAD_DIM

    q = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    ) * sm_scale

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM_PAD], dtype=tl.float32)

    hi = tl.minimum(start_m + BLOCK_M, T)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < T
        k = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))
        causal_mask = (offs_m[:, None] >= offs_n[None, :]) & n_mask[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(p, v, acc * alpha[:, None])
        m_i = m_ij

    acc = acc * (1.0 / l_i[:, None])
    tl.store(
        o_base + offs_m[:, None].to(tl.int64) * stride_ot + offs_d[None, :],
        acc,
        mask=m_mask[:, None] & d_mask[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["N", "K"],
)
@triton.jit
def _fused_linear_newgelu_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_wn,
    stride_wk: tl.constexpr,
    stride_om,
    stride_on: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    w_base = w_ptr + offs_n[None, :].to(tl.int64) * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        a = tl.load(
            x_base + k_offs[None, :].to(tl.int64) * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + k_offs[:, None].to(tl.int64) * stride_wk,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    # NewGELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) == x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 * x^3))
    z = 1.5957691216057308 * (acc + 0.044715 * acc * acc * acc)
    out = tl.where(acc > -20.0, acc * tl.sigmoid(z), 0.0)

    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["N", "K"],
)
@triton.jit
def _fused_linear_residual_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_wn,
    stride_wk: tl.constexpr,
    stride_rm,
    stride_rn: tl.constexpr,
    stride_om,
    stride_on: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    w_base = w_ptr + offs_n[None, :].to(tl.int64) * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        a = tl.load(
            x_base + k_offs[None, :].to(tl.int64) * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + k_offs[:, None].to(tl.int64) * stride_wk,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    res_ptrs = res_ptr + offs_m[:, None].to(tl.int64) * stride_rm + offs_n[None, :].to(tl.int64) * stride_rn
    res = tl.load(res_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    acc = acc + res

    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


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

    def forward(self, x, apply_proj=True):
        B, T, C = x.size()
        if B == 0 or T == 0:
            return torch.empty_like(x)

        if self.training and self.attn_dropout.p > 0.0:
            q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.resid_dropout(self.c_proj(y)) if apply_proj else y

        qkv = F.linear(x.reshape(B * T, C), self.c_attn.weight, self.c_attn.bias).view(B, T, 3 * C)
        y = torch.empty((B, T, C), device=x.device, dtype=torch.float32)
        head_dim = C // self.n_head
        sm_scale = 1.0 / math.sqrt(head_dim)
        grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * self.n_head)

        if head_dim == 96:
            _flash_attn_causal_96_kernel[grid](
                qkv,
                y,
                qkv.stride(0),
                qkv.stride(1),
                y.stride(0),
                y.stride(1),
                T,
                H=self.n_head,
                C=C,
                sm_scale=sm_scale,
            )
        else:
            head_dim_pad = max(16, triton.next_power_of_2(head_dim))
            _flash_attn_causal_gen_kernel[grid](
                qkv,
                y,
                qkv.stride(0),
                qkv.stride(1),
                y.stride(0),
                y.stride(1),
                T,
                H=self.n_head,
                C=C,
                HEAD_DIM=head_dim,
                HEAD_DIM_PAD=head_dim_pad,
                sm_scale=sm_scale,
            )
        if not apply_proj:
            return y
        y_proj = F.linear(y.view(B * T, C), self.c_proj.weight, self.c_proj.bias).view(B, T, C)
        return self.resid_dropout(y_proj)


def _run_layernorm(x_2d, ln_mod):
    M, C = x_2d.shape
    out = torch.empty((M, C), device=x_2d.device, dtype=torch.float32)
    block_c = max(16, triton.next_power_of_2(C))
    has_w = ln_mod.weight is not None
    has_b = ln_mod.bias is not None
    _layernorm_fwd_kernel[(M,)](
        x_2d,
        ln_mod.weight if has_w else x_2d,
        ln_mod.bias if has_b else x_2d,
        out,
        x_2d.stride(0),
        out.stride(0),
        C,
        float(ln_mod.eps),
        HAS_W=has_w,
        HAS_B=has_b,
        BLOCK_C=block_c,
    )
    return out


class ModelNew(nn.Module):
    """
    Optimized MiniGPTBlock with Triton LayerNorm, direct-QKV split-head-dim FlashAttention-2,
    fused Linear + NewGELU, and fused Linear + ResidualAdd kernels.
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
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.float()
        B, T, C = x.shape
        if B == 0 or T == 0:
            return torch.empty_like(x)

        M = B * T
        x_2d = x.reshape(M, C)

        # 1. Pre-attention LayerNorm + Causal FlashAttention
        ln1_out = _run_layernorm(x_2d, self.ln_1).view(B, T, C)

        if self.training and (self.attn.attn_dropout.p > 0.0 or self.attn.resid_dropout.p > 0.0 or self.mlp.dropout.p > 0.0):
            x = x + self.attn(ln1_out, apply_proj=True)
            ln2_out = _run_layernorm(x.reshape(M, C), self.ln_2)
            h_fc = F.linear(ln2_out, self.mlp.c_fc.weight, self.mlp.c_fc.bias)
            h_act = self.mlp.act(h_fc)
            return x + self.mlp.dropout(F.linear(h_act, self.mlp.c_proj.weight, self.mlp.c_proj.bias)).view(B, T, C)

        attn_ctx = self.attn(ln1_out, apply_proj=False).view(M, C)

        # 2. Fused attn.c_proj + ResidualAdd: x_mid = x + attn_ctx @ W_proj^T + b_proj
        x_mid = torch.empty((M, C), device=x.device, dtype=torch.float32)
        w_attn_proj = self.attn.c_proj.weight
        b_attn_proj = self.attn.c_proj.bias
        grid_ap = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(C, meta["BLOCK_N"]),)
        _fused_linear_residual_kernel[grid_ap](
            attn_ctx,
            w_attn_proj,
            b_attn_proj if b_attn_proj is not None else attn_ctx,
            x_2d,
            x_mid,
            M,
            C,
            C,
            attn_ctx.stride(0),
            attn_ctx.stride(1),
            w_attn_proj.stride(0),
            w_attn_proj.stride(1),
            x_2d.stride(0),
            x_2d.stride(1),
            x_mid.stride(0),
            x_mid.stride(1),
            HAS_BIAS=(b_attn_proj is not None),
        )

        # 3. Pre-MLP LayerNorm
        ln2_out = _run_layernorm(x_mid, self.ln_2)

        # 4. Fused mlp.c_fc + NewGELU
        N_mlp = self.mlp.c_fc.out_features
        h_act = torch.empty((M, N_mlp), device=x.device, dtype=torch.float32)
        w_fc = self.mlp.c_fc.weight
        b_fc = self.mlp.c_fc.bias
        grid_fc = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N_mlp, meta["BLOCK_N"]),)
        _fused_linear_newgelu_kernel[grid_fc](
            ln2_out,
            w_fc,
            b_fc if b_fc is not None else ln2_out,
            h_act,
            M,
            N_mlp,
            C,
            ln2_out.stride(0),
            ln2_out.stride(1),
            w_fc.stride(0),
            w_fc.stride(1),
            h_act.stride(0),
            h_act.stride(1),
            HAS_BIAS=(b_fc is not None),
        )

        # 5. Fused mlp.c_proj + ResidualAdd
        x_out = torch.empty((M, C), device=x.device, dtype=torch.float32)
        w_mp = self.mlp.c_proj.weight
        b_mp = self.mlp.c_proj.bias
        grid_mp = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(C, meta["BLOCK_N"]),)
        _fused_linear_residual_kernel[grid_mp](
            h_act,
            w_mp,
            b_mp if b_mp is not None else h_act,
            x_mid,
            x_out,
            M,
            C,
            N_mlp,
            h_act.stride(0),
            h_act.stride(1),
            w_mp.stride(0),
            w_mp.stride(1),
            x_mid.stride(0),
            x_mid.stride(1),
            x_out.stride(0),
            x_out.stride(1),
            HAS_BIAS=(b_mp is not None),
        )

        return x_out.view(B, T, C)
