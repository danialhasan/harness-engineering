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


@triton.jit
def _layernorm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    C,
    stride_xm,
    stride_ym,
    eps,
    HAS_AFFINE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    x = tl.load(x_ptr + row * stride_xm + offs_c, mask=c_mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    diff = tl.where(c_mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = tl.rsqrt(var + eps)
    y = diff * rstd

    if HAS_AFFINE:
        w = tl.load(w_ptr + offs_c, mask=c_mask, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)
        y = y * w + b

    tl.store(y_ptr + row * stride_ym + offs_c, y, mask=c_mask)


@triton.jit
def _fused_res_add_layernorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    out_res_ptr,
    out_ln_ptr,
    C,
    stride_xm,
    stride_rm,
    stride_orm,
    stride_olm,
    eps,
    HAS_AFFINE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    x = tl.load(x_ptr + row * stride_xm + offs_c, mask=c_mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * stride_rm + offs_c, mask=c_mask, other=0.0).to(tl.float32)
    s = tl.where(c_mask, x + r, 0.0)
    tl.store(out_res_ptr + row * stride_orm + offs_c, s, mask=c_mask)

    mean = tl.sum(s, axis=0) / C
    diff = tl.where(c_mask, s - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = tl.rsqrt(var + eps)
    y = diff * rstd

    if HAS_AFFINE:
        w = tl.load(w_ptr + offs_c, mask=c_mask, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)
        y = y * w + b

    tl.store(out_ln_ptr + row * stride_olm + offs_c, y, mask=c_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    ],
    key=["T"],
)
@triton.jit
def _causal_flash_attn_96_kernel(
    qkv_ptr,
    out_ptr,
    T,
    H,
    C,
    stride_qb,
    stride_qt,
    stride_ob,
    stride_ot,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    num_m = tl.num_programs(0)
    pid_m = num_m - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    m_mask = offs_m < T

    offs_d1 = tl.arange(0, 64)
    offs_d2 = tl.arange(0, 32)

    base_q = b.to(tl.int64) * stride_qb + (h * 96)
    base_k = base_q + C
    base_v = base_q + 2 * C

    q1_ptrs = qkv_ptr + base_q + offs_m[:, None].to(tl.int64) * stride_qt + offs_d1[None, :]
    q2_ptrs = qkv_ptr + base_q + offs_m[:, None].to(tl.int64) * stride_qt + (64 + offs_d2[None, :])
    q1 = tl.load(q1_ptrs, mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q2_ptrs, mask=m_mask[:, None], other=0.0)

    qk_scale = sm_scale * 1.4426950408889634
    q1 = q1 * qk_scale
    q2 = q2 * qk_scale

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    lo_masked = (start_m // BLOCK_N) * BLOCK_N
    hi = tl.minimum(start_m + BLOCK_M, T)

    for start_n in range(0, lo_masked, BLOCK_N):
        offs_n = start_n + offs_n_base
        k1 = tl.load(qkv_ptr + base_k + offs_n[:, None].to(tl.int64) * stride_qt + offs_d1[None, :])
        k2 = tl.load(qkv_ptr + base_k + offs_n[:, None].to(tl.int64) * stride_qt + (64 + offs_d2[None, :]))
        qk = tl.dot(q1, tl.trans(k1))
        qk = tl.dot(q2, tl.trans(k2), qk)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v1 = tl.load(qkv_ptr + base_v + offs_n[:, None].to(tl.int64) * stride_qt + offs_d1[None, :])
        v2 = tl.load(qkv_ptr + base_v + offs_n[:, None].to(tl.int64) * stride_qt + (64 + offs_d2[None, :]))
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc1 = tl.dot(p, v1, acc1)
        acc2 = tl.dot(p, v2, acc2)
        m_i = m_new

    for start_n in range(lo_masked, hi, BLOCK_N):
        offs_n = start_n + offs_n_base
        n_mask = offs_n < T
        k1 = tl.load(
            qkv_ptr + base_k + offs_n[:, None].to(tl.int64) * stride_qt + offs_d1[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        k2 = tl.load(
            qkv_ptr + base_k + offs_n[:, None].to(tl.int64) * stride_qt + (64 + offs_d2[None, :]),
            mask=n_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q1, tl.trans(k1))
        qk = tl.dot(q2, tl.trans(k2), qk)

        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :]
        qk = tl.where(causal_mask, qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v1 = tl.load(
            qkv_ptr + base_v + offs_n[:, None].to(tl.int64) * stride_qt + offs_d1[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v2 = tl.load(
            qkv_ptr + base_v + offs_n[:, None].to(tl.int64) * stride_qt + (64 + offs_d2[None, :]),
            mask=n_mask[:, None],
            other=0.0,
        )
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc1 = tl.dot(p, v1, acc1)
        acc2 = tl.dot(p, v2, acc2)
        m_i = m_new

    inv_l = 1.0 / l_i
    acc1 = acc1 * inv_l[:, None]
    acc2 = acc2 * inv_l[:, None]

    base_o = b.to(tl.int64) * stride_ob + (h * 96)
    o1_ptrs = out_ptr + base_o + offs_m[:, None].to(tl.int64) * stride_ot + offs_d1[None, :]
    o2_ptrs = out_ptr + base_o + offs_m[:, None].to(tl.int64) * stride_ot + (64 + offs_d2[None, :])
    tl.store(o1_ptrs, acc1, mask=m_mask[:, None])
    tl.store(o2_ptrs, acc2, mask=m_mask[:, None])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["T", "HEAD_DIM"],
)
@triton.jit
def _causal_flash_attn_generic_kernel(
    qkv_ptr,
    out_ptr,
    T,
    H,
    C,
    stride_qb,
    stride_qt,
    stride_ob,
    stride_ot,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    num_m = tl.num_programs(0)
    pid_m = num_m - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    m_mask = offs_m < T
    offs_d = tl.arange(0, D_PAD)
    d_mask = offs_d < HEAD_DIM

    base_q = b.to(tl.int64) * stride_qb + (h * HEAD_DIM)
    base_k = base_q + C
    base_v = base_q + 2 * C

    q_ptrs = qkv_ptr + base_q + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
    q = q * (sm_scale * 1.4426950408889634)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D_PAD), dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    lo_masked = (start_m // BLOCK_N) * BLOCK_N
    hi = tl.minimum(start_m + BLOCK_M, T)

    for start_n in range(0, lo_masked, BLOCK_N):
        offs_n = start_n + offs_n_base
        k = tl.load(
            qkv_ptr + base_k + offs_n[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
            mask=d_mask[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            qkv_ptr + base_v + offs_n[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
            mask=d_mask[None, :],
            other=0.0,
        )
        acc = acc * alpha[:, None]
        acc = tl.dot(p, v, acc)
        m_i = m_new

    for start_n in range(lo_masked, hi, BLOCK_N):
        offs_n = start_n + offs_n_base
        n_mask = offs_n < T
        kv_mask = n_mask[:, None] & d_mask[None, :]
        k = tl.load(
            qkv_ptr + base_k + offs_n[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
            mask=kv_mask,
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))
        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :]
        qk = tl.where(causal_mask, qk, float("-inf"))
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            qkv_ptr + base_v + offs_n[:, None].to(tl.int64) * stride_qt + offs_d[None, :],
            mask=kv_mask,
            other=0.0,
        )
        acc = acc * alpha[:, None]
        acc = tl.dot(p, v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    base_o = b.to(tl.int64) * stride_ob + (h * HEAD_DIM)
    o_ptrs = out_ptr + base_o + offs_m[:, None].to(tl.int64) * stride_ot + offs_d[None, :]
    tl.store(o_ptrs, acc, mask=m_mask[:, None] & d_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fused_gemm_bias_newgelu_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    HAS_BIAS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk
    b_ptrs = w_ptr + offs_k[:, None].to(tl.int64) * stride_wk + offs_n[None, :].to(tl.int64) * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc = acc + bias[None, :]

    # Exact identity: 0.5 * x * (1 + tanh(z)) == x * sigmoid(2 * z)
    u = acc * (1.5957691216057308 + 0.07135481627260025 * (acc * acc))
    out = acc * tl.sigmoid(u)

    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(o_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fused_gemm_bias_res_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_rm,
    stride_rn,
    stride_om,
    stride_on,
    HAS_BIAS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk
    b_ptrs = w_ptr + offs_k[:, None].to(tl.int64) * stride_wk + offs_n[None, :].to(tl.int64) * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc = acc + bias[None, :]

    r_ptrs = res_ptr + offs_m[:, None].to(tl.int64) * stride_rm + offs_n[None, :].to(tl.int64) * stride_rn
    res = tl.load(r_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    out = acc + res

    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(o_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


class CausalSelfAttentionNew(nn.Module):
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

    def forward(self, x):
        B, T, C = x.size()
        H = self.n_head
        D = C // H
        use_attn_drop = self.training and self.attn_dropout.p > 0.0

        qkv = F.linear(x, self.c_attn.weight, self.c_attn.bias)

        if x.is_cuda and x.dtype == torch.float32 and not use_attn_drop and D <= 256:
            y = torch.empty((B, T, C), device=x.device, dtype=torch.float32)
            sm_scale = 1.0 / math.sqrt(D)
            if D == 96:
                grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * H)
                _causal_flash_attn_96_kernel[grid](
                    qkv,
                    y,
                    T,
                    H,
                    C,
                    qkv.stride(0),
                    qkv.stride(1),
                    y.stride(0),
                    y.stride(1),
                    sm_scale,
                )
            else:
                d_pad = max(16, triton.next_power_of_2(D))
                grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * H)
                _causal_flash_attn_generic_kernel[grid](
                    qkv,
                    y,
                    T,
                    H,
                    C,
                    qkv.stride(0),
                    qkv.stride(1),
                    y.stride(0),
                    y.stride(1),
                    sm_scale,
                    HEAD_DIM=D,
                    D_PAD=d_pad,
                )
        else:
            q, k, v = qkv.split(self.n_embd, dim=2)
            k = k.view(B, T, H, D).transpose(1, 2)
            q = q.view(B, T, H, D).transpose(1, 2)
            v = v.view(B, T, H, D).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)

        y = F.linear(y, self.c_proj.weight, self.c_proj.bias)
        if self.training and self.resid_dropout.p > 0.0:
            y = self.resid_dropout(y)
        return y


class ModelNew(nn.Module):
    """
    H100-optimized MiniGPTBlock with custom Triton LayerNorm, zero-transpose
    split-96 Causal FlashAttention, fused ResidualAdd+LayerNorm, fused
    GEMM+Bias+NewGELU, and fused GEMM+Bias+ResidualAdd.
    """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttentionNew(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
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
        if x.ndim != 3 or not x.is_cuda or x.dtype != torch.float32:
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlpf(self.ln_2(x))
            return x

        B, T, C = x.shape
        if B == 0 or T == 0:
            return x.clone()

        if not x.is_contiguous():
            x = x.contiguous()
        M = B * T
        x_2d = x.view(M, C)

        # 1. Custom Triton LayerNorm 1
        if C <= 8192:
            x_ln1_2d = torch.empty_like(x_2d)
            block_c = triton.next_power_of_2(C)
            has_ln1_aff = (self.ln_1.weight is not None) and (self.ln_1.bias is not None)
            ln1_w = self.ln_1.weight.contiguous() if has_ln1_aff else x_2d
            ln1_b = self.ln_1.bias.contiguous() if has_ln1_aff else x_2d
            _layernorm_kernel[(M,)](
                x_2d,
                ln1_w,
                ln1_b,
                x_ln1_2d,
                C,
                x_2d.stride(0),
                x_ln1_2d.stride(0),
                self.ln_1.eps,
                HAS_AFFINE=has_ln1_aff,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 512 else 2,
            )
            x_ln1 = x_ln1_2d.view(B, T, C)
        else:
            x_ln1 = self.ln_1(x)

        # 2. Causal Self-Attention (zero-copy QKV + split-96 FlashAttention + c_proj)
        attn_out = self.attn(x_ln1)
        attn_out_2d = attn_out.view(M, C)

        # 3. Fused Residual Add + LayerNorm 2
        if C <= 8192:
            x2_2d = torch.empty_like(x_2d)
            x_ln2_2d = torch.empty_like(x_2d)
            block_c = triton.next_power_of_2(C)
            has_ln2_aff = (self.ln_2.weight is not None) and (self.ln_2.bias is not None)
            ln2_w = self.ln_2.weight.contiguous() if has_ln2_aff else x_2d
            ln2_b = self.ln_2.bias.contiguous() if has_ln2_aff else x_2d
            _fused_res_add_layernorm_kernel[(M,)](
                x_2d,
                attn_out_2d,
                ln2_w,
                ln2_b,
                x2_2d,
                x_ln2_2d,
                C,
                x_2d.stride(0),
                attn_out_2d.stride(0),
                x2_2d.stride(0),
                x_ln2_2d.stride(0),
                self.ln_2.eps,
                HAS_AFFINE=has_ln2_aff,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 512 else 2,
            )
        else:
            x2 = x + attn_out
            x2_2d = x2.view(M, C)
            x_ln2_2d = self.ln_2(x2).view(M, C)

        # 4. Fused MLP c_fc + Bias + NewGELU
        c_fc = self.mlp["c_fc"]
        H_mlp = c_fc.out_features
        h_2d = torch.empty((M, H_mlp), device=x.device, dtype=torch.float32)
        has_fc_bias = c_fc.bias is not None
        fc_bias = c_fc.bias.contiguous() if has_fc_bias else x_ln2_2d
        grid_fc = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(H_mlp, meta["BLOCK_N"]),)
        _fused_gemm_bias_newgelu_kernel[grid_fc](
            x_ln2_2d,
            c_fc.weight,
            fc_bias,
            h_2d,
            M,
            H_mlp,
            C,
            x_ln2_2d.stride(0),
            x_ln2_2d.stride(1),
            c_fc.weight.stride(0),
            c_fc.weight.stride(1),
            h_2d.stride(0),
            h_2d.stride(1),
            HAS_BIAS=has_fc_bias,
            EVEN_K=(C % 64) == 0,
        )

        # 5. Fused MLP c_proj + Bias + Residual Add
        c_proj = self.mlp["c_proj"]
        use_mlp_drop = self.training and self.mlp["dropout"].p > 0.0
        if not use_mlp_drop:
            out_2d = torch.empty((M, C), device=x.device, dtype=torch.float32)
            has_proj_bias = c_proj.bias is not None
            proj_bias = c_proj.bias.contiguous() if has_proj_bias else h_2d
            grid_proj = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(C, meta["BLOCK_N"]),)
            _fused_gemm_bias_res_kernel[grid_proj](
                h_2d,
                c_proj.weight,
                proj_bias,
                x2_2d,
                out_2d,
                M,
                C,
                H_mlp,
                h_2d.stride(0),
                h_2d.stride(1),
                c_proj.weight.stride(0),
                c_proj.weight.stride(1),
                x2_2d.stride(0),
                x2_2d.stride(1),
                out_2d.stride(0),
                out_2d.stride(1),
                HAS_BIAS=has_proj_bias,
                EVEN_K=(H_mlp % 64) == 0,
            )
            return out_2d.view(B, T, C)

        mlp_out = self.mlp["dropout"](F.linear(h_2d, c_proj.weight, c_proj.bias))
        return (x2_2d + mlp_out).view(B, T, C)
