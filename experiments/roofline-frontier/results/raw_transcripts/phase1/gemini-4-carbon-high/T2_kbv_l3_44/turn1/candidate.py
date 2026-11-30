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
    M,
    C,
    stride_xm,
    stride_ym,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask_m = offs_m < M
    mask_c = offs_c < C

    w = tl.load(W_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)

    x_ptrs = X_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_c[None, :]
    x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_c[None, :], other=0.0).to(tl.float32)

    inv_c = 1.0 / C
    mean = tl.sum(x, axis=1) * inv_c
    diff = tl.where(mask_c[None, :], x - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) * inv_c
    rstd = tl.rsqrt(var + eps)
    y = diff * rstd[:, None] * w[None, :] + b[None, :]

    y_ptrs = Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_c[None, :]
    tl.store(y_ptrs, y, mask=mask_m[:, None] & mask_c[None, :])


@triton.jit
def _fused_bias_ln2_prep_resid_kernel(
    U_ptr,
    AttnBias_ptr,
    LN2W_ptr,
    LN2B_ptr,
    MLPBias_ptr,
    YLN2_ptr,
    M,
    C,
    stride_um,
    stride_ym,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask_m = offs_m < M
    mask_c = offs_c < C

    attn_b = tl.load(AttnBias_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    ln2_w = tl.load(LN2W_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
    ln2_b = tl.load(LN2B_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    mlp_b = tl.load(MLPBias_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)

    u_ptrs = U_ptr + offs_m[:, None].to(tl.int64) * stride_um + offs_c[None, :]
    u = tl.load(u_ptrs, mask=mask_m[:, None] & mask_c[None, :], other=0.0).to(tl.float32)

    x1 = u + attn_b[None, :]

    inv_c = 1.0 / C
    x1_masked = tl.where(mask_c[None, :], x1, 0.0)
    mean = tl.sum(x1_masked, axis=1) * inv_c
    diff = tl.where(mask_c[None, :], x1 - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) * inv_c
    rstd = tl.rsqrt(var + eps)
    y_ln2 = diff * rstd[:, None] * ln2_w[None, :] + ln2_b[None, :]

    resid_pre_mlp = x1 + mlp_b[None, :]
    tl.store(u_ptrs, resid_pre_mlp, mask=mask_m[:, None] & mask_c[None, :])

    y_ptrs = YLN2_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_c[None, :]
    tl.store(y_ptrs, y_ln2, mask=mask_m[:, None] & mask_c[None, :])


@triton.jit
def _causal_flash_attn_qkv_split96_kernel(
    QKV_ptr,
    Out_ptr,
    T,
    C,
    n_head,
    hs,
    stride_qkv_b,
    stride_qkv_t,
    stride_out_b,
    stride_out_t,
    sm_scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    EXACT_D2: tl.constexpr,
):
    num_m_blocks = tl.cdiv(T, BLOCK_M)
    pid_m = (num_m_blocks - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // n_head
    h = pid_bh % n_head

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    mask_m = offs_m < T

    offs_d1 = tl.arange(0, D1)
    offs_d2 = D1 + tl.arange(0, D2)
    mask_d2 = offs_d2 < hs

    head_off = h * hs
    q_base = QKV_ptr + b.to(tl.int64) * stride_qkv_b + head_off
    k_base = q_base + C
    v_base = q_base + 2 * C

    q_lo = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * stride_qkv_t + offs_d1[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    if EXACT_D2:
        q_hi = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
    else:
        q_hi = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
            mask=mask_m[:, None] & mask_d2[None, :],
            other=0.0,
        )

    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_M, D2), dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)

    # Loop 1: strictly lower-triangular full blocks (no causal or T mask needed)
    for start_n in range(0, start_m, BLOCK_N):
        offs_n = start_n + offs_n_base
        k_lo = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d1[None, :])
        if EXACT_D2:
            k_hi = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :])
        else:
            k_hi = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
                mask=mask_d2[None, :],
                other=0.0,
            )

        qk = tl.dot(q_lo, tl.trans(k_lo))
        qk = tl.dot(q_hi, tl.trans(k_hi), qk) * sm_scale_log2

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v_lo = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d1[None, :])
        if EXACT_D2:
            v_hi = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :])
        else:
            v_hi = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
                mask=mask_d2[None, :],
                other=0.0,
            )

        acc_lo = tl.dot(p, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(p, v_hi, acc_hi * alpha[:, None])
        m_i = m_new

    # Loop 2: diagonal / boundary block(s)
    hi = tl.minimum(start_m + BLOCK_M, T)
    for start_n in range(start_m, hi, BLOCK_N):
        offs_n = start_n + offs_n_base
        mask_n = offs_n < T
        k_lo = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d1[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        if EXACT_D2:
            k_hi = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            k_hi = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
                mask=mask_n[:, None] & mask_d2[None, :],
                other=0.0,
            )

        qk = tl.dot(q_lo, tl.trans(k_lo))
        qk = tl.dot(q_hi, tl.trans(k_hi), qk) * sm_scale_log2
        causal_mask = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v_lo = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d1[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        if EXACT_D2:
            v_hi = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            v_hi = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d2[None, :],
                mask=mask_n[:, None] & mask_d2[None, :],
                other=0.0,
            )

        acc_lo = tl.dot(p, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(p, v_hi, acc_hi * alpha[:, None])
        m_i = m_new

    inv_l = 1.0 / l_i
    out_lo = acc_lo * inv_l[:, None]
    out_hi = acc_hi * inv_l[:, None]

    out_base = Out_ptr + b.to(tl.int64) * stride_out_b + head_off
    tl.store(
        out_base + offs_m[:, None].to(tl.int64) * stride_out_t + offs_d1[None, :],
        out_lo,
        mask=mask_m[:, None],
    )
    if EXACT_D2:
        tl.store(
            out_base + offs_m[:, None].to(tl.int64) * stride_out_t + offs_d2[None, :],
            out_hi,
            mask=mask_m[:, None],
        )
    else:
        tl.store(
            out_base + offs_m[:, None].to(tl.int64) * stride_out_t + offs_d2[None, :],
            out_hi,
            mask=mask_m[:, None] & mask_d2[None, :],
        )


@triton.jit
def _causal_flash_attn_qkv_generic_kernel(
    QKV_ptr,
    Out_ptr,
    T,
    C,
    n_head,
    hs,
    stride_qkv_b,
    stride_qkv_t,
    stride_out_b,
    stride_out_t,
    sm_scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    num_m_blocks = tl.cdiv(T, BLOCK_M)
    pid_m = (num_m_blocks - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // n_head
    h = pid_bh % n_head

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < T
    mask_d = offs_d < hs

    head_off = h * hs
    q_base = QKV_ptr + b.to(tl.int64) * stride_qkv_b + head_off
    k_base = q_base + C
    v_base = q_base + 2 * C

    q = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * stride_qkv_t + offs_d[None, :],
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    )

    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    offs_n_base = tl.arange(0, BLOCK_N)

    hi = tl.minimum(start_m + BLOCK_M, T)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + offs_n_base
        mask_n = offs_n < T
        k = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        causal_mask = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * stride_qkv_t + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc = tl.dot(p, v, acc * alpha[:, None])
        m_i = m_new

    out = acc * (1.0 / l_i)[:, None]
    out_base = Out_ptr + b.to(tl.int64) * stride_out_b + head_off
    tl.store(
        out_base + offs_m[:, None].to(tl.int64) * stride_out_t + offs_d[None, :],
        out,
        mask=mask_m[:, None] & mask_d[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    ],
    key=["M_key", "N", "K"],
)
@triton.jit
def _fused_linear_newgelu_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Y_ptr,
    M,
    N,
    K,
    M_key,
    stride_xm,
    stride_wn,
    stride_ym,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_base = X_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    w_base = W_ptr + offs_n[:, None].to(tl.int64) * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        if EVEN_K:
            a = tl.load(x_base + k_offs[None, :], mask=mask_m[:, None], other=0.0)
            b = tl.load(w_base + k_offs[None, :], mask=mask_n[:, None], other=0.0)
        else:
            mask_k = k_offs < K
            a = tl.load(x_base + k_offs[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(w_base + k_offs[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)

    bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    u = acc + bias[None, :]

    # Exact NewGELU: 0.5 * u * (1 + tanh(sqrt(2 / pi) * (u + 0.044715 * u^3)))
    inner = 0.7978845608028654 * (u + 0.044715 * u * u * u)
    abs_in = tl.abs(inner)
    e = tl.exp(-2.0 * abs_in)
    abs_t = (1.0 - e) / (1.0 + e)
    t = tl.where(inner >= 0.0, abs_t, -abs_t)
    out = 0.5 * u * (1.0 + t)

    y_ptrs = Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _newgelu_elemwise_kernel(X_ptr, Y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    u = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (u + 0.044715 * u * u * u)
    abs_in = tl.abs(inner)
    e = tl.exp(-2.0 * abs_in)
    abs_t = (1.0 - e) / (1.0 + e)
    t = tl.where(inner >= 0.0, abs_t, -abs_t)
    out = 0.5 * u * (1.0 + t)
    tl.store(Y_ptr + offs, out, mask=mask)


class _NewGELU(nn.Module):
    def __init__(self):
        super(_NewGELU, self).__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class _CausalSelfAttention(nn.Module):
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
    H100-optimized MiniGPT Transformer Block:
    - Custom Triton LayerNorm + fused Residual/Bias/LayerNorm2/MLP-bias-prep kernel
    - Zero-copy QKV Hopper TF32 Causal FlashAttention with exact 64+32 split for head_dim=96
      and LPT block scheduling
    - Custom Triton Hopper TF32 GEMM with fused NewGELU epilogue + cuBLAS addmm residual fusion
    """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = _CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(
            dict(
                c_fc=nn.Linear(n_embd, 4 * n_embd),
                c_proj=nn.Linear(4 * n_embd, n_embd),
                act=_NewGELU(),
                dropout=nn.Dropout(resid_pdrop),
            )
        )

    def _run_causal_flash_attn(self, qkv: torch.Tensor, B: int, T: int, C: int) -> torch.Tensor:
        n_head = self.attn.n_head
        hs = C // n_head
        attn_out = torch.empty((B * T, C), device=qkv.device, dtype=torch.float32)
        sm_scale_log2 = (1.0 / math.sqrt(hs)) * 1.4426950408889634
        block_m = 64
        block_n = 64
        grid = (triton.cdiv(T, block_m), B * n_head)

        if 64 < hs <= 128 and hs != 128:
            d1 = 64
            rem = hs - 64
            d2 = max(16, triton.next_power_of_2(rem))
            _causal_flash_attn_qkv_split96_kernel[grid](
                qkv,
                attn_out,
                T,
                C,
                n_head,
                hs,
                T * 3 * C,
                3 * C,
                T * C,
                C,
                sm_scale_log2,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                D1=d1,
                D2=d2,
                EXACT_D2=(rem == d2),
                num_warps=4,
                num_stages=2,
            )
        else:
            block_d = max(16, triton.next_power_of_2(hs))
            _causal_flash_attn_qkv_generic_kernel[grid](
                qkv,
                attn_out,
                T,
                C,
                n_head,
                hs,
                T * 3 * C,
                3 * C,
                T * C,
                C,
                sm_scale_log2,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )
        return attn_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        M = B * T
        if M == 0:
            return x.clone()

        use_dropout = self.training and (
            self.attn.attn_dropout.p > 0.0
            or self.attn.resid_dropout.p > 0.0
            or self.mlp["dropout"].p > 0.0
        )

        x_contig = x if x.is_contiguous() else x.contiguous()
        x_2d = x_contig.view(M, C)

        block_c = max(16, triton.next_power_of_2(C))
        ln_block_m = 4 if block_c <= 1024 else 1
        ln_warps = 8 if block_c >= 512 else 4

        with torch.cuda.device(x.device):
            # 1. LayerNorm 1
            x_ln1 = torch.empty((M, C), device=x.device, dtype=torch.float32)
            _layernorm_fwd_kernel[(triton.cdiv(M, ln_block_m),)](
                x_2d,
                self.ln_1.weight,
                self.ln_1.bias,
                x_ln1,
                M,
                C,
                x_2d.stride(0),
                x_ln1.stride(0),
                self.ln_1.eps,
                BLOCK_M=ln_block_m,
                BLOCK_C=block_c,
                num_warps=ln_warps,
            )

            # 2. Fused QKV projection (cuBLASLt with bias epilogue)
            qkv = F.linear(x_ln1, self.attn.c_attn.weight, self.attn.c_attn.bias)

            if not use_dropout and x.dtype == torch.float32:
                # 3. Zero-copy Hopper TF32 Causal FlashAttention -> (M, C)
                attn_out = self._run_causal_flash_attn(qkv, B, T, C)

                # 4. Attention output projection + first residual (x + attn_out @ W_cproj^T)
                u = torch.addmm(x_2d, attn_out, self.attn.c_proj.weight.t())

                # 5. Fused c_proj.bias + LayerNorm2 + pre-add mlp.c_proj.bias onto residual u
                x_ln2 = torch.empty((M, C), device=x.device, dtype=torch.float32)
                _fused_bias_ln2_prep_resid_kernel[(triton.cdiv(M, ln_block_m),)](
                    u,
                    self.attn.c_proj.bias,
                    self.ln_2.weight,
                    self.ln_2.bias,
                    self.mlp["c_proj"].bias,
                    x_ln2,
                    M,
                    C,
                    u.stride(0),
                    x_ln2.stride(0),
                    self.ln_2.eps,
                    BLOCK_M=ln_block_m,
                    BLOCK_C=block_c,
                    num_warps=ln_warps,
                )

                # 6. Fused MLP c_fc + bias + NewGELU
                N_fc = self.mlp["c_fc"].out_features
                w_fc = self.mlp["c_fc"].weight
                w_fc = w_fc if w_fc.is_contiguous() else w_fc.contiguous()
                b_fc = self.mlp["c_fc"].bias.contiguous()
                h = torch.empty((M, N_fc), device=x.device, dtype=torch.float32)

                if M >= 256:
                    m_key = triton.next_power_of_2(min(max(M, 256), 65536))
                    even_k = (C % 64) == 0
                    grid_fc = lambda meta: (
                        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N_fc, meta["BLOCK_N"]),
                    )
                    _fused_linear_newgelu_kernel[grid_fc](
                        x_ln2,
                        w_fc,
                        b_fc,
                        h,
                        M,
                        N_fc,
                        C,
                        m_key,
                        x_ln2.stride(0),
                        w_fc.stride(0),
                        h.stride(0),
                        EVEN_K=even_k,
                    )
                else:
                    fc_raw = F.linear(x_ln2, w_fc, b_fc)
                    n_el = fc_raw.numel()
                    _newgelu_elemwise_kernel[(triton.cdiv(n_el, 1024),)](
                        fc_raw, h, n_el, BLOCK_SIZE=1024, num_warps=4
                    )

                # 7. MLP c_proj + second residual (u already holds x1 + mlp.c_proj.bias)
                out = torch.addmm(u, h, self.mlp["c_proj"].weight.t())
                return out.view(B, T, C)

            # Fallback when training with active dropout > 0
            nh = self.attn.n_head
            hs = C // nh
            q, k, v = qkv.view(B, T, 3 * C).split(C, dim=2)
            k = k.view(B, T, nh, hs).transpose(1, 2)
            q = q.view(B, T, nh, hs).transpose(1, 2)
            v = v.view(B, T, nh, hs).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))
            att = att.masked_fill(self.attn.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn.attn_dropout(att)
            y_attn = (att @ v).transpose(1, 2).contiguous().view(M, C)
            y_attn = self.attn.resid_dropout(F.linear(y_attn, self.attn.c_proj.weight, self.attn.c_proj.bias))
            x1 = x_2d + y_attn

            x_ln2 = torch.empty((M, C), device=x.device, dtype=torch.float32)
            _layernorm_fwd_kernel[(triton.cdiv(M, ln_block_m),)](
                x1,
                self.ln_2.weight,
                self.ln_2.bias,
                x_ln2,
                M,
                C,
                x1.stride(0),
                x_ln2.stride(0),
                self.ln_2.eps,
                BLOCK_M=ln_block_m,
                BLOCK_C=block_c,
                num_warps=ln_warps,
            )
            fc_raw = F.linear(x_ln2, self.mlp["c_fc"].weight, self.mlp["c_fc"].bias)
            h = torch.empty_like(fc_raw)
            n_el = fc_raw.numel()
            _newgelu_elemwise_kernel[(triton.cdiv(n_el, 1024),)](
                fc_raw, h, n_el, BLOCK_SIZE=1024, num_warps=4
            )
            mlp_out = self.mlp["dropout"](F.linear(h, self.mlp["c_proj"].weight, self.mlp["c_proj"].bias))
            return (x1 + mlp_out).view(B, T, C).to(x.dtype)
