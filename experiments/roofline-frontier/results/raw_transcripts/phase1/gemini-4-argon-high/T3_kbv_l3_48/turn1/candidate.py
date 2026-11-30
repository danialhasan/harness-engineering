import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mamba2_ssd_fused_kernel(
    X_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    InitStates_ptr,
    Y_ptr,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_ab,
    stride_al,
    stride_ah,
    stride_bb,
    stride_bl,
    stride_bh,
    stride_bn,
    stride_cb,
    stride_cl,
    stride_ch,
    stride_cn,
    stride_ib,
    stride_ih,
    stride_ip,
    stride_in,
    n_chunks,
    block_len,
    d_head,
    d_state,
    HAS_INIT_STATES: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b_idx = tl.program_id(0)
    h_idx = tl.program_id(1)
    pid_p = tl.program_id(2)

    offs_l = tl.arange(0, BLOCK_L)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)

    mask_l = offs_l < block_len
    mask_p = offs_p < d_head
    mask_n = offs_n < d_state

    # Persistent recurrent state h_state of shape (BLOCK_P, BLOCK_N) in registers
    if HAS_INIT_STATES:
        init_ptrs = (
            InitStates_ptr
            + b_idx * stride_ib
            + h_idx * stride_ih
            + offs_p[:, None] * stride_ip
            + offs_n[None, :] * stride_in
        )
        h_state = tl.load(init_ptrs, mask=mask_p[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    else:
        h_state = tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.float32)

    base_x = X_ptr + b_idx * stride_xb + h_idx * stride_xh
    base_y = Y_ptr + b_idx * stride_xb + h_idx * stride_xh
    base_a = A_ptr + b_idx * stride_ab + h_idx * stride_ah
    base_b = B_ptr + b_idx * stride_bb + h_idx * stride_bh
    base_c = C_ptr + b_idx * stride_cb + h_idx * stride_ch

    causal_mask = (offs_l[:, None] >= offs_l[None, :]) & mask_l[:, None] & mask_l[None, :]

    for c in range(0, n_chunks):
        t_offs = c * block_len + offs_l

        # 1. Load A for chunk c and compute inclusive prefix sum
        a = tl.load(base_a + t_offs * stride_al, mask=mask_l, other=0.0).to(tl.float32)
        a_cumsum = tl.cumsum(a, axis=0)
        a_total = tl.sum(a, axis=0)

        # 2. Load B, C, X for chunk c
        b_ptrs = base_b + t_offs[:, None] * stride_bl + offs_n[None, :] * stride_bn
        c_ptrs = base_c + t_offs[:, None] * stride_cl + offs_n[None, :] * stride_cn
        x_ptrs = base_x + t_offs[:, None] * stride_xl + offs_p[None, :] * stride_xp

        B_c = tl.load(b_ptrs, mask=mask_l[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        C_c = tl.load(c_ptrs, mask=mask_l[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        X_c = tl.load(x_ptrs, mask=mask_l[:, None] & mask_p[None, :], other=0.0).to(tl.float32)

        # 3. Off-diagonal state-to-output conversion: Y_off[l, p] = exp(a_cumsum[l]) * sum_n C[l, n] * h_state[p, n]
        state_decay_out = tl.where(mask_l, tl.exp(tl.where(mask_l, a_cumsum, 0.0)), 0.0)
        C_scaled = C_c * state_decay_out[:, None]
        Y_off = tl.dot(C_scaled, tl.trans(h_state), allow_tf32=True)

        # 4. Diagonal intra-chunk output: Y_diag = ((C_c @ B_c^T) * L_mat) @ X_c
        CB = tl.dot(C_c, tl.trans(B_c), allow_tf32=True)
        seg_diff = tl.where(causal_mask, a_cumsum[:, None] - a_cumsum[None, :], -float("inf"))
        L_mat = tl.exp(seg_diff)
        M_mat = CB * L_mat
        Y_diag = tl.dot(M_mat, X_c, allow_tf32=True)

        # 5. Store Y = Y_diag + Y_off
        Y_c = Y_diag + Y_off
        y_ptrs = base_y + t_offs[:, None] * stride_xl + offs_p[None, :] * stride_xp
        tl.store(y_ptrs, Y_c, mask=mask_l[:, None] & mask_p[None, :])

        # 6. Update recurrent state h_state for next chunk
        decay_states = tl.where(mask_l, tl.exp(tl.where(mask_l, a_total - a_cumsum, 0.0)), 0.0)
        B_scaled = B_c * decay_states[:, None]
        chunk_decay = tl.exp(a_total)
        h_state = h_state * chunk_decay + tl.dot(tl.trans(X_c), B_scaled, allow_tf32=True)


class ModelNew(nn.Module):
    """
    Fused Mamba-2 State Space Duality (SSD) kernel for NVIDIA H100.
    Eliminates all intermediate global memory allocations (A_cumsum, L, Y_diag, states,
    decay_chunk, new_states, Y_off) by keeping the chunked scan state (d_head, d_state)
    resident in registers across chunks in a single Triton kernel per (batch, head).
    """
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super(ModelNew, self).__init__()
        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"

        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len

        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))

    def forward(self, X, initial_states=None):
        B_sz, L_sz, H_sz, P_sz = X.shape
        N_sz = self.d_state
        block_len = self.block_len
        n_chunks = L_sz // block_len

        X_contig = X.contiguous()
        Y = torch.empty_like(X_contig)

        BLOCK_L = max(16, triton.next_power_of_2(block_len))
        BLOCK_N = max(16, triton.next_power_of_2(N_sz))
        BLOCK_P = min(64, max(16, triton.next_power_of_2(P_sz)))

        has_init = initial_states is not None
        if has_init:
            # Expected shape (B, 1, H, P, N) or (B, H, P, N)
            if initial_states.dim() == 5:
                init_t = initial_states[:, 0].contiguous()
            else:
                init_t = initial_states.contiguous()
            stride_ib, stride_ih, stride_ip, stride_in = init_t.stride()
        else:
            init_t = X_contig
            stride_ib, stride_ih, stride_ip, stride_in = 0, 0, 0, 0

        grid = (B_sz, H_sz, triton.cdiv(P_sz, BLOCK_P))
        _mamba2_ssd_fused_kernel[grid](
            X_contig,
            self.A,
            self.B,
            self.C,
            init_t,
            Y,
            X_contig.stride(0),
            X_contig.stride(1),
            X_contig.stride(2),
            X_contig.stride(3),
            self.A.stride(0),
            self.A.stride(1),
            self.A.stride(2),
            self.B.stride(0),
            self.B.stride(1),
            self.B.stride(2),
            self.B.stride(3),
            self.C.stride(0),
            self.C.stride(1),
            self.C.stride(2),
            self.C.stride(3),
            stride_ib,
            stride_ih,
            stride_ip,
            stride_in,
            n_chunks,
            block_len,
            P_sz,
            N_sz,
            HAS_INIT_STATES=has_init,
            BLOCK_L=BLOCK_L,
            BLOCK_P=BLOCK_P,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )
        return Y
