# SM80 patch: PyTorch versions of DeepGEMM's MQA-logits kernels for the sparse-attention
# indexer (DeepGEMM needs SM90+).  logits[i, j] = sum_h w[i, h] * relu(q[i, h] . k[j]).
import torch


def sm80_fallback() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() < (9, 0)


def _deq_rows(values: torch.Tensor, scales: torch.Tensor | None) -> torch.Tensor:
    k = values.float()
    if scales is not None and scales.dtype == torch.float32:
        k = k * scales.reshape(-1, 1)
    return k


def mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=torch.float32):
    qv, _ = q
    k = _deq_rows(*kv)
    qf, w = qv.float(), weights.float()
    M, H, _ = qf.shape
    N = k.shape[0]
    out = torch.zeros((M, max_seqlen_k), dtype=logits_dtype, device=qf.device)
    if M == 0 or N == 0 or max_seqlen_k == 0:
        return out
    step = max(1, int(2**28 // max(1, H * N)))
    cols = torch.arange(max_seqlen_k, device=qf.device)
    for r0 in range(0, M, step):
        r1 = min(M, r0 + step)
        s = torch.relu(torch.einsum("mhd,nd->mhn", qf[r0:r1], k))
        lg = torch.einsum("mhn,mh->mn", s, w[r0:r1])
        idx = (cu_seqlen_ks[r0:r1].long()[:, None] + cols[None]).clamp(max=N - 1)
        out[r0:r1] = lg.gather(1, idx).to(logits_dtype)
    return out


def _gather_k(kv_cache: torch.Tensor, blocks: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Gather cache blocks [B, nb] -> float K [B, nb*block_size, head_dim]."""
    c = kv_cache.reshape(kv_cache.shape[0], kv_cache.shape[1], -1)
    g = c[blocks.clamp(0, c.shape[0] - 1)]  # [B, nb, bs, row]
    if c.dtype == torch.uint8:  # head_dim FP8 bytes then one fp32 scale per row
        vals = g[..., :head_dim].contiguous().view(torch.float8_e4m3fn).float()
        sc = g[..., head_dim:head_dim + 4].contiguous().view(torch.float32)
        k = vals * sc
    else:
        k = g[..., :head_dim].float()
    return k.reshape(blocks.shape[0], -1, head_dim)


def paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, schedule_metadata, max_model_len,
                     logits_dtype=torch.float32, indices=None):
    qv, _ = q
    if qv.dim() == 3:  # varlen rows [R, H, D]
        qv = qv[:, None]
    B, nn, H, D = qv.shape
    bs = kv_cache.shape[1]
    w = weights.float().view(B, nn, H)
    out = torch.zeros((B * nn, max_model_len), dtype=logits_dtype, device=qv.device)
    if B == 0:
        return out
    L = min(max_model_len, int(context_lens.max()))
    if L <= 0:
        return out
    nblk = min(block_tables.shape[1], (L + bs - 1) // bs)
    bt = block_tables[:, :nblk].long()
    qf = qv.float()
    for c0 in range(0, nblk, 64):
        c1 = min(nblk, c0 + 64)
        kb = _gather_k(kv_cache, bt[:, c0:c1], D)
        s = torch.relu(torch.einsum("bnhd,bld->bnhl", qf, kb))
        lg = torch.einsum("bnhl,bnh->bnl", s, w).reshape(B * nn, -1)
        p0 = c0 * bs
        p1 = min(max_model_len, p0 + lg.shape[1])
        out[:, p0:p1] = lg[:, : p1 - p0].to(logits_dtype)
    return out


def paged_metadata(context_lens, block_size, num_slots, indices=None):
    return torch.zeros((num_slots + 1, 2), dtype=torch.int32, device=context_lens.device)
