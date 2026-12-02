"""Loss-preserving, padding-free EuroBERT research training."""
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class _EfficientVarlen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu, maximum, dropout):
        expected = ['query', 'key', 'value', 'bias', 'cu_seqlens_q', 'cu_seqlens_k',
                    'max_seqlen_q', 'max_seqlen_k', 'dropout_p', 'custom_mask_type',
                    'compute_log_sumexp', 'scale', 'causal_diagonal', 'seqlen_k']
        op = torch.ops.aten._efficient_attention_forward.default
        if [a.name for a in op._schema.arguments] != expected:
            raise RuntimeError('Unsupported ATen attention ABI; revalidate before adapting')
        if q.device.type != 'cuda' or q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError('aten_efficient requires CUDA fp16/bf16 projections')
        out, lse, seed, offset, max_q, max_k = torch.ops.aten._efficient_attention_forward(
            q, k, v, None, cu, cu, maximum, maximum, dropout, 0, True)
        ctx.save_for_backward(q, k, v, out, lse, cu, seed, offset)
        ctx.max_q, ctx.max_k, ctx.dropout = max_q, max_k, dropout
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu, seed, offset = ctx.saved_tensors
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(), q, k, v, None, out, cu, cu, ctx.max_q, ctx.max_k,
            lse, ctx.dropout, seed, offset, 0, False)
        return dq, dk, dv, None, None, None


def attention(q, k, v, batch, dropout, backend):
    if backend == 'aten_efficient':
        groups = q.size(1) // k.size(1)
        k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        return _EfficientVarlen.apply(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                                     batch['cu'], batch['maximum'], dropout).squeeze(0)
    if backend != 'sdpa':
        raise ValueError('Unknown attention backend: ' + backend)
    # Independent segments are a small CPU/reference implementation, not a speed fallback.
    outputs = []
    for start, end in zip(batch['offsets'][:-1], batch['offsets'][1:]):
        qi, ki, vi = [t[start:end].transpose(0, 1).unsqueeze(0) for t in (q, k, v)]
        groups = qi.size(1) // ki.size(1)
        ki, vi = ki.repeat_interleave(groups, 1), vi.repeat_interleave(groups, 1)
        outputs.append(F.scaled_dot_product_attention(qi, ki, vi, dropout_p=dropout,
                                                      is_causal=False)[0].transpose(0, 1))
    return torch.cat(outputs)


def collate_packed(items, device):
    if not items or any(len(it['ids']) == 0 or len(it['markers']) == 0 for it in items):
        raise ValueError('Each pack needs nonempty decisions and candidates')
    lengths = [len(it['ids']) for it in items]
    offsets = np.cumsum([0] + lengths).tolist()
    if offsets[-1] >= 2 ** 31:
        raise ValueError('Packed token offsets exceed int32')
    kmax = max(len(it['markers']) for it in items)
    markers = np.zeros((len(items), kmax), dtype=np.int64)
    mask = np.zeros_like(markers, dtype=bool)
    targets = np.zeros_like(markers, dtype=np.float32)
    for i, it in enumerate(items):
        k = len(it['markers'])
        target = np.asarray(it['target'])
        if (len(target) != k or not np.isfinite(target).all() or (target < 0).any()
                or not np.isclose(target.sum(), 1., atol=1e-5)):
            raise ValueError('Invalid decision target')
        if any(m < 0 or m >= lengths[i] for m in it['markers']):
            raise ValueError('Candidate marker outside its decision')
        markers[i, :k] = np.asarray(it['markers']) + offsets[i]
        mask[i, :k], targets[i, :k] = True, target
    tensor = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    return dict(input_ids=tensor(np.concatenate([it['ids'] for it in items]), torch.long),
                positions=tensor(np.concatenate([np.arange(n) for n in lengths]), torch.long),
                token_types=tensor(np.repeat([it['qtype'] for it in items], lengths), torch.long),
                markers=tensor(markers, torch.long), mask=tensor(mask, torch.bool),
                target=tensor(targets, torch.float32), cu=tensor(offsets, torch.int32),
                offsets=offsets, maximum=max(lengths), count=len(items))


def _rotate_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def _encoder_layer(h, layer, cos, sin, batch, backend):
    norm = layer.input_layernorm(h)
    attn = layer.self_attn
    q, k, v = [proj(norm).view(len(h), -1, attn.head_dim)
               for proj in (attn.q_proj, attn.k_proj, attn.v_proj)]
    # Match the reference RoPE arithmetic before attention's autocast boundary.
    c, s = cos[:, None, :], sin[:, None, :]
    q, k = ((q * c + _rotate_half(q) * s).to(v.dtype),
            (k * c + _rotate_half(k) * s).to(v.dtype))
    dropout = attn.attention_dropout if layer.training else 0.
    h = h + attn.o_proj(attention(q, k, v, batch, dropout, backend).flatten(1))
    return h + layer.mlp(layer.post_attention_layernorm(h))


def _head_layer(h, layer, batch, backend):
    if not layer.norm_first:
        raise ValueError('Packed head requires the existing pre-norm architecture')
    a = layer.self_attn
    norm = layer.norm1(h)
    q, k, v = [t.view(len(h), a.num_heads, a.head_dim)
               for t in F.linear(norm, a.in_proj_weight, a.in_proj_bias).chunk(3, -1)]
    dropout = a.dropout if layer.training else 0.
    out = a.out_proj(attention(q, k, v, batch, dropout, backend).flatten(1))
    h = h + layer.dropout1(out)
    return h + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(h))))))


def forward_packed(model, batch, backend='aten_efficient', checkpointing=False):
    enc = model.encoder
    if enc.config.model_type != 'eurobert':
        raise ValueError('Packed research adapter supports EuroBERT only')
    h = enc.embed_tokens(batch['input_ids'])
    cos, sin = enc.rotary_emb(h.unsqueeze(0), batch['positions'].unsqueeze(0))
    for layer in enc.layers:
        fn = partial(_encoder_layer, layer=layer, cos=cos[0], sin=sin[0], batch=batch, backend=backend)
        h = checkpoint(fn, h, use_reentrant=False) if checkpointing and model.training else fn(h)
    h = enc.norm(h) + model.type_emb(batch['token_types'])
    if model.head is not None:
        for layer in model.head.layers:
            fn = partial(_head_layer, layer=layer, batch=batch, backend=backend)
            h = checkpoint(fn, h, use_reentrant=False) if checkpointing and model.training else fn(h)
        if model.head.norm is not None:
            h = model.head.norm(h)
    # Padded candidate slots are masked before each decision's independent softmax.
    logits = model.scorer(h[batch['markers']]).squeeze(-1).float()
    return logits.masked_fill(~batch['mask'], -1e4)


def ce_losses(logits, batch):
    return -(batch['target'] * F.log_softmax(logits.masked_fill(~batch['mask'], -1e4), -1)).sum(-1)


def ce_sum(logits, batch):
    return ce_losses(logits, batch).sum()


def microbatches(indices, items, token_budget):
    if token_budget <= 0:
        raise ValueError('token_budget must be positive')
    pack, tokens = [], 0
    for index in indices:
        length = len(items[index]['ids'])
        if pack and tokens + length > token_budget:
            yield pack
            pack, tokens = [], 0
        pack.append(index)
        tokens += length
    if pack:
        yield pack


def update_windows(indices, decisions_per_update):
    if decisions_per_update <= 0:
        raise ValueError('decisions_per_update must be positive')
    for start in range(0, len(indices), decisions_per_update):
        yield indices[start:start + decisions_per_update]
