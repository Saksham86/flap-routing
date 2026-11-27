"""Nested, hardware-aligned FLAP ladder (CLAUDE.md D3 "hardware-aligned pruning" + D5 "nested shared weights").

FLAP scores every head and MLP channel once, on the unpruned model, and one global threshold per ratio decides
what is kept. Within a layer, a head (channel) is kept iff its standardised score is above the threshold, so the
kept set of every ratio is the top-n of the layer's score order, and the sets are nested across ratios.

This module turns that property into a deployable ladder:
  * ``importance_order``: per layer, heads and channels sorted by FLAP score (descending, stable).
  * ``aligned_masks``: FLAP's masks with each layer's kept MLP channel count rounded to the nearest multiple of
    ``multiple`` (64 by default; at least ``multiple``), keeping the top-n channels by score. Heads are atomic
    (64 dims = two Q8_0 blocks), so they are unchanged. Rounding is monotone in the ratio, so nesting is kept.
  * ``check_prefix``: every variant keeps exactly the first n heads / channels of the importance order.
  * ``permute_model``: reorders heads and channels of every layer by the importance order. The permutation does
    not change the function, and afterwards every variant is a prefix slice of each weight matrix.

Why multiples of 64: the nested runtime slices the input dimension of attn_output and ffn_down, which 8-bit
(Q8_0) weights store in blocks of 32 values; 64 also keeps the widths SIMD-friendly. The aligned variants are new
variants: their accuracy is measured again (Colab outcome runs), not assumed equal to the unaligned ones.
"""
from __future__ import annotations

import torch

from .flap import PrunePlan, _dims, _standardize, compensation_bias, flap_masks, param_count


def head_and_channel_scores(scores: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-head [L, H] and per-channel [L, I] scores FLAP thresholds (flap_masks, identical computation)."""
    head_dim = scores["head_dim"]
    L = scores["attn_metric"].shape[0]
    attn = _standardize(scores["attn_metric"]).reshape(L, -1, head_dim).mean(dim=2)
    mlp = _standardize(scores["mlp_metric"])
    return attn, mlp


def _order(x: torch.Tensor) -> torch.Tensor:
    # descending, stable: ties keep the original index order (deterministic)
    return torch.stack([torch.sort(row, descending=True, stable=True).indices for row in x])


def importance_order(scores: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(head_order [L, H], chan_order [L, I]): position p holds the index of the p-th most important unit."""
    attn, mlp = head_and_channel_scores(scores)
    return _order(attn), _order(mlp)


def round_counts(counts: torch.Tensor, multiple: int, maximum: int) -> torch.Tensor:
    """Nearest multiple of ``multiple`` (half rounds up), clamped to [multiple, maximum]."""
    r = torch.div(counts + multiple // 2, multiple, rounding_mode="floor") * multiple
    return r.clamp(min=multiple, max=maximum)


def aligned_masks(scores: dict, ratio: float, multiple: int = 64) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """FLAP masks with every layer's MLP width rounded to a multiple of ``multiple`` (top-n by score)."""
    head_keep, chan_keep, thr = flap_masks(scores, ratio)
    L, I = chan_keep.shape
    counts = chan_keep.sum(dim=1)
    if ratio <= 0:
        return head_keep, chan_keep, {"threshold": thr, "flap_chan_counts": counts.tolist(),
                                      "aligned_chan_counts": counts.tolist()}
    new_counts = round_counts(counts, multiple, I)
    _, chan_order = importance_order(scores)
    aligned = torch.zeros_like(chan_keep)
    for i in range(L):
        aligned[i, chan_order[i, : int(new_counts[i])]] = True
    info = {"threshold": thr, "flap_chan_counts": counts.tolist(), "aligned_chan_counts": new_counts.tolist(),
            "channels_added": int((aligned & ~chan_keep).sum()), "channels_removed": int((chan_keep & ~aligned).sum())}
    return head_keep, aligned, info


def check_prefix(head_keep: torch.Tensor, chan_keep: torch.Tensor, head_order: torch.Tensor,
                 chan_order: torch.Tensor) -> None:
    """Raise unless every layer keeps exactly the first n units of the importance order."""
    for keep, order, what in ((head_keep, head_order, "heads"), (chan_keep, chan_order, "channels")):
        for i in range(keep.shape[0]):
            n = int(keep[i].sum())
            if not bool(keep[i, order[i, :n]].all()):
                raise AssertionError(f"layer {i}: kept {what} are not a prefix of the importance order")


def check_nested(masks: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """masks ordered by increasing ratio: each must be a subset of the previous one."""
    for (h0, c0), (h1, c1) in zip(masks, masks[1:]):
        if bool((h1 & ~h0).any()) or bool((c1 & ~c0).any()):
            raise AssertionError("variants are not nested")


def nested_plans(model, scores: dict, ratios: list[float], multiple: int = 64, tag: str = "flapnest",
                 meta: dict | None = None) -> tuple[list[PrunePlan], torch.Tensor, torch.Tensor]:
    """Aligned FLAP plans for ``ratios`` (increasing), checked to be nested prefixes of one importance order."""
    if list(ratios) != sorted(ratios):
        raise ValueError("ratios must be increasing")
    L, H, head_dim, hidden, I = _dims(model)
    head_order, chan_order = importance_order(scores)
    plans, masks = [], []
    for r in ratios:
        hk, ck, info = aligned_masks(scores, r, multiple)
        check_prefix(hk, ck, head_order, chan_order)
        if bool((~hk).all(dim=1).any()) or bool((~ck).all(dim=1).any()):
            raise ValueError(f"ratio {r}: a layer loses all heads or channels")
        ab, mb = compensation_bias(model, hk, ck, scores)
        plans.append(PrunePlan(tag, r, hk, ck, ab, mb,
                               meta={**(meta or {}), **info, "multiple": multiple,
                                     **param_count(L, H, head_dim, hidden, I, hk, ck)}))
        masks.append((hk, ck))
    check_nested(masks)
    return plans, head_order, chan_order


@torch.no_grad()
def permute_model(model, head_order: torch.Tensor, chan_order: torch.Tensor):
    """Reorder heads and MLP channels of every layer in place (function unchanged). Returns the model."""
    L, H, head_dim, hidden, I = _dims(model)
    for i, layer in enumerate(model.model.layers):
        att, mlp = layer.self_attn, layer.mlp
        rows = (head_order[i].unsqueeze(1) * head_dim + torch.arange(head_dim)).reshape(-1).to(att.q_proj.weight.device)
        for lin in (att.q_proj, att.k_proj, att.v_proj):
            lin.weight.data = lin.weight.data[rows].contiguous()
        att.o_proj.weight.data = att.o_proj.weight.data[:, rows].contiguous()
        ch = chan_order[i].to(mlp.gate_proj.weight.device)
        mlp.gate_proj.weight.data = mlp.gate_proj.weight.data[ch].contiguous()
        mlp.up_proj.weight.data = mlp.up_proj.weight.data[ch].contiguous()
        mlp.down_proj.weight.data = mlp.down_proj.weight.data[:, ch].contiguous()
    return model


def prefix_counts(plan: PrunePlan) -> tuple[list[int], list[int]]:
    """Per-layer kept heads and channels (the variant table of the nested runtime)."""
    return plan.head_keep.sum(dim=1).tolist(), plan.chan_keep.sum(dim=1).tolist()
