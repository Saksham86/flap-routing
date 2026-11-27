"""Tests for the nested, hardware-aligned FLAP ladder (qacr.pruning.nested)."""
import copy

import torch

from qacr.pruning.flap import apply_plan, flap_masks, flap_scores, param_count
from qacr.pruning.nested import (aligned_masks, check_nested, check_prefix, importance_order, nested_plans,
                                 permute_model, prefix_counts, round_counts)
from tests.test_flap import calib, tiny


def test_round_counts():
    c = torch.tensor([1, 31, 32, 33, 95, 96, 97, 4000, 8192])
    r = round_counts(c, 64, 8192)
    assert r.tolist() == [64, 64, 64, 64, 64, 128, 128, 4032, 8192]
    assert (r % 64 == 0).all()


def test_flap_masks_are_prefixes_of_importance_order():
    m = tiny()
    scores = flap_scores(m, calib(), "cpu", log=None)
    ho, co = importance_order(scores)
    for r in (0.1, 0.2, 0.35, 0.5):
        h, c, _ = flap_masks(scores, r)
        check_prefix(h, c, ho, co)


def test_aligned_masks_multiple_and_nested():
    m = tiny()
    scores = flap_scores(m, calib(), "cpu", log=None)
    prev = None
    masks = []
    for r in (0.1, 0.2, 0.35):
        h, c, info = aligned_masks(scores, r, multiple=8)
        assert (c.sum(dim=1) % 8 == 0).all()
        fh, _, _ = flap_masks(scores, r)
        assert torch.equal(h, fh)                    # heads are never changed by rounding
        masks.append((h, c))
    check_nested(masks)


def test_nested_plans_and_permutation_equivalence():
    """Permuting heads/channels by importance leaves the function unchanged, and each variant then equals the
    prefix slice: masked model on original weights == physically pruned model built from the first n units."""
    m = tiny()
    ids = calib(1)[0]
    scores = flap_scores(m, calib(), "cpu", log=None)
    plans, ho, co = nested_plans(m, scores, [0.1, 0.3], multiple=8)
    ref = m(ids).logits
    pm = permute_model(copy.deepcopy(m), ho, co)
    assert torch.allclose(pm(ids).logits, ref, atol=1e-5)
    hd = m.config.hidden_size // m.config.num_attention_heads
    for plan in plans:
        want = apply_plan(copy.deepcopy(m), plan, physical=True)(ids).logits
        heads, chans = prefix_counts(plan)
        sliced = copy.deepcopy(pm)
        for i, layer in enumerate(sliced.model.layers):
            q = heads[i] * hd
            att, mlp = layer.self_attn, layer.mlp
            for lin in (att.q_proj, att.k_proj, att.v_proj):
                lin.weight.data = lin.weight.data[:q].contiguous()
            o = torch.nn.Linear(q, att.o_proj.out_features, bias=True)
            o.weight.data = att.o_proj.weight.data[:, :q].contiguous()
            o.bias.data = plan.attn_bias[i].clone()
            att.o_proj = o
            f = chans[i]
            mlp.gate_proj.weight.data = mlp.gate_proj.weight.data[:f].contiguous()
            mlp.up_proj.weight.data = mlp.up_proj.weight.data[:f].contiguous()
            d = torch.nn.Linear(f, mlp.down_proj.out_features, bias=True)
            d.weight.data = mlp.down_proj.weight.data[:, :f].contiguous()
            d.bias.data = plan.mlp_bias[i].clone()
            mlp.down_proj = d
        got = sliced(ids).logits
        assert torch.allclose(got, want, atol=1e-4), (plan.ratio, (got - want).abs().max())


def test_aligned_ratio_at_smollm2_dims():
    L, H, hd, hidden, I = 24, 32, 64, 2048, 8192
    g = torch.Generator().manual_seed(0)
    scores = {"attn_metric": torch.rand(L, hidden, generator=g) ** 2, "mlp_metric": torch.rand(L, I, generator=g),
              "head_dim": hd, "n_heads": H}
    for r in (0.1, 0.2, 0.35):
        h, c, _ = aligned_masks(scores, r, multiple=64)
        assert (c.sum(dim=1) % 64 == 0).all()
        got = param_count(L, H, hd, hidden, I, h, c)["achieved_ratio"]
        assert abs(got - r) < 0.01, (r, got)
