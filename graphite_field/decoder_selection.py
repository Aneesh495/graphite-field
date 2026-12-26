"""Holdout-only confirmation for frozen coordinate decoder candidates."""
from fractions import Fraction

import numpy as np


def _scene_ids(ids, count):
    if isinstance(ids, (str, bytes)):
        raise ValueError("Scene IDs must be a collection, not a scalar")
    try:
        ids = tuple(ids)
    except TypeError as exc:
        raise ValueError("Require a collection of scene IDs") from exc
    if (len(ids) != count or any(type(x) is not str or not x or x.strip() != x for x in ids)
            or len(set(ids)) != count):
        raise ValueError("Require unique nonempty canonical scene IDs")
    return set(ids)


def _score(prediction, truth, active):
    p, y, m = map(np.asarray, (prediction, truth, active))
    if (p.ndim != 4 or p.shape != y.shape or p.shape != m.shape
            or p.dtype.kind not in "iu" or y.dtype.kind not in "iu" or m.dtype.kind != "b"
            or not m.any()):
        raise ValueError("Require matching integer coordinates and active boolean mask")
    values = []
    for a, b, mask in zip(p, y, m):
        if mask.any():
            values.append(Fraction(sum(abs(int(x)-int(z)) for x, z in zip(a[mask], b[mask])),
                                   int(mask.sum())))
    return sum(values, Fraction()) / len(values)


def decoder_selection_audit(candidates, validation, confirmation):
    """Select lower equal-scene MAE, then expose only winner's confirmation.

    Each candidate maps its unique string name to (validation predictions,
    confirmation predictions). Each split is (truth, mask, scene IDs).
    Independent confirmation must be withheld during candidate design; identity
    checks alone cannot prove independence. No calibration claim is made.
    """
    y, m, ids = validation
    cy, cm, cids = confirmation
    if not candidates or any(type(k) is not str or not k for k in candidates):
        raise ValueError("Require named candidates")
    if len(np.shape(y)) != 4 or len(np.shape(cy)) != 4:
        raise ValueError("Require scene arrays")
    if _scene_ids(ids, len(y)) & _scene_ids(cids, len(cy)):
        raise ValueError("Validation and confirmation scenes overlap")
    scores = {name: _score(pair[0], y, m) for name, pair in candidates.items()}
    winner = min(scores, key=lambda name: (scores[name], name))
    held = _score(candidates[winner][1], cy, cm)
    return {"selected": winner, "validation_scene_mae": float(scores[winner]),
            "confirmation_scene_mae": float(held), "confirmation_minus_validation": float(held-scores[winner]),
            "candidate_count": len(scores), "validation_scenes": len(y), "confirmation_scenes": len(cy),
            "validation_scenes_with_tokens": int(np.asarray(m).any(axis=(1,2,3)).sum()),
            "confirmation_scenes_with_tokens": int(np.asarray(cm).any(axis=(1,2,3)).sum())}


def decoder_completion_bounds(a, b, truth, active, available_a, available_b, min_bin, max_bin):
    """Sharp equal-scene MAE(A)-MAE(B) bounds for known truth and missing predictions.

    Every planned coordinate remains in the active mask. Unavailable predictions
    may take any integer bin in [min_bin, max_bin]. Padding is ignored; an
    entirely empty active scene is not evidence. No missing-at-random assumption.
    """
    a, b, y, mask, ma, mb = map(np.asarray, (a, b, truth, active, available_a, available_b))
    if (type(min_bin) is not int or type(max_bin) is not int or min_bin > max_bin
            or y.ndim != 4 or not mask.any()
            or any(x.shape != y.shape for x in (a, b, mask, ma, mb))
            or any(x.dtype.kind not in "iu" for x in (a, b, y))
            or any(x.dtype.kind != "b" for x in (mask, ma, mb))):
        raise ValueError("Require aligned integer bins, boolean masks and a nonempty active roster")
    lower, upper, scenes, missing = Fraction(), Fraction(), 0, 0
    for pa, pb, target, active_scene, aa, bb in zip(a, b, y, mask, ma, mb, strict=True):
        count = int(active_scene.sum())
        if not count:
            continue
        scenes += 1
        lo, hi = 0, 0
        for xa, xb, yy, va, vb in zip(pa[active_scene], pb[active_scene], target[active_scene],
                                       aa[active_scene], bb[active_scene], strict=True):
            xa, xb, yy = int(xa), int(xb), int(yy)
            if not min_bin <= yy <= max_bin:
                raise ValueError("Active truth outside declared bin range")

            def error_bounds(x, present):
                if present:
                    if not min_bin <= x <= max_bin:
                        raise ValueError("Available prediction outside declared bin range")
                    error = abs(x - yy)
                    return error, error
                return 0, max(yy - min_bin, max_bin - yy)

            al, ah = error_bounds(xa, va)
            bl, bh = error_bounds(xb, vb)
            lo += al - bh
            hi += ah - bl
            missing += int(not va) + int(not vb)
        lower += Fraction(lo, count)
        upper += Fraction(hi, count)
    lower /= scenes
    upper /= scenes
    return {"lower": float(lower), "upper": float(upper),
            "lower_exact": str(lower), "upper_exact": str(upper),
            "strict_direction": -1 if upper < 0 else 1 if lower > 0 else 0,
            "active_scenes": scenes, "missing_predictions": missing}
