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
