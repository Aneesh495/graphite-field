"""Exact coordinate-bin error sensitivity to ties at the largest logit."""
import numpy as np


def argmax_tie_mae(logits, truth):
    """Compute min/max/uniform expected absolute error, without changing decoder.

    Rows are active coordinate tokens. Distinct logits have exactly one
    maximizing bin; a tie permits every maximal bin, not every vocabulary bin.
    No probabilistic calibration or stochastic model output is implied.
    """
    a=np.asarray(logits)
    y=np.asarray(truth)
    if (a.ndim!=2 or y.ndim!=1 or a.shape[0]!=y.size or not y.size
            or a.shape[1]==0 or a.dtype.kind not in "fiu" or y.dtype.kind not in "iu"
            or not np.isfinite(a).all() or np.any(y<0) or np.any(y>=a.shape[1])):
        raise ValueError("Expected finite active logits and matching integer targets")
    ties=a==a.max(axis=1,keepdims=True)
    counts=ties.sum(axis=1)
    # Typical decoder rows have one or a few maximal bins. Do not allocate
    # a dense integer error matrix and two masked copies for nonmaximal bins.
    # Dense adversarial ties retain the contiguous vectorized reference path.
    if int(counts.sum()) * 4 <= a.size:
        rows, columns = np.nonzero(ties)
        errors = np.abs(columns.astype(np.int64) - y[rows].astype(np.int64))
        lo = np.full(a.shape[0], a.shape[1], dtype=np.int64)
        hi = np.zeros(a.shape[0], dtype=np.int64)
        totals = np.zeros(a.shape[0], dtype=np.int64)
        np.minimum.at(lo, rows, errors)
        np.maximum.at(hi, rows, errors)
        np.add.at(totals, rows, errors)
        expected = totals / counts
    else:
        errors=np.abs(np.arange(a.shape[1],dtype=np.int64)[None,:]-y.astype(np.int64)[:,None])
        lo=np.where(ties,errors,a.shape[1]).min(axis=1)
        hi=np.where(ties,errors,0).max(axis=1)
        expected=(errors*ties).sum(axis=1)/counts
    return dict(min_mae=float(lo.mean()),max_mae=float(hi.mean()),
                uniform_expected_mae=float(expected.mean()),tie_fraction=float((counts>1).mean()))


def coordinate_group_rmse(predicted, truth, active):
    """Separate active-token, equal-scene and decoder-layer coordinate errors.

    Arrays are scene x decoder layer x window x coordinate field. Empty
    scenes/layers are counted but excluded from denominators; padded token
    coordinates never enter the error. This is descriptive, not calibration.
    """
    p, y, mask = np.asarray(predicted), np.asarray(truth), np.asarray(active)
    if (p.ndim != 4 or p.shape != y.shape or p.shape != mask.shape
            or any(n == 0 for n in p.shape) or p.dtype.kind not in "iu"
            or y.dtype.kind not in "iu" or mask.dtype.kind != "b" or not mask.any()):
        raise ValueError("Expected matching integer coordinates and nonempty boolean active mask")
    squared = np.zeros(p.shape, dtype=np.float64)
    px, yy = p[mask], y[mask]
    # Preserve adjacent integer differences beyond binary64's exact integer range.
    # The common small-coordinate path remains vectorized.
    if (np.any(px > 2**53) or np.any(yy > 2**53)
            or (px.dtype.kind == "i" and np.any(px < -(2**53)))
            or (yy.dtype.kind == "i" and np.any(yy < -(2**53)))):
        delta = (px.astype(object) - yy.astype(object)).astype(np.float64)
    else:
        delta = px.astype(np.float64) - yy.astype(np.float64)
    squared[mask] = delta ** 2
    scene_counts = mask.sum(axis=(1,2,3))
    scene_sums = squared.sum(axis=(1,2,3))
    nonempty = scene_counts > 0
    scene_mse = np.divide(scene_sums,scene_counts,out=np.zeros_like(scene_sums),where=nonempty)
    worst = int(np.argmax(np.where(nonempty,scene_mse,-1.0)))
    layer_counts = mask.sum(axis=(0,2,3))
    layer_sums = squared.sum(axis=(0,2,3))
    return {
        "pooled_token_rmse": float(np.sqrt(squared.sum()/mask.sum())),
        "balanced_scene_rmse": float(np.sqrt(scene_mse[nonempty].mean())),
        "worst_scene": {"index":worst,"tokens":int(scene_counts[worst]),"rmse":float(np.sqrt(scene_mse[worst]))},
        "active_tokens": int(mask.sum()),
        "scenes_with_tokens": int(nonempty.sum()),
        "scenes_total": int(len(scene_counts)),
        "decoder_layers": [
            {"index":i,"tokens":int(n),"rmse":float(np.sqrt(layer_sums[i]/n)) if n else None}
            for i,n in enumerate(layer_counts)
        ],
    }


def paired_scene_coordinate_audit(first, second, truth, active):
    """Exact two-sided sign-flip tail for paired absolute coordinate errors.

    Swap the two systems jointly within each independent scene, conditional on
    fixed paired observations and exchangeability under the null. A tokenwise
    reference is available only on tiny inputs; it is not valid for dependent
    tokens. The statistic sums integer absolute-error differences, not RMSE.
    """
    a, b, y, mask = map(np.asarray, (first, second, truth, active))
    if (a.ndim != 4 or a.shape != b.shape or a.shape != y.shape or a.shape != mask.shape
            or any(value.dtype.kind not in "iu" for value in (a, b, y))
            or mask.dtype.kind != "b" or not mask.any()):
        raise ValueError("Expected matched integer coordinate arrays and active mask")
    deltas = []
    totals = []
    for index in range(a.shape[0]):
        selected = mask[index]
        if not selected.any():
            continue
        row = [abs(int(x)-int(t))-abs(int(z)-int(t)) for x,z,t in
               zip(a[index][selected], b[index][selected], y[index][selected], strict=True)]
        deltas.extend(row)
        totals.append(sum(row))
    if not 2 <= len(totals) <= 16:
        raise ValueError("Exact audit supports 2..16 nonempty paired scenes")

    def tail(weights):
        from bisect import bisect_left, bisect_right
        from math import gcd

        observed = abs(sum(weights))
        assignments = 2**len(weights)
        if observed == 0:
            return {"extreme": assignments, "assignments": assignments, "tail_fraction": 1.0}
        scale = gcd(*weights)
        # A small attainable integer lattice compresses well in the original
        # sparse histogram. On wide lattices, enumerate only two half-cubes.
        span = 2 * (sum(abs(w) for w in weights) // scale) + 1
        if len(weights) <= 10 or span <= 2**((len(weights)+1)//2):
            sums = {0: 1}
            for weight in weights:
                next_sums = {}
                for value, count in sums.items():
                    for signed in (value + weight, value - weight):
                        next_sums[signed] = next_sums.get(signed, 0) + count
                sums = next_sums
            extreme = sum(count for value, count in sums.items() if abs(value) >= observed)
        else:
            def half_sums(part):
                values = [0]
                for weight in part:
                    values = [value + sign * weight for value in values for sign in (-1, 1)]
                return values
            half = len(weights) // 2
            right = sorted(half_sums(weights[half:]))
            # observed > 0, so the two tails are disjoint. Bisect endpoints
            # count duplicate half sums with their full assignment multiplicity.
            extreme = sum(bisect_right(right, -observed - value) + len(right) -
                          bisect_left(right, observed - value)
                          for value in half_sums(weights[:half]))
        return {"extreme": extreme, "assignments": assignments,
                "tail_fraction": extreme / assignments}

    return {"scene_error_differences": totals, "active_tokens": len(deltas),
            "scene_swap": tail(totals),
            "independent_token_reference": tail(deltas) if len(deltas)<=20 else None,
            "scope": "conditional paired scene swaps; independent-scene exchangeability required"}


def coordinate_baseline_balance(predicted, baseline, truth, active):
    """Paired descriptive MAE contrasts with token and scene denominators.

    A negative contrast favors the first prediction on the specified
    denominator. Neither denominator establishes a training improvement or
    selects a model. Pad values and empty scenes do not enter the contrast.
    """
    from fractions import Fraction

    a, b, y, mask = map(np.asarray, (predicted, baseline, truth, active))
    if (a.ndim != 4 or a.shape != b.shape or a.shape != y.shape or a.shape != mask.shape
            or any(v.dtype.kind not in "iu" for v in (a, b, y))
            or mask.dtype.kind != "b" or not mask.any()):
        raise ValueError("Expected matched integer coordinate arrays and active mask")
    counts, deltas = [], []
    for index in range(a.shape[0]):
        selected = mask[index]
        n = int(selected.sum())
        if not n:
            continue
        # Sum integer differences before converting to a float, preserving even
        # adjacent integer coordinates above binary64's exact integer range.
        delta = sum(abs(int(x) - int(t)) - abs(int(z) - int(t))
                    for x, z, t in zip(a[index][selected], b[index][selected],
                                       y[index][selected], strict=True))
        counts.append(n)
        deltas.append(delta)
    pooled = Fraction(sum(deltas), sum(counts))
    balanced = sum((Fraction(d, n) for d, n in zip(deltas, counts, strict=True)), Fraction()) / len(counts)
    return {
        "pooled_token_mae_delta": float(pooled),
        "equal_scene_mae_delta": float(balanced),
        "pooled_minus_equal_scene": float(pooled - balanced),
        "strict_direction_reversal": pooled * balanced < 0,
        "active_tokens": sum(counts),
        "nonempty_scenes": len(counts),
        "scene_token_counts": counts,
        "scene_absolute_error_deltas": deltas,
        "scope": "paired descriptive contrast against the frozen marginal baseline; negative favors model",
    }
