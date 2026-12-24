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
            or a.shape[1]==0 or y.dtype.kind not in "iu"
            or not np.isfinite(a).all() or np.any(y<0) or np.any(y>=a.shape[1])):
        raise ValueError("Expected finite active logits and matching integer targets")
    ties=a==a.max(axis=1,keepdims=True)
    counts=ties.sum(axis=1)
    errors=np.abs(np.arange(a.shape[1],dtype=np.int64)[None,:]-y.astype(np.int64)[:,None])
    lo=np.where(ties,errors,a.shape[1]).min(axis=1)
    hi=np.where(ties,errors,0).max(axis=1)
    expected=(errors*ties).sum(axis=1)/counts
    return dict(min_mae=float(lo.mean()),max_mae=float(hi.mean()),
                uniform_expected_mae=float(expected.mean()),tie_fraction=float((counts>1).mean()))
