import itertools
import unittest
import numpy as np
from graphite_field.coordinate_metrics import paired_scene_coordinate_audit


class PairedSceneSwapTests(unittest.TestCase):
    def test_replicated_coordinate_tokens_do_not_create_independent_scenes(self):
        y=np.zeros((6,1,1,3),dtype=np.int64)
        a=np.ones_like(y); b=np.zeros_like(y)
        result=paired_scene_coordinate_audit(a,b,y,np.ones_like(y,dtype=bool))
        self.assertEqual(result["scene_error_differences"],[3]*6)
        self.assertEqual(result["scene_swap"],dict(extreme=2,assignments=64,tail_fraction=2/64))
        self.assertEqual(result["independent_token_reference"]["extreme"],2)
        self.assertEqual(result["independent_token_reference"]["assignments"],2**18)

    def test_exact_oracle_padding_and_swap_symmetry(self):
        rng=np.random.default_rng(2235)
        for _ in range(24):
            a=rng.integers(0,12,(4,1,1,3)); b=rng.integers(0,12,a.shape); y=rng.integers(0,12,a.shape)
            mask=np.ones_like(a,dtype=bool);mask[0,0,0,0]=False
            c=paired_scene_coordinate_audit(a,b,y,mask)
            weights=c["scene_error_differences"]
            direct=sum(abs(sum(s*w for s,w in zip(signs,weights,strict=True)))>=abs(sum(weights))
                       for signs in itertools.product((-1,1),repeat=len(weights)))
            self.assertEqual(c["scene_swap"]["extreme"],direct)
            self.assertEqual(c["scene_swap"],paired_scene_coordinate_audit(b,a,y,mask)["scene_swap"])
        with self.assertRaises(ValueError):
            paired_scene_coordinate_audit(a[:1],b[:1],y[:1],mask[:1])

    def test_adaptive_exact_tail_matches_literal_assignments(self):
        rng = np.random.default_rng(521)
        for n in (2, 5, 10, 11, 12, 16):
            for repetition in range(5):
                weights = rng.integers(-10**9, 10**9, n, dtype=np.int64)
                if repetition == 0:
                    weights[:n//2] = 0
                if repetition == 1:
                    weights[:] = 3
                if repetition == 2:
                    weights[0] = -sum(weights[1:])
                a = np.maximum(weights,0).reshape(n,1,1,1)
                b = np.maximum(-weights,0).reshape(a.shape)
                y = np.zeros_like(a)
                mask = np.ones_like(a,dtype=bool)
                got = paired_scene_coordinate_audit(a,b,y,mask)
                direct = sum(abs(sum(s*int(w) for s,w in zip(signs,weights,strict=True)))>=abs(sum(map(int,weights)))
                             for signs in itertools.product((-1,1),repeat=n))
                self.assertEqual(got["scene_swap"]["extreme"],direct)
                self.assertEqual(got["independent_token_reference"]["extreme"],direct)
                self.assertEqual(got["scene_swap"]["assignments"],2**n)

    def test_native_paired_wide_and_repeated_support_benchmarks(self):
        import time
        import statistics
        import tracemalloc
        for name, weights in (("wide", [3**i for i in range(16)]),
                              ("repeated", [3]*16), ("zero-tail", [3]*8+[-3]*8)):
            weights = np.asarray(weights, dtype=np.int64)
            a = np.maximum(weights,0).reshape(16,1,1,1)
            b = np.maximum(-weights,0).reshape(a.shape)
            y = np.zeros_like(a)
            mask = np.ones_like(a,dtype=bool)
            args = (a,b,y,mask)
            expected = literal_prior_audit(*args)
            self.assertEqual(paired_scene_coordinate_audit(*args),expected)
            peaks,times = [[],[]],[[],[]]
            for rep in range(3):
                for side in ((0,1) if rep%2==0 else (1,0)):
                    tracemalloc.start()
                    start = time.perf_counter()
                    got = (literal_prior_audit,paired_scene_coordinate_audit)[side](*args)
                    times[side].append((time.perf_counter()-start)*1000)
                    peaks[side].append(tracemalloc.get_traced_memory()[1])
                    tracemalloc.stop()
                    self.assertEqual(got,expected)
            print(f"SCENE SIGN {name}: traced peak {min(peaks[0])} -> {min(peaks[1])} bytes, "
                  f"paired {statistics.median(times[0]):.3f} -> {statistics.median(times[1]):.3f} ms")


def literal_prior_audit(first, second, truth, active):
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
        observed = abs(sum(weights))
        sums = {0: 1}
        for weight in weights:
            next_sums = {}
            for value, count in sums.items():
                for signed in (value + weight, value - weight):
                    next_sums[signed] = next_sums.get(signed, 0) + count
            sums = next_sums
        extreme = sum(count for value, count in sums.items() if abs(value) >= observed)
        return {"extreme": extreme, "assignments": 2**len(weights),
                "tail_fraction": extreme / (2**len(weights))}

    return {"scene_error_differences": totals, "active_tokens": len(deltas),
            "scene_swap": tail(totals),
            "independent_token_reference": tail(deltas) if len(deltas)<=20 else None,
            "scope": "conditional paired scene swaps; independent-scene exchangeability required"}

