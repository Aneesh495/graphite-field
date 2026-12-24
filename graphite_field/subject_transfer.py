"""Measure the change in recipe similarity under subject-disjoint transfer.

The masked nearest-neighbor oracle sees the held-out target; majority
predictions do not. Neither quantity measures the learned stroke model.
"""
from collections import defaultdict
from fractions import Fraction

import numpy as np
from PIL import __version__ as pillow_version

from .core import canonical, digest
from .corpus import duplicate_targets, manifest
from .corpus_audit import counts, majority_mask, mean_iou, nearest_mask
from .geometry import mask

SIDES = (24, 48)


LABELS = ("seen_nearest", "unseen_nearest", "seen_majority", "unseen_majority")


def subject_composition(rows):
    """Paired transfer difficulty under observed-recipe and equal-subject weights."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["subject"]].append(row)

    def score(items, label):
        return sum((Fraction(row[label+"_intersection"], row[label+"_union"])
                    for row in items), Fraction()) / len(items)

    def pretty(value):
        return round(float(value), 6) if value is not None else None

    subject_means = {key: {label: score(items, label) for label in LABELS}
                     for key, items in sorted(groups.items())}
    recipe = {label: score(rows, label) if rows else None for label in LABELS}
    equal = {label: sum((mean[label] for mean in subject_means.values()), Fraction())
             / len(subject_means) if subject_means else None for label in LABELS}
    def gap(weights):
        if not rows:
            return None
        return pretty(weights["seen_nearest"] - weights["unseen_nearest"])
    return {"subjects": {key: {"recipes": len(groups[key]),
                              "mean_iou": {label: pretty(v) for label,v in means.items()}}
                         for key,means in subject_means.items()},
            "recipe_weighted": {label: pretty(v) for label,v in recipe.items()},
            "subject_equal": {label: pretty(v) for label,v in equal.items()},
            "paired_nearest_gap": {"recipe_weighted": gap(recipe), "subject_equal": gap(equal)}}


def audit_subject_transfer():
    corpus = manifest()
    excluded = duplicate_targets(corpus)
    training = [row for row in corpus["rows"] if row["split"] == "train"]
    test = [row for row in corpus["rows"] if row["split"] == "test"]
    included = sorted((row for row in test if row["target_sha256"] not in excluded),
                      key=lambda row: row["id"])
    per_view = defaultdict(list)
    for row in training:
        per_view[row["orientation"]].append(row)
    summaries = []
    for side in SIDES:
        bitmaps = {row["id"]: np.asarray(mask(row["subject"], row["orientation"],
                                              row["variant"], side)) > 127
                   for row in training + included}
        results = []
        for row in included:
            candidates = per_view[row["orientation"]]
            seen = [t for t in candidates if t["subject"] == row["subject"]]
            unseen = [t for t in candidates if t["subject"] != row["subject"]]
            reference = bitmaps[row["id"]]
            result = {"id": row["id"], "subject": row["subject"],
                      "orientation": row["orientation"], "seen_training_recipes": len(seen),
                      "unseen_training_recipes": len(unseen)}
            for label, pool in (("seen_nearest", candidates), ("unseen_nearest", unseen)):
                identity, intersection, union = nearest_mask(
                    reference, [(t["id"], bitmaps[t["id"]]) for t in pool])
                result.update({label + "_train_id": identity, label + "_intersection": intersection,
                               label + "_union": union})
            for label, pool in (("seen_majority", seen), ("unseen_majority", unseen)):
                intersection, union = counts(reference, majority_mask([bitmaps[t["id"]] for t in pool]))
                result.update({label + "_intersection": intersection, label + "_union": union})
            results.append(result)
        summaries.append({"side": side, "rows": results, "subject_composition": subject_composition(results), "mean_iou": {
            label: mean_iou(results, label) for label in
            ("seen_nearest", "unseen_nearest", "seen_majority", "unseen_majority")}})
    return {"format": "graphite-subject-transfer-v1",
            "manifest_sha256": digest(canonical(corpus)), "pillow": pillow_version,
            "test_recipes": len(test), "included_test_recipes": len(included),
            "excluded_full_target": len(test) - len(included), "resolutions": summaries,
            "scope": ("Frozen test recipes, equal recipe weights; exclude exact full targets shared "
                      "with training. Compare the same view with subject allowed versus all training "
                      "recipes of that subject removed. The nearest oracle uses target pixels, and "
                      "the seen majority uses only same-subject/view training. Unseen majority uses "
                      "only other subjects in the same view. Training pool sizes differ; this measures "
                      "transfer difficulty, not model performance or an equal-budget ablation.")}
