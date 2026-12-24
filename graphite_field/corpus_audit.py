"""Quantify silhouette similarity across the frozen synthetic recipe splits.

This is a geometry audit, not a learned-model score or a new training run.
"""

from collections import defaultdict
from fractions import Fraction

import numpy as np
from PIL import __version__ as pillow_version

from .core import canonical, digest, require
from .corpus import duplicate_targets, manifest
from .geometry import mask

MASK_SIDE = 24


def counts(reference, prediction):
    intersection = int(np.count_nonzero(reference & prediction))
    union = int(np.count_nonzero(reference | prediction))
    require(union > 0, "mask_audit", "Cannot compare two empty silhouette masks.")
    return intersection, union


def nearest_mask_detail(reference, candidates):
    """Retain all exact top-IoU identities as well as the stable representative."""
    ranked = []
    for identity, candidate in candidates:
        intersection, union = counts(reference, candidate)
        ranked.append((-Fraction(intersection, union), identity, intersection, union))
    require(bool(ranked), "mask_audit", "No matching training silhouette recipes.")
    best, identity, intersection, union = min(ranked)
    tied = sorted(row[1] for row in ranked if row[0] == best)
    return identity, intersection, union, tied


def nearest_mask(reference, candidates):
    """Use exact IoU ratios and a stable lexicographic recipe-ID tie break."""
    return nearest_mask_detail(reference, candidates)[:3]


def majority_mask(masks):
    """An inference-time baseline using training masks only; ties are background."""
    require(bool(masks), "mask_audit", "No training masks available.")
    return np.count_nonzero(np.stack(masks), axis=0) * 2 > len(masks)


def mean_iou(rows, prefix):
    ratios = [Fraction(row[prefix + "_intersection"], row[prefix + "_union"]) for row in rows]
    return round(float(sum(ratios) / len(ratios)), 6) if ratios else None


def audit_corpus():
    value = manifest()
    excluded = duplicate_targets(value)
    rows = value["rows"]
    bitmaps = {row["id"]: np.asarray(mask(row["subject"], row["orientation"],
                                          row["variant"], MASK_SIDE)) > 127 for row in rows}
    training = [row for row in rows if row["split"] == "train"]
    groups = defaultdict(list)
    for row in training:
        groups[(row["subject"], row["orientation"])].append((row["id"], bitmaps[row["id"]]))
    global_prediction = majority_mask([bitmaps[row["id"]] for row in training])
    conditioned_predictions = {key: majority_mask([bitmap for _, bitmap in group])
                               for key, group in groups.items()}

    held_out = []
    for row in sorted((row for row in rows if row["split"] != "train"), key=lambda r: r["id"]):
        bitmap = bitmaps[row["id"]]
        key = (row["subject"], row["orientation"])
        neighbor_id, intersection, union, tied = nearest_mask_detail(bitmap, groups[key])
        global_intersection, global_union = counts(bitmap, global_prediction)
        conditioned_intersection, conditioned_union = counts(bitmap, conditioned_predictions[key])
        held_out.append({
            "id": row["id"], "split": row["split"], "subject": row["subject"],
            "orientation": row["orientation"], "full_target_duplicate": row["target_sha256"] in excluded,
            "nearest_train_id": neighbor_id, "nearest_intersection": intersection, "nearest_union": union,
            "nearest_tied_ids": tied,
            "global_prediction_intersection": global_intersection, "global_prediction_union": global_union,
            "conditioned_prediction_intersection": conditioned_intersection,
            "conditioned_prediction_union": conditioned_union,
        })

    splits = {}
    for split in ("validation", "test"):
        population = [row for row in held_out if row["split"] == split]
        included = [row for row in population if not row["full_target_duplicate"]]
        splits[split] = {
            "recipes": len(population), "included": len(included),
            "excluded_full_target": len(population) - len(included),
            "exact_mask": sum(r["nearest_intersection"] == r["nearest_union"] for r in included),
            "nearest_tied_recipes": sum(len(r["nearest_tied_ids"]) > 1 for r in included),
            "nearest_max_tie_size": max((len(r["nearest_tied_ids"]) for r in included), default=0),
            "at_least_95pct_iou": sum(r["nearest_intersection"] * 100 >= r["nearest_union"] * 95
                                     for r in included),
            "nearest_oracle_mean_iou": mean_iou(included, "nearest"),
            "global_majority_mean_iou": mean_iou(included, "global_prediction"),
            "conditioned_majority_mean_iou": mean_iou(included, "conditioned_prediction"),
        }
    return {
        "format": "graphite-corpus-mask-audit-v1", "population": "frozen-recipe-uniform",
        "manifest_sha256": digest(canonical(value)), "pillow": pillow_version,
        "mask_side": MASK_SIDE, "training_recipes": len(training), "splits": splits,
        "held_out": held_out,
        "scope": ("Nearest-mask IoU is a target-aware similarity diagnostic, not a predictor. "
                  "Majority masks use only training recipes, with equal recipe weights. "
                  "Exact maximum-IoU ties retain all winning recipe IDs; the representative uses "
                  "the same stable lexicographic tie break. This is not the sampled training "
                  "campaign or a stroke-model generalization score."),
    }
