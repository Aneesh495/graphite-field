"""Repeatable grouped training runs and transparent evaluation controls."""
from __future__ import annotations

import os
from pathlib import Path
from random import Random
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import SUBJECTS, VIEWS, atomic_write, canonical, digest, require
from .corpus import DATA_VERSION, SPLITS, duplicate_targets, manifest, validate_manifest
from .geometry import mask, outline_windows, resample, shade_windows
from .net import (COARSE, FEATURES, FIELDS, FORMAT, PAD, WINDOWS, Planner, WindowDecoder, coarse_mask,
                  hatch_coordinates, load_checkpoint, quantize, scene_features)


def config_samples(split, count, seed, duplicate_set=None):
    rng = Random(seed)
    folded = {(row["subject"], row["orientation"], row["variant"]): row["target_sha256"] for row in manifest()["rows"]}
    values = []
    while len(values) < count:
        kind = rng.choice(SUBJECTS)
        view = rng.choice(VIEWS)
        variant = rng.choice(SPLITS[split])
        if duplicate_set and folded[kind, view, variant] in duplicate_set:
            continue
        density, softness = rng.uniform(.32, 1), rng.uniform(.3, .94)
        shadow = rng.choice((0, 35, 90, 145, 180, 215, 270, 325))
        x, y, size = rng.uniform(.14, .86), rng.uniform(.22, .78), rng.uniform(.12, .36)
        features = scene_features(kind, view, density, softness, shadow, x, y, size, rng.randrange(1, 7))
        pixel = np.asarray(mask(kind, view, variant), dtype=np.float32).reshape(-1) / 255
        contour = outline_windows(kind, view, variant)
        hatch, cross = shade_windows(kind, view, variant, density, shadow)
        values.append((features, pixel, [y, density], (contour, hatch, cross), shadow))
    return values


def targets(samples):
    x = torch.tensor([row[0] for row in samples])
    y = torch.from_numpy(np.stack([row[1] for row in samples]))
    traits = torch.tensor([row[2] for row in samples])
    inputs = torch.full((len(samples), 3, WINDOWS, FIELDS), PAD, dtype=torch.long)
    tokens = inputs.clone()
    stops = torch.full((len(samples), 3, WINDOWS), -1.0)
    for item, (_, _, _, sequences, shadow) in enumerate(samples):
        for layer, sequence in enumerate(sequences):
            for i, line in enumerate(sequence[:WINDOWS - 1]):
                center = sum(p[0] for p in line) / len(line)
                strength = .75 if layer == 0 and i < 7 else .42 + .29 * center
                width = .0024 if layer == 0 and i < 7 else .0017 + .00016 * layer
                lift = int(layer > 0 or i == 0 or i >= 7)
                path = resample(line, 5)
                if layer > 0:
                    path = hatch_coordinates(path, shadow, layer)
                event = quantize(path, strength, .11 + layer * .13, width, lift)
                tokens[item, layer, i] = torch.tensor(event)
                inputs[item, layer, i + 1] = tokens[item, layer, i]
                stops[item, layer, i] = 0
            stops[item, layer, min(len(sequence), WINDOWS - 1)] = 1
    return x, y, traits, inputs, tokens, stops


def masked_loss(logits, end, tokens, stops):
    active = tokens != PAD
    valid = stops >= 0
    return F.cross_entropy(logits[active], tokens[active]) + \
        .44 * F.binary_cross_entropy_with_logits(end[valid], stops[valid], pos_weight=torch.tensor(4.0))


def training_sha():
    return digest(b"".join(Path(__file__).with_name(name).read_bytes()
                           for name in ("core.py", "geometry.py", "lettering.py", "corpus.py",
                                        "net.py", "quickdraw.py", "train.py", "coordinate_metrics.py")))


def weights_digest(*models):
    return digest(b"".join(p.detach().numpy().tobytes() for model in models for p in model.parameters()))


def pretrain_decoder(decoder, seed, steps):
    from .quickdraw import load_subset, windows

    attribution, rows = load_subset()
    inputs = torch.full((len(rows), WINDOWS, FIELDS), PAD, dtype=torch.long)
    tokens = inputs.clone()
    ends = torch.full((len(rows), WINDOWS), -1.0)
    for index, row in enumerate(rows):
        paths = windows(row["strokes"], WINDOWS - 1)
        for offset, (line, lift) in enumerate(paths):
            mark = torch.tensor(quantize(line, .5, 0, .002, lift))
            inputs[index, offset + 1] = mark
            tokens[index, offset] = mark
            tokens[index, offset, 10:13] = PAD
            ends[index, offset] = 0
        ends[index, len(paths)] = 1
    random_seed = seed ^ 0x5134
    random = torch.Generator().manual_seed(random_seed)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=.0016, weight_decay=.003)
    initial = weights_digest(decoder)
    curve = []
    # Category, pressure, tilt and graphite width are absent from supervision.
    # Previous tokens carry neutral material placeholders.
    context = torch.zeros((24, FEATURES + COARSE * COARSE))
    contour = torch.zeros(24, dtype=torch.long)
    for step in range(1, steps + 1):
        index = torch.randint(len(rows), (24,), generator=random)
        logits, stop = decoder(context, contour, inputs[index])
        loss = masked_loss(logits, stop, tokens[index], ends[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
        optimizer.step()
        if step in (1, steps) or step % max(1, steps // 4) == 0:
            curve.append({"step": step, "training_loss": float(loss.detach())})
    return {"dataset_sha256": attribution["payload_sha256"], "samples": len(rows),
            "seed": random_seed, "steps": steps, "curves": curve, "initial_sha256": initial,
            "transferred_sha256": weights_digest(decoder)}


def save_checkpoint(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".weights-", delete=False) as file:
        tmp = Path(file.name)
        try:
            torch.save(content, file)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def evaluate(planner, decoder, data, baseline_mask, baseline_tokens):
    from .coordinate_metrics import argmax_tie_mae, coordinate_baseline_balance, coordinate_group_rmse

    x, y, traits, inputs, tokens, ends = data
    with torch.inference_mode():
        logits, material = planner(x)
        prediction = logits > 0
        target = y > .5
        iou = ((prediction & target).sum(1) / (prediction | target).sum(1)).mean()
        common = baseline_mask[None].expand_as(target)
        baseline_iou = ((common & target).sum(1) / (common | target).sum(1)).mean()
        layer_idx = torch.arange(3).repeat(len(x))
        context = torch.cat((x, coarse_mask(logits.sigmoid())), dim=1).repeat_interleave(3, dim=0)
        logits, stop = decoder(context, layer_idx, inputs.flatten(0, 1))
        flat_tokens, flat_ends = tokens.flatten(0, 1), ends.flatten(0, 1)
        active = flat_tokens[..., :10] != PAD
        actual = flat_tokens[..., :10]
        predicted = logits.argmax(-1)[..., :10]
        common_tokens = baseline_tokens[layer_idx, :, :10]
        stop_valid = flat_ends == 1
        return {"mask_iou": float(iou), "constant_mask_iou": float(baseline_iou),
                "trait_mae": float((material.sigmoid() - traits).abs().mean()),
                "teacher_forced_loss": float(masked_loss(logits, stop, flat_tokens, flat_ends)),
                "coordinate_bin_mae": float((predicted - actual).abs()[active].float().mean()),
                "coordinate_group_rmse": coordinate_group_rmse(
                    predicted.reshape(len(x),3,*predicted.shape[1:]).cpu().numpy(),
                    actual.reshape(len(x),3,*actual.shape[1:]).cpu().numpy(),
                    active.reshape(len(x),3,*active.shape[1:]).cpu().numpy()),
                "coordinate_baseline_balance": coordinate_baseline_balance(
                    predicted.reshape(len(x),3,*predicted.shape[1:]).cpu().numpy(),
                    common_tokens.reshape(len(x),3,*common_tokens.shape[1:]).cpu().numpy(),
                    actual.reshape(len(x),3,*actual.shape[1:]).cpu().numpy(),
                    active.reshape(len(x),3,*active.shape[1:]).cpu().numpy()),
                "coordinate_bin_argmax_ties": argmax_tie_mae(logits[..., :10, :][active].cpu().numpy(),
                                                              actual[active].cpu().numpy()),
                "marginal_coordinate_bin_mae": float((common_tokens - actual).abs()[active].float().mean()),
                "stop_recall_at_logit_0": float((stop[stop_valid] > 0).float().mean()),
                "samples": len(x), "coordinate_tokens": int(active.sum())}


def fit(directory, seed, steps, local=True, pretrain_steps=0):
    require(type(steps) is int and 10 <= steps <= 3000 and type(seed) is int and 0 <= seed < 2**32,
            "train_config", "Use 10 to 3,000 steps and an unsigned seed.")
    directory.mkdir(parents=True, exist_ok=True)
    require(type(pretrain_steps) is int and 0 <= pretrain_steps <= 3000 and (local or pretrain_steps == 0),
            "train_config", "Use up to 3,000 pretraining steps with the local decoder.")
    stem = "transfer" if pretrain_steps else ("local" if local else "simple")
    out = directory / f"{stem}-{seed}.pt"
    require(not out.exists(), "train_exists", "Use a new run directory or seed to preserve existing weights.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    data_manifest = manifest()
    validate_manifest(data_manifest)
    duplicates = duplicate_targets(data_manifest)
    train_data = targets(config_samples("train", 330, 82))
    val_data = targets(config_samples("validation", 54, 219, duplicates))
    test_data = targets(config_samples("test", 80, 301, duplicates))
    x, y, traits, inputs, tokens, ends = train_data
    mean_mask = y.mean(0) > .5
    modes = torch.mode(tokens, dim=0).values.clamp_max(PAD - 1)
    planner = Planner()
    decoder = WindowDecoder(local)
    initial = weights_digest(planner, decoder)
    pretrain = pretrain_decoder(decoder, seed, pretrain_steps) if pretrain_steps else None
    optimizer = torch.optim.AdamW((*planner.parameters(), *decoder.parameters()), lr=.0021, weight_decay=.003)
    curves = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        indices = torch.randint(len(x), (20,))
        layer_ids = torch.randint(3, (len(indices),))
        logits, predicted = planner(x[indices])
        plan_loss = F.binary_cross_entropy_with_logits(logits, y[indices]) + .75 * F.mse_loss(predicted.sigmoid(), traits[indices])
        context = torch.cat((x[indices], coarse_mask(logits.detach().sigmoid())), dim=-1)
        options, end = decoder(context, layer_ids, inputs[indices, layer_ids])
        mark_loss = masked_loss(options, end, tokens[indices, layer_ids], ends[indices, layer_ids])
        optimizer.zero_grad(set_to_none=True)
        (plan_loss + mark_loss).backward()
        nn.utils.clip_grad_norm_((*planner.parameters(), *decoder.parameters()), 2.0)
        optimizer.step()
        if step == 1 or step == steps or step % max(10, steps // 10) == 0:
            val = evaluate(planner, decoder, val_data, mean_mask, modes)
            curves.append({"step": step, "training_plan_loss": float(plan_loss.detach()),
                           "training_mark_loss": float(mark_loss.detach()), "validation": val})
    report = {"seed": seed, "steps": steps, "initial_weights_sha256": initial,
              "optimizer": "AdamW", "local_transformer": local, "curves": curves,
              "runtime_seconds": round(time.monotonic() - start, 3), "torch": str(torch.__version__),
              "split_counts": {"train": 330, "validation": 54, "test": 80},
              "excluded_cross_split_exact_targets": sorted(duplicates),
              "test": evaluate(planner, decoder, test_data, mean_mask, modes)}
    meta = {"format": FORMAT, "data_version": DATA_VERSION, "dataset": digest(canonical(data_manifest)),
            "training_sha256": training_sha(), "local": local, "steps": steps, "seed": seed}
    if pretrain:
        report["pretraining"] = pretrain
        meta["pretraining"] = {key: value for key, value in pretrain.items() if key != "curves"}
    save_checkpoint(out, {"meta": meta, "planner": planner.state_dict(), "decoder": decoder.state_dict()})
    load_checkpoint(out)
    report["checkpoint"] = out.name
    report["checkpoint_sha256"] = digest(out.read_bytes())
    report["lineage"] = meta
    atomic_write(directory / f"{out.stem}.json", canonical(report) + b"\n")
    atomic_write(directory / "corpus.json", canonical(data_manifest) + b"\n")
    return report
