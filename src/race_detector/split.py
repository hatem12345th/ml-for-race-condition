"""Leakage-free repository/project-level dataset splitting utilities."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from race_detector.schema import RaceSample


def group_stratified_split(
    samples: Sequence[RaceSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[RaceSample]]:
    """Split samples into train/val/test without leaking any repo_id across splits.

    Groups are processed largest-first (with deterministic seeded tie-breaking) and
    assigned greedily to preserve overall split sizes and positive-label balance.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if not samples:
        raise ValueError("Cannot split an empty sample collection")

    groups: dict[str, list[RaceSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.repo_id].append(sample)

    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct repo_id groups for train/val/test split, got {len(groups)}"
        )

    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    total_samples = len(samples)
    total_positives = sum(s.label for s in samples)

    buckets: dict[str, list[RaceSample]] = {"train": [], "val": [], "test": []}
    pos_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for _, group_samples in group_items:
        empty_splits = [name for name, items in buckets.items() if not items]
        if empty_splits:
            # Guarantee every split receives at least one group when len(groups) >= 3.
            target_split = max(empty_splits, key=lambda name: ratios[name])
        else:
            group_size = len(group_samples)
            group_pos = sum(s.label for s in group_samples)

            def score_split(name: str) -> float:
                target_n = ratios[name] * total_samples
                target_p = ratios[name] * total_positives
                size_deficit = (target_n - (len(buckets[name]) + group_size)) / max(1.0, target_n)
                pos_deficit = (
                    (target_p - (pos_counts[name] + group_pos)) / max(1.0, target_p)
                    if total_positives > 0
                    else 0.0
                )
                return size_deficit + 0.5 * pos_deficit

            target_split = max(ratios.keys(), key=score_split)

        buckets[target_split].extend(group_samples)
        pos_counts[target_split] += sum(s.label for s in group_samples)

    return buckets
