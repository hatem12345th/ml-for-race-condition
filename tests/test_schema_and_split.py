"""Tests for RaceSample schema, deduplication, JSONL I/O, and group splitting."""

from pathlib import Path

import pytest

from race_detector.schema import (
    RaceSample,
    deduplicate_samples,
    read_samples_jsonl,
    write_samples_jsonl,
)
from race_detector.split import group_stratified_split


def _make_sample(sample_id: str, repo_id: str, code: str, label: int, lines: list[int] | None = None) -> RaceSample:
    return RaceSample(
        sample_id=sample_id,
        source="custom",
        repo_id=repo_id,
        file_path=f"{sample_id}.c",
        language="c",
        concurrency_model="openmp",
        code=code,
        label=label,
        race_lines=lines or [],
    )


def test_deduplicate_removes_exact_and_conflicting_hashes() -> None:
    samples = [
        _make_sample("1", "r1", "int x = 0;\n#pragma omp parallel\nx++;", 1, [3]),
        _make_sample("2", "r2", "int x = 0; \n  #pragma omp parallel\n  x++;", 1, [3]),
        _make_sample("3", "r3", "int y = 0; y++;", 0),
        _make_sample("4", "r4", "int y = 0; y++;", 1, [1]),
        _make_sample("5", "r5", "int z = 0;", 0),
    ]
    cleaned = deduplicate_samples(samples)
    assert [s.sample_id for s in cleaned] == ["1", "5"]


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    samples = [
        _make_sample("a", "repo_a", "#pragma omp parallel\nx++;", 1, [2, 2]),
        _make_sample("b", "repo_b", "int ok = 1;", 0),
    ]
    out_file = tmp_path / "samples.jsonl"
    write_samples_jsonl(samples, out_file)
    loaded = read_samples_jsonl(out_file)
    assert len(loaded) == 2
    assert loaded[0].race_lines == [2]
    assert loaded[1].label == 0


def test_group_stratified_split_has_zero_repo_leakage() -> None:
    samples = [
        _make_sample(f"s_{i}", f"repo_{i % 6}", f"int v{i} = {i};", i % 2)
        for i in range(18)
    ]
    splits = group_stratified_split(samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    train_repos = {s.repo_id for s in splits["train"]}
    val_repos = {s.repo_id for s in splits["val"]}
    test_repos = {s.repo_id for s in splits["test"]}

    assert train_repos and val_repos and test_repos
    assert train_repos.isdisjoint(val_repos)
    assert train_repos.isdisjoint(test_repos)
    assert val_repos.isdisjoint(test_repos)
    assert sum(len(v) for v in splits.values()) == len(samples)


def test_group_split_requires_three_groups() -> None:
    samples = [
        _make_sample("1", "r1", "a();", 1),
        _make_sample("2", "r2", "b();", 0),
    ]
    with pytest.raises(ValueError, match="at least 3"):
        group_stratified_split(samples)
