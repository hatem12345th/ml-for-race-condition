"""Unified data sample schema, JSONL serialization, and deduplication."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class RaceSample(BaseModel):
    """Normalized representation of a code snippet labeled for race conditions."""

    sample_id: str
    source: Literal["drb_ml", "dataracebench", "deeprace", "diversevul", "custom"]
    repo_id: str
    file_path: str
    language: Literal[
        "c", "cpp", "fortran", "python", "go", "java", "javascript", "typescript", "other"
    ]
    concurrency_model: Literal[
        "openmp",
        "pthreads",
        "cwe362",
        "cwe367",
        "goroutines",
        "async",
        "threads",
        "web_race",
        "mixed",
        "unknown",
    ]
    code: str
    label: Literal[0, 1]
    cwe: str | None = None
    race_lines: list[int] = Field(default_factory=list)
    shared_vars: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sample_id", "repo_id", "file_path", "code")
    @classmethod
    def check_non_empty(cls, value: str) -> str:
        """Reject empty strings in core identifiers and source text."""
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return value

    @field_validator("race_lines")
    @classmethod
    def check_positive_lines(cls, lines: list[int]) -> list[int]:
        """Validate 1-based positive line numbers for localized annotations."""
        if any(line <= 0 for line in lines):
            raise ValueError("race_lines must contain positive 1-based line numbers")
        return sorted(set(lines))


def normalize_code_for_hash(code: str) -> str:
    """Collapse trivial line/whitespace differences before hashing for deduplication."""
    normalized_lines = [" ".join(line.split()) for line in code.splitlines()]
    return "\n".join(line for line in normalized_lines if line)


def compute_code_hash(code: str) -> str:
    """Return SHA-256 hex digest of whitespace-normalized source code."""
    normalized = normalize_code_for_hash(code)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deduplicate_samples(samples: Sequence[RaceSample]) -> list[RaceSample]:
    """Deduplicate samples by normalized code hash and drop label-conflicting collisions.

    If identical normalized code appears with both label=0 and label=1, all occurrences
    of that hash are removed to prevent noisy or contradictory ground truth across splits.
    """
    grouped: dict[str, list[RaceSample]] = defaultdict(list)
    for sample in samples:
        grouped[compute_code_hash(sample.code)].append(sample)

    cleaned: list[RaceSample] = []
    for group in grouped.values():
        labels = {item.label for item in group}
        if len(labels) == 1:
            cleaned.append(group[0])
    return cleaned


def write_samples_jsonl(samples: Sequence[RaceSample], path: str | Path) -> None:
    """Persist a sequence of RaceSample objects to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(sample.model_dump_json() + "\n")


def read_samples_jsonl(path: str | Path) -> list[RaceSample]:
    """Load RaceSample objects from a UTF-8 JSONL file."""
    in_path = Path(path)
    samples: list[RaceSample] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                samples.append(RaceSample.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(f"Invalid sample at {in_path}:{line_num}: {exc}") from exc
    return samples
