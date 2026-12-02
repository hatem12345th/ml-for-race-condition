"""Declarative manifest of verified dataset sources for Step 2 acquisition."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSource:
    """Metadata describing an upstream race-condition benchmark or corpus."""

    key: str
    name: str
    url: str
    local_subdir: str
    concurrency_model: str
    notes: str


DATASET_SOURCES: tuple[DatasetSource, ...] = (
    DatasetSource(
        key="dataracebench",
        name="LLNL DataRaceBench",
        url="https://github.com/LLNL/dataracebench.git",
        local_subdir="dataracebench",
        concurrency_model="openmp",
        notes="Self-contained OpenMP C/C++/Fortran microbenchmarks with race-yes/race-no labels.",
    ),
    DatasetSource(
        key="drb_ml",
        name="DataRaceBench-ML (DRB-ML)",
        url="https://github.com/thelechen/DataRaceBench-ML.git",
        local_subdir="drb_ml",
        concurrency_model="openmp",
        notes="Structured ML/LLM labels, variable names, line numbers, and prompt-response pairs.",
    ),
    DatasetSource(
        key="deeprace",
        name="DeepRace",
        url="https://github.com/tehranixyz/DeepRace.git",
        local_subdir="deeprace",
        concurrency_model="mixed",
        notes="OpenMP and POSIX Pthreads C/C++ source code corpus and AST baseline code.",
    ),
    DatasetSource(
        key="diversevul",
        name="DiverseVul",
        url="https://github.com/wagner-group/diversevul.git",
        local_subdir="diversevul",
        concurrency_model="cwe362_cwe367",
        notes="Large C/C++ CVE function corpus; filter for CWE-362 and CWE-367 in Step 2.",
    ),
)
