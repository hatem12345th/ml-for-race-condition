"""Static concurrency feature extraction for baseline modeling and EDA."""

from __future__ import annotations

import re

_PATTERN_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("omp_directives", re.compile(r"#\s*pragma\s+omp\b")),
    ("omp_parallel", re.compile(r"#\s*pragma\s+omp\s+parallel\b")),
    ("omp_sync", re.compile(r"#\s*pragma\s+omp\s+(?:critical|atomic|barrier|master|single)\b")),
    ("omp_data_clauses", re.compile(r"\b(?:private|firstprivate|lastprivate|reduction|shared)\b")),
    ("pthread_spawn_join", re.compile(r"\bpthread_(?:create|join)\b")),
    ("pthread_mutex_ops", re.compile(r"\bpthread_mutex_(?:lock|unlock|trylock|init|destroy)\b")),
    ("pthread_rwlock_cond", re.compile(r"\bpthread_(?:rwlock|cond)_\w+\b")),
    (
        "cpp_concurrency",
        re.compile(r"\bstd::(?:thread|jthread|mutex|shared_mutex|lock_guard|unique_lock|atomic)\b"),
    ),
    ("toctou_fs_calls", re.compile(r"\b(?:access|stat|lstat|fopen|open|unlink|rename|chmod|existsSync|exists)\b")),
    ("python_sync", re.compile(r"\b(?:threading\.Lock|RLock|Semaphore|with\s+\w*lock\w*|select_for_update|transaction)\b")),
    ("go_concurrency", re.compile(r"\b(?:go\s+\w+|sync\.(?:Mutex|RWMutex|WaitGroup)|atomic\.\w+|mu\.(?:Lock|RLock|Unlock))\b")),
    ("java_sync", re.compile(r"\b(?:synchronized|ReentrantLock|Atomic\w+|putIfAbsent|ConcurrentHashMap)\b")),
    ("js_async_ops", re.compile(r"\b(?:async|await|Promise\.all|runExclusive|mutex|acquire)\b")),
    ("shared_mutations", re.compile(r"(?:\+\+|--|[+\-*/]?=\s*(?!=)|\.(?:set|put|append|push|update|write)\s*\()")),
)


def extract_concurrency_features(code: str) -> dict[str, float]:
    """Extract lightweight lexical and concurrency-primitive features from source code."""
    lines = code.splitlines()
    nonempty_lines = sum(1 for line in lines if line.strip())

    features: dict[str, float] = {
        "loc": float(len(lines)),
        "nonempty_lines": float(nonempty_lines),
    }

    for name, pattern in _PATTERN_SPECS:
        features[name] = float(len(pattern.findall(code)))

    concurrency_ops = (
        features["omp_parallel"]
        + features["pthread_spawn_join"]
        + features["cpp_concurrency"]
        + features["go_concurrency"]
        + features["js_async_ops"]
    )
    sync_ops = (
        features["omp_sync"]
        + features["pthread_mutex_ops"]
        + features["pthread_rwlock_cond"]
        + features["python_sync"]
        + features["java_sync"]
    )
    features["sync_to_concurrency_ratio"] = sync_ops / max(1.0, concurrency_ops)
    features["sync_to_mutation_ratio"] = sync_ops / max(1.0, features["shared_mutations"])
    return features
