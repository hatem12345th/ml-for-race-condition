"""Structural AST/lock-scope and shared-variable dependency graph extractor."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")
_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "with",
        "as",
        "return",
        "def",
        "class",
        "import",
        "from",
        "const",
        "let",
        "var",
        "async",
        "await",
        "function",
        "defer",
        "func",
        "public",
        "private",
        "void",
        "int",
        "bool",
        "true",
        "false",
        "null",
        "None",
        "not",
        "and",
        "or",
        "in",
        "new",
    }
)

_READ_RE = re.compile(r"\b(?:if|exists|get|access|stat|lstat|read|select)\b|==|!=|<=|>=|<|>")
_WRITE_RE = re.compile(r"(?:\+\+|--|[+\-*/]?=(?!=)|\.(?:set|put|write|append|push|update)\s*\()")
_TOCTOU_RE = re.compile(r"\b(?:exists|access|stat|open|fopen|unlink|rename|db\.get|db\.set|store\.get|store\.set)\b")
_LOCK_ACQUIRE_RE = re.compile(
    r"(?:pthread_mutex_lock|mu\.Lock|with\s+\w*lock|with\s+db\.transaction|select_for_update|synchronized|"
    r"runExclusive|O_EXCL|putIfAbsent|atomic\.\w+|#pragma\s+omp\s+(?:critical|atomic)|std::lock_guard|std::unique_lock)"
)
_LOCK_RELEASE_RE = re.compile(r"(?:pthread_mutex_unlock|mu\.Unlock|defer\s+\w+\.Unlock)")
_CONCURRENCY_RE = re.compile(r"(?:pthread_create|#pragma\s+omp\s+parallel|\bgo\s+\w+|\basync\b|\bawait\b|\bstd::thread\b)")
_BRANCH_RE = re.compile(r"\b(?:if|else|for|while|switch|try|catch)\b")


@dataclass
class ConcurrencyGraph:
    """Line-level node feature matrix and normalized adjacency matrix for a code snippet."""

    node_features: np.ndarray  # shape: (num_lines, 12)
    adjacency: np.ndarray  # shape: (num_lines, num_lines)
    shared_vars: list[str]
    line_numbers: list[int]
    in_lock_mask: list[bool]


def _extract_line_identifiers(line: str) -> set[str]:
    return {tok for tok in _IDENT_RE.findall(line) if tok not in _KEYWORDS and len(tok) > 1}


def build_concurrency_graph(code: str) -> ConcurrencyGraph:
    """Build a structural lock-scope & shared-variable dependency graph over source lines."""
    raw_lines = code.splitlines()
    if not raw_lines:
        raw_lines = [""]

    n = len(raw_lines)
    feats = np.zeros((n, 12), dtype=np.float32)
    adj = np.eye(n, dtype=np.float32)

    line_idents: list[set[str]] = []
    ident_to_lines: dict[str, list[int]] = defaultdict(list)

    in_lock = False
    brace_depth = 0
    lock_brace_target: int | None = None
    lock_indent_target: int | None = None
    in_lock_mask: list[bool] = []
    prev_had_read_unlocked = False

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip()) if stripped else 0

        if lock_indent_target is not None and stripped and indent <= lock_indent_target:
            in_lock = False
            lock_indent_target = None

        has_acquire = bool(_LOCK_ACQUIRE_RE.search(line))
        has_release = bool(_LOCK_RELEASE_RE.search(line))

        if has_acquire:
            in_lock = True
            if stripped.endswith(":") and "{" not in stripped:
                lock_indent_target = indent
            elif "{" in stripped:
                lock_brace_target = brace_depth

        line_in_lock = in_lock
        in_lock_mask.append(line_in_lock)

        has_read = bool(_READ_RE.search(line))
        has_write = bool(_WRITE_RE.search(line))
        has_toctou = bool(_TOCTOU_RE.search(line))
        has_conc = bool(_CONCURRENCY_RE.search(line))
        has_branch = bool(_BRANCH_RE.search(line))

        idents = _extract_line_identifiers(line)
        line_idents.append(idents)
        for ident in idents:
            ident_to_lines[ident].append(idx)

        unlocked_write = float(has_write and not line_in_lock)
        check_then_act = float(prev_had_read_unlocked and has_write and not line_in_lock)
        if has_read and not line_in_lock:
            prev_had_read_unlocked = True
        elif line_in_lock:
            prev_had_read_unlocked = False

        feats[idx, 0] = min(len(stripped) / 100.0, 1.0)
        feats[idx, 1] = float(has_read)
        feats[idx, 2] = float(has_write)
        feats[idx, 3] = float(has_toctou)
        feats[idx, 4] = float(has_acquire)
        feats[idx, 5] = float(has_release)
        feats[idx, 6] = float(line_in_lock)
        feats[idx, 7] = float(has_conc)
        feats[idx, 8] = 0.0  # filled after shared_vars pass
        feats[idx, 9] = float(has_branch)
        feats[idx, 10] = unlocked_write
        feats[idx, 11] = check_then_act

        brace_depth += line.count("{") - line.count("}")
        if has_release or (lock_brace_target is not None and brace_depth <= lock_brace_target and "}" in line):
            in_lock = False
            lock_brace_target = None

    # Control-flow sequential edges
    for idx in range(n - 1):
        adj[idx, idx + 1] = 1.0
        adj[idx + 1, idx] = 1.0

    # Shared-variable data-access edges
    shared_vars: list[str] = []
    for ident, lines_idx in ident_to_lines.items():
        if len(lines_idx) >= 2:
            shared_vars.append(ident)
            for a in lines_idx:
                feats[a, 8] = min(feats[a, 8] + 0.25, 1.0)
                for b in lines_idx:
                    if a != b:
                        adj[a, b] = 1.0

    # Symmetric normalization D^{-1/2} A D^{-1/2}
    deg = adj.sum(axis=1)
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    norm_adj = adj * inv_sqrt_deg[:, None] * inv_sqrt_deg[None, :]

    return ConcurrencyGraph(
        node_features=feats,
        adjacency=norm_adj,
        shared_vars=sorted(shared_vars),
        line_numbers=list(range(1, n + 1)),
        in_lock_mask=in_lock_mask,
    )
