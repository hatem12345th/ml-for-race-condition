"""Line-aligned code tokenization utilities for CAM and saliency localization."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||->|::|[^\s]")


def tokenize_code_with_lines(code: str) -> list[tuple[str, int]]:
    """Tokenize source code while tracking 1-based line numbers for each token."""
    tokens_with_lines: list[tuple[str, int]] = []
    for line_no, line in enumerate(code.splitlines(), start=1):
        for tok in _TOKEN_RE.findall(line):
            tokens_with_lines.append((tok, line_no))
    return tokens_with_lines
