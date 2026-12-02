"""Generate a multi-language race condition dataset with line-level localization labels."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from race_detector.schema import RaceSample, write_samples_jsonl

# (language, concurrency_model, cwe, code_template, race_lines_for_vuln)
VULN_TEMPLATES: list[tuple[str, str, str, str, list[int]]] = [
    (
        "python",
        "cwe362",
        "CWE-362",
        "def update_{var}(db, delta):\n    cur = db.get('{var}')\n    if cur >= delta:\n        db.set('{var}', cur - delta)",
        [2, 4],
    ),
    (
        "python",
        "cwe367",
        "CWE-367",
        "import os\nif not os.path.exists('{var}.tmp'):\n    with open('{var}.tmp', 'w') as f:\n        f.write('{num}')",
        [2, 3],
    ),
    (
        "python",
        "threads",
        "CWE-362",
        "val = cache.get('{var}', 0)\nnew_val = val + {num}\ncache['{var}'] = new_val",
        [1, 3],
    ),
    (
        "go",
        "goroutines",
        "CWE-362",
        "func step_{var}() {{\n    if {var} > {num} {{\n        {var} = {var} - {num}\n    }}\n}}",
        [2, 3],
    ),
    (
        "go",
        "goroutines",
        "CWE-362",
        "go func() {{\n    stats['{var}'] = stats['{var}'] + {num}\n}}()",
        [2],
    ),
    (
        "c",
        "pthreads",
        "CWE-362",
        "void inc_{var}(void) {{\n    if (shared_{var} < {num}) {{\n        shared_{var}++;\n    }}\n}}",
        [2, 3],
    ),
    (
        "java",
        "threads",
        "CWE-362",
        "public void init_{var}() {{\n    if (map.get(\"{var}\") == null) {{\n        map.put(\"{var}\", {num});\n    }}\n}}",
        [2, 3],
    ),
    (
        "typescript",
        "async",
        "CWE-362",
        "export async function debit_{var}() {{\n    const cur = await store.get('{var}');\n    await store.set('{var}', cur - {num});\n}}",
        [2, 3],
    ),
]

SAFE_TEMPLATES: list[tuple[str, str, str | None, str]] = [
    (
        "python",
        "cwe362",
        None,
        "def update_{var}(db, delta, lock):\n    with lock:\n        cur = db.get('{var}')\n        if cur >= delta:\n            db.set('{var}', cur - delta)",
    ),
    (
        "python",
        "cwe362",
        None,
        "with db.transaction():\n    row = db.select_for_update('{var}')\n    row.val -= {num}",
    ),
    (
        "python",
        "cwe367",
        None,
        "import os\nfd = os.open('{var}.tmp', os.O_CREAT | os.O_EXCL | os.O_WRONLY)\nos.write(fd, b'{num}')",
    ),
    (
        "go",
        "goroutines",
        None,
        "func step_{var}() {{\n    mu.Lock()\n    defer mu.Unlock()\n    if {var} > {num} {{\n        {var} = {var} - {num}\n    }}\n}}",
    ),
    (
        "go",
        "goroutines",
        None,
        "atomic.AddInt64(&{var}, {num})",
    ),
    (
        "c",
        "pthreads",
        None,
        "void inc_{var}(void) {{\n    pthread_mutex_lock(&mtx);\n    if (shared_{var} < {num}) {{\n        shared_{var}++;\n    }}\n    pthread_mutex_unlock(&mtx);\n}}",
    ),
    (
        "java",
        "threads",
        None,
        "public void init_{var}() {{\n    synchronized (map) {{\n        map.putIfAbsent(\"{var}\", {num});\n    }}\n}}",
    ),
    (
        "typescript",
        "async",
        None,
        "export async function debit_{var}() {{\n    await mutex.runExclusive(async () => {{\n        const cur = await store.get('{var}');\n        await store.set('{var}', cur - {num});\n    }});\n}}",
    ),
]

VARS = ["account", "counter", "balance", "token", "session", "quota", "buffer", "slot", "index", "item", "cache", "credit", "limit", "state"]
EXT_MAP = {
    "python": "py",
    "go": "go",
    "c": "c",
    "java": "java",
    "typescript": "ts",
    "javascript": "js",
}


def _wrap_with_context(lang: str, code: str, race_lines: list[int], rng: random.Random) -> tuple[str, list[int]]:
    """Optionally prepend/append realistic benign setup/cleanup lines and shift race_lines."""
    if rng.random() < 0.4:
        return code, race_lines
    prefix_by_lang = {
        "python": f"# request handler check\nreq_id = '{rng.randint(1000, 9999)}'",
        "go": f"// worker step\nvar reqID = {rng.randint(1000, 9999)}",
        "c": f"/* concurrency check */\nint req_id = {rng.randint(1000, 9999)};",
        "java": f"// service method\nint reqId = {rng.randint(1000, 9999)};",
        "typescript": f"// async handler\nconst reqId = {rng.randint(1000, 9999)};",
        "javascript": f"// async handler\nconst reqId = {rng.randint(1000, 9999)};",
    }
    prefix = prefix_by_lang[lang]
    shift = len(prefix.splitlines())
    return f"{prefix}\n{code}", [ln + shift for ln in race_lines]


def build_split(split_name: str, n_samples: int, seed: int) -> list[RaceSample]:
    rng = random.Random(seed)
    samples: list[RaceSample] = []
    for i in range(n_samples):
        label = i % 2
        var = rng.choice(VARS) + f"_{rng.randint(1, 500)}"
        num = rng.randint(1, 500)
        if label == 1:
            lang, model, cwe, tmpl, race_lines = rng.choice(VULN_TEMPLATES)
            code = tmpl.format(var=var, num=num)
        else:
            lang, model, cwe, tmpl = rng.choice(SAFE_TEMPLATES)
            code = tmpl.format(var=var, num=num)
            race_lines = []

        code, race_lines = _wrap_with_context(lang, code, race_lines, rng)

        samples.append(
            RaceSample(
                sample_id=f"{split_name}_{i:05d}",
                source="custom",
                repo_id=f"{split_name}_repo_{i % 20}",
                file_path=f"src/{var}.{EXT_MAP[lang]}",
                language=lang,  # type: ignore[arg-type]
                concurrency_model=model,  # type: ignore[arg-type]
                code=code,
                label=label,  # type: ignore[arg-type]
                cwe=cwe,
                race_lines=race_lines,
                shared_vars=[var],
            )
        )
    rng.shuffle(samples)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-language race condition dataset.")
    parser.add_argument("--total", type=int, default=5000, help="Total samples across train/val/test (70/15/15)")
    args = parser.parse_args()

    n_train = int(round(args.total * 0.70))
    n_val = int(round(args.total * 0.15))
    n_test = args.total - n_train - n_val

    out_dir = ROOT_DIR / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [("train", n_train, 42), ("val", n_val, 43), ("test", n_test, 44)]
    for name, count, seed in splits:
        samples = build_split(name, count, seed)
        write_samples_jsonl(samples, out_dir / f"{name}.jsonl")
        print(f"Wrote {len(samples)} samples to {out_dir / f'{name}.jsonl'}")


if __name__ == "__main__":
    main()
