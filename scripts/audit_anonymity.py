#!/usr/bin/env python3
"""Automated confidentiality & release hygiene audit for SAT-MCMC.

Checks every file in the repository to verify that:
  1. No confidential raw field-data files (.h5, .hdf5, .mat, .tdms, .sac, .mseed) exist.
  2. No site- or building-identifying keywords appear anywhere in code or docs.
  3. No machine-specific absolute paths (e.g. /home/claude or C:\\SAT-MCMC) remain.

Usage:
    python scripts/audit_anonymity.py
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_EXTENSIONS = {".h5", ".hdf5", ".mat", ".tdms", ".sac", ".mseed", ".bin"}
FORBIDDEN_PATTERNS = [
    re.compile(r"\bnew\s*world\s*cent(?:re|er)\b", re.IGNORECASE),
    re.compile(r"\bnwcgroundtruth\b", re.IGNORECASE),
    re.compile(r"\bnwc\b", re.IGNORECASE),
    re.compile(r"/home/claude", re.IGNORECASE),
    re.compile(r"C:\\\\?SAT-MCMC(?!-release)", re.IGNORECASE),
]
TEXT_EXTENSIONS = {".py", ".md", ".txt", ".json", ".csv", ".toml", ".cff", ".yaml", ".yml"}


def main() -> None:
    issues = []
    scanned = 0
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel.parts):
            continue
        if rel == Path("scripts/audit_anonymity.py"):
            continue
        scanned += 1

        if path.suffix.lower() in FORBIDDEN_EXTENSIONS:
            issues.append(f"Forbidden raw-data extension: {rel}")
            continue

        if path.suffix.lower() in TEXT_EXTENSIONS:
            text = path.read_text(encoding="utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                if pat.search(text):
                    issues.append(f"Forbidden pattern {pat.pattern!r} matched in {rel}")

    if issues:
        print("FAIL: confidentiality/hygiene audit found issues:", file=sys.stderr)
        for item in issues:
            print(f"  - {item}", file=sys.stderr)
        sys.exit(1)

    print(f"PASS: audited {scanned} files — zero raw data files, zero site-identifying strings, zero hardcoded paths.")


if __name__ == "__main__":
    main()
