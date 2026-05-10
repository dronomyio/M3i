#!/usr/bin/env python3
"""
Idempotent compatibility patches for DeepSeek-V2-Lite + transformers >=4.45.

Run any time:
- after a fresh model download
- after wiping the transformers_modules cache
- as part of session setup
- if generation throws AttributeError on Cache methods

Safe to re-run — skips files that are already patched.
"""
import os
import re
import subprocess
import sys

PATCHES = [
    {
        "name": "DynamicCache.get_max_length removed in transformers 4.45+",
        "pattern": r"past_key_values\s*\.\s*get_max_length\s*\(\s*\)",
        "replacement": 'getattr(past_key_values, "get_max_length", lambda: None)()',
        "marker": 'getattr(past_key_values, "get_max_length"',
        "files_glob_name": "modeling_deepseek.py",
    },
    # Add more patches here as they're discovered. Each entry needs:
    #   pattern     -- regex of the broken code
    #   replacement -- the fixed code
    #   marker      -- string present in the replacement; if found in file, skip (idempotency)
]

def find_files(name: str):
    out = subprocess.check_output(
        ["find", "/", "-name", name, "-not", "-path", "*/proc/*"],
        stderr=subprocess.DEVNULL,
    ).decode().split()
    return out

def apply(patch):
    files = find_files(patch["files_glob_name"])
    if not files:
        print(f"[skip] no {patch['files_glob_name']} found for: {patch['name']}")
        return 0
    n_changed = 0
    for f in files:
        try:
            src = open(f).read()
        except OSError as e:
            print(f"[err]  {f}: {e}"); continue
        if patch["marker"] in src:
            print(f"[ok]   already patched: {f}")
            continue
        new, n = re.subn(patch["pattern"], patch["replacement"], src)
        if n == 0:
            print(f"[skip] pattern not present: {f}")
            continue
        open(f, "w").write(new)
        print(f"[fix]  {n} site(s) in {f}")
        n_changed += 1
    return n_changed

def main():
    print(f"[apply_compat_patches] {len(PATCHES)} patch(es) to evaluate\n")
    total = 0
    for p in PATCHES:
        print(f"--- {p['name']} ---")
        total += apply(p)
        print()
    print(f"[done] {total} file(s) modified")
    return 0

if __name__ == "__main__":
    sys.exit(main())
