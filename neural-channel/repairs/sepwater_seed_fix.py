"""Restore SepWater's recorded pip version without weakening evidence checks.

Run once before the unchanged neural runner, never alongside another controller.
Only SepWater's temporary environment and a new repair receipt are written.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

VERSION = "sepwater-pip-seed-v1"
PIP = "26.2.1"


def packages(lines):
    """Reject ambiguous freeze entries instead of silently normalizing evidence."""
    result = {}
    for line in lines:
        match = re.fullmatch(r"([a-zA-Z0-9_.-]+)==([^\s;]+)", line)
        if not match:
            raise ValueError(f"Unsupported package entry: {line!r}")
        name, version = match.groups()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in result:
            raise ValueError(f"Duplicate package: {key}")
        result[key] = version
    return result


def pip_only(expected, observed):
    """Allow repair of pip alone; never accept a changed inference dependency."""
    left, right = packages(expected), packages(observed)
    if left.get("pip") != PIP:
        raise ValueError("This repair requires the recorded pip==26.2.1 environment")
    differences = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
    if set(differences) - {"pip"}:
        raise ValueError(f"Non-pip package mismatch; repair refused: {differences}")
    return differences


def restore(project, output, scratch, uv, run=subprocess.run, capture=subprocess.check_output):
    project, output, scratch = map(Path, (project, output, scratch))
    meta = output / "_runtime/_author/_meta/sepwater"
    evidence = meta / "installed_packages.json"
    lock = meta / "requirements.lock"
    original_evidence, original_lock = evidence.read_bytes(), lock.read_bytes()
    expected = json.loads(original_evidence)
    if not isinstance(expected, list) or expected != sorted(expected):
        raise ValueError("Invalid recorded package snapshot")
    if packages(expected).get("pip") != PIP:
        raise ValueError("Unexpected recorded pip version; nothing changed")
    shipped = project / "production/authors/locks/sepwater.txt"
    if original_lock != shipped.read_bytes():
        raise ValueError("Stored SepWater lock differs from frozen release")

    folder = scratch / "slots/sepwater/environments/sepwater"
    python = folder / "bin/python"
    folder.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UV_CACHE_DIR=str(scratch / "slots/sepwater/uv-cache"),
               UV_NO_CACHE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")

    def command(args):
        print("+", " ".join(map(str, args)), flush=True)
        run(list(map(str, args)), env=env, check=True, timeout=1800)

    def snapshot():
        text = capture([str(uv), "pip", "freeze", "--python", str(python)],
                       env=env, text=True, timeout=120)
        return sorted(line.strip() for line in text.splitlines() if line.strip())

    if not python.is_file():
        command([uv, "venv", "--python", "3.10.18", "--seed", folder])
    version = capture([str(python), "-c", "import platform; print(platform.python_version())"],
                      env=env, text=True, timeout=120).strip()
    if version != "3.10.18":
        raise ValueError(f"Unexpected SepWater Python: {version}")

    # This is the same frozen sync used by authornight.environment.prepare.
    # uv retains pip; the historical lock does not constrain that seed package.
    command([uv, "pip", "sync", "--python", python, lock])
    before = snapshot()
    differences = pip_only(expected, before)
    if differences:
        command([uv, "pip", "install", "--python", python, "--no-deps",
                 "--index-url", "https://pypi.org/simple", f"pip=={PIP}"])
    after = snapshot()
    if after != expected:
        raise ValueError("SepWater package readback does not exactly match saved evidence")
    if evidence.read_bytes() != original_evidence or lock.read_bytes() != original_lock:
        raise ValueError("SepWater evidence changed concurrently; stop this run")

    receipt = output / "_repairs" / VERSION / f"{time.time_ns()}.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(dict(repair=VERSION, python=str(python), before=before, after=after,
                       changed_packages=differences,
                       installed_packages_sha256=hashlib.sha256(original_evidence).hexdigest(),
                       lock_sha256=hashlib.sha256(original_lock).hexdigest(),
                       evidence_unchanged=True, gpu_inference_tested=False), stream, indent=2)
    print(f"SEPWATER SEED FIX OK: exact saved package list restored; receipt: {receipt}", flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "output", "scratch", "uv"):
        parser.add_argument("--" + name, required=True)
    restore(**vars(parser.parse_args()))
