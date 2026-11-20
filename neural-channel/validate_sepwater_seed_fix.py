"""Validate the narrow notebook diff, frozen evidence and original freeze guard."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import nbformat
from build_sepwater_seed_fix import ROOT, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    original = args.evidence / "live-before.ipynb"
    target = ROOT / "dist/COCO_Neural_Channel_SEPWATER_SEED_FIX.ipynb"
    build(original, target)
    old = json.loads(original.read_text(encoding="utf-8"))
    new = json.loads(target.read_text(encoding="utf-8"))
    nbformat.validate(nbformat.from_dict(new))
    added = {"sepwater-seed-fix-code", "sepwater-seed-fix-notes"}
    assert [c for c in new["cells"] if c["id"] not in added] == old["cells"]
    assert new["metadata"] == old["metadata"]
    cells = [c for c in new["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        ast.parse("".join(cell["source"]), filename=cell["id"])

    expected = json.loads((args.evidence / "saved_installed_packages.json").read_text())
    lock = (args.evidence / "saved_requirements.lock").read_bytes()
    locked = sorted(line for line in lock.decode().splitlines() if line and not line.startswith("--"))
    assert expected == sorted(locked + ["pip==26.2.1"])
    archive = ROOT / "dist/COCO_Neural_Channel_RESUMABLE_source.zip"
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert archive_hash == "5b70653cf2fb7b23d6ff1b8585aa1b684808ba311d956cf5fc20da4b6a6311e2"
    with zipfile.ZipFile(archive) as zipped:
        assert lock == zipped.read("production/authors/locks/sepwater.txt")
        scope = {"__name__": "original_storage_guard"}
        exec(compile(zipped.read("production/src/authornight/storage.py"), "storage.py", "exec"), scope)
        with tempfile.TemporaryDirectory(prefix="sepwater-guard-") as folder:
            evidence = Path(folder) / "installed_packages.json"
            scope["freeze"](evidence, expected)
            preserved = evidence.read_bytes()
            try:
                scope["freeze"](evidence, sorted(locked + ["pip==26.3"]))
            except scope["EvidenceError"]:
                pass
            else:
                raise AssertionError("Original guard should reject the observed pip drift")
            scope["freeze"](evidence, expected)
            assert evidence.read_bytes() == preserved

    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                             str(ROOT / "repairs"), "-p", "test_sepwater_seed_fix.py", "-v"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    value = dict(code_cells=len(cells), notebook_valid=True, original_cells_unchanged=True,
                 original_metadata_unchanged=True, frozen_release_sha256=archive_hash,
                 exact_saved_lock_verified=True, original_freeze_guard_reproduced=True,
                 tests_exit_code=result.returncode, cuda_tested=False,
                 notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                 source_notebook_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                 test_output=result.stdout + result.stderr)
    (target.parent / (target.stem + "_validation.json")).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in value.items() if k != "test_output"}, indent=2))
    print(result.stderr)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
