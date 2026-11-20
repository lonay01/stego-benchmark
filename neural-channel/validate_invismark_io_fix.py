"""Validate repair cells and execute offline tests against the frozen release."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

import nbformat
from build_invismark_io_fix import ROOT, NAME, BASE_SHA256, ENTRY_CELLS, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    args = parser.parse_args()
    notebook_path = build(args.original)
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    old = json.loads(args.original.read_text(encoding="utf-8"))
    new = json.loads(notebook_path.read_text(encoding="utf-8"))
    original_cells = {c["id"]: c for c in old["cells"]}
    assert new["metadata"] == old["metadata"]
    for cell in new["cells"]:
        if cell["id"] not in original_cells:
            continue
        expected = json.loads(json.dumps(original_cells[cell["id"]]))
        if cell["id"] in ENTRY_CELLS:
            expected["source"] = "".join(expected["source"]).replace(
                '"neural_videoseal_download_fix"', '"neural_invismark_io_fix"').splitlines(True)
        assert cell == expected, f"Unexpected existing-cell change: {cell['id']}"
    assert len(new["cells"]) == len(old["cells"]) + 2
    code_cells = 0
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=cell.id)
            code_cells += 1
    archive_path = ROOT / "dist/COCO_Neural_Channel_RESUMABLE_source.zip"
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == BASE_SHA256
    modules = {}
    with tempfile.TemporaryDirectory(prefix="neural-invismark-validation-") as directory:
        target = Path(directory)
        with zipfile.ZipFile(archive_path) as archive:
            files, parsed = {}, 0
            for name in archive.namelist():
                assert (target / name).resolve().is_relative_to(target.resolve())
                data = archive.read(name)
                files[name] = hashlib.sha256(data).hexdigest()
                if name.endswith(".py"):
                    ast.parse(data.decode("utf-8"), filename=name)
                    parsed += 1
            archive.extractall(target)
        scope = {"PROJECT": target, "hashlib": hashlib, "ENV": {}}
        for cell_id, module in (("identity-repair-code", "neural_sdxl_identity_fix.py"),
                ("videoseal-repair-code", "neural_videoseal_download_fix.py"),
                ("invismark-io-repair-code", "neural_invismark_io_fix.py")):
            source = next(c.source for c in notebook.cells if c.id == cell_id)
            path = target / "src" / module
            expected = (ROOT / "repairs" / module).read_text(encoding="utf-8").encode("utf-8")
            for _ in range(2):
                exec(compile(source, cell_id, "exec"), scope)
                assert path.read_bytes() == expected
            path.write_bytes(b"conflicting fixture overlay")
            try:
                exec(compile(source, cell_id, "exec"), scope)
            except ValueError:
                assert path.read_bytes() == b"conflicting fixture overlay"
            else:
                raise AssertionError("Conflicting overlay must not be overwritten")
            path.write_bytes(expected)
            modules[module] = hashlib.sha256(expected).hexdigest()
        for name in ("test_identity_fix.py", "test_videoseal_download_fix.py", "test_invismark_io_fix.py"):
            (target / "tests" / name).write_bytes((ROOT / "repairs" / name).read_bytes())
        (target / "tests/fixtures").mkdir(exist_ok=True)
        (target / "tests/fixtures/videoseal_bank_identity.json").write_bytes(
            (ROOT / "repairs/fixtures/videoseal_bank_identity.json").read_bytes())
        env = {**os.environ, **scope["ENV"], "PYTHONPATH": os.pathsep.join([
            str(target / "src"), str(target / "production/src")]), "PYTHONIOENCODING": "utf-8",
            "HF_HOME": str(target / "hf"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(target / "tests"), "-v"],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        assert all(hashlib.sha256((target / name).read_bytes()).hexdigest() == checksum
                   for name, checksum in files.items()), "Frozen source files were changed"
    output = result.stdout + result.stderr
    match = re.search(r"Ran (\d+) tests?", output)
    value = dict(notebook_valid=True, code_cells=code_cells,
        original_python_files_checked=parsed, frozen_release_unchanged=True,
        existing_cells_changed="three entrypoint names only; outputs, settings and all other cells preserved",
        base_archive_sha256=BASE_SHA256, module_sha256=modules,
        notebook_sha256=hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        source_notebook_sha256=hashlib.sha256(args.original.read_bytes()).hexdigest(),
        tests_exit_code=result.returncode, tests_run=int(match[1]) if match else None,
        cuda_tested=False, official_weight_inference_tested=False,
        python=sys.version, test_output=output)
    (ROOT / "dist" / (NAME + "_validation.json")).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(output)
    print(json.dumps({k: v for k, v in value.items() if k != "test_output"}, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
