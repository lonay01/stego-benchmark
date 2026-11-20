"""Static notebook validation and CPU regression tests against the frozen ZIP."""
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
from build_fast_resume import ROOT, NAME, BASE_SHA256, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    args = parser.parse_args()
    path = build(args.original)
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    old = json.loads(args.original.read_text(encoding="utf-8"))
    new = json.loads(path.read_text(encoding="utf-8"))
    old_cells = {c["id"]: c for c in old["cells"]}
    for cell in new["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=cell["id"])
        if cell["id"] in old_cells:
            expected = "".join(old_cells[cell["id"]]["source"])
            if cell["id"] in {"neural-08", "neural-10", "neural-12"}:
                expected = expected.replace('"neural_invismark_io_fix"', '"neural_fast_resume"')
            assert "".join(cell["source"]) == expected, cell["id"]
    assert len(new["cells"]) == len(old["cells"]) + 2
    archive_path = ROOT / "dist/COCO_Neural_Channel_RESUMABLE_source.zip"
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == BASE_SHA256
    with tempfile.TemporaryDirectory(prefix="neural-fast-validation-") as directory:
        target = Path(directory)
        with zipfile.ZipFile(archive_path) as archive:
            hashes = {}
            for name in archive.namelist():
                assert (target / name).resolve().is_relative_to(target.resolve())
                data = archive.read(name)
                hashes[name] = hashlib.sha256(data).hexdigest()
                if name.endswith(".py"):
                    ast.parse(data.decode("utf-8"), filename=name)
            archive.extractall(target)
        scope = {"PROJECT": target, "hashlib": hashlib, "ENV": {}}
        for cell_id, module in (("identity-repair-code", "neural_sdxl_identity_fix"),
                ("videoseal-repair-code", "neural_videoseal_download_fix"),
                ("invismark-io-repair-code", "neural_invismark_io_fix"),
                ("fast-resume-code", "neural_fast_resume")):
            code = next(c.source for c in notebook.cells if c.id == cell_id)
            expected = (ROOT / "repairs" / (module + ".py")).read_text(encoding="utf-8").encode()
            for _ in range(2):
                exec(compile(code, cell_id, "exec"), scope)
                assert (target / "src" / (module + ".py")).read_bytes() == expected
        for name in ("test_identity_fix", "test_videoseal_download_fix", "test_invismark_io_fix", "test_fast_resume"):
            (target / "tests" / (name + ".py")).write_bytes((ROOT / "repairs" / (name + ".py")).read_bytes())
        (target / "tests/fixtures").mkdir(exist_ok=True)
        (target / "tests/fixtures/videoseal_bank_identity.json").write_bytes(
            (ROOT / "repairs/fixtures/videoseal_bank_identity.json").read_bytes())
        env = {**os.environ, **scope["ENV"], "PYTHONPATH": os.pathsep.join([str(target / "src"), str(target / "production/src")]),
               "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(target / "tests"), "-v"],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        assert all(hashlib.sha256((target / name).read_bytes()).hexdigest() == expected for name, expected in hashes.items())
    output = result.stdout + result.stderr
    match = re.search(r"Ran (\d+) tests?", output)
    value = dict(notebook_valid=True, code_cells=sum(c.cell_type == "code" for c in notebook.cells),
        frozen_release_unchanged=True, base_archive_sha256=BASE_SHA256, tests_exit_code=result.returncode,
        tests_run=int(match[1]) if match else None, cuda_tested=False, official_weight_inference_tested=False,
        notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_notebook_sha256=hashlib.sha256(args.original.read_bytes()).hexdigest(), test_output=output)
    (ROOT / "dist" / (NAME + "_validation.json")).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(output[-22000:])
    print(json.dumps({k: v for k, v in value.items() if k != "test_output"}, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
