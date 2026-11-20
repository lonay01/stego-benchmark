"""Insert one SepWater-only preflight into an exact backup of the live notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(original, output):
    notebook = json.loads(Path(original).read_text(encoding="utf-8"))
    if any(c.get("id") == "sepwater-seed-fix-code" for c in notebook["cells"]):
        raise ValueError("Already patched; use the untouched live backup")
    source = (ROOT / "repairs/sepwater_seed_fix.py").read_text(encoding="utf-8")
    assert "'''" not in source
    checksum = hashlib.sha256(source.encode()).hexdigest()
    code = f'''# SepWater-only recovery. Existing result/evidence files stay unchanged.
SEPWATER_SEED_SOURCE = r\x27\x27\x27{source}\x27\x27\x27
SEPWATER_SEED_SHA256 = {checksum!r}
if hashlib.sha256(SEPWATER_SEED_SOURCE.encode("utf-8")).hexdigest() != SEPWATER_SEED_SHA256:
    raise ValueError("SepWater repair source checksum mismatch")
if MODELS == "all" or "sepwater" in MODELS:
    subprocess.run([str(CONTROLLER), "-c", SEPWATER_SEED_SOURCE,
        "--project", str(PROJECT), "--output", str(OUTPUT_ROOT),
        "--scratch", str(SCRATCH_ROOT), "--uv", str(UV)], env=ENV, check=True)
else:
    print("SepWater is not selected; no environment changed.")
'''
    index = next(i for i, c in enumerate(notebook["cells"]) if c.get("id") == "neural-09")
    notebook["cells"][index:index] = [
        dict(cell_type="markdown", id="sepwater-seed-fix-notes", metadata={}, source=[
            "## SepWater: restore the recorded pip seed\n\n",
            "The original environment recorded `pip==26.2.1`, but `uv venv --seed` later "
            "installed pip 26.3. The frozen requirements lock does not include pip. "
            "This preflight syncs SepWater's existing lock and restores only pip if it differs. "
            "All other packages must match, and the complete package list is checked again. "
            "The saved evidence, bank, measurements, other methods and all original notebook "
            "cells remain unchanged. Repair receipts go to `_repairs/sepwater-pip-seed-v1/`.\n\n",
            "Run cells from the beginning after connecting Drive. Historical output below "
            "belongs to the previous execution, not proof that this repair has run.\n"]),
        dict(cell_type="code", id="sepwater-seed-fix-code", metadata={}, execution_count=None,
             outputs=[], source=code.splitlines(True))]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=cell["id"])
    Path(output).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return Path(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True)
    parser.add_argument("--output", required=True)
    print(build(**vars(parser.parse_args())))
