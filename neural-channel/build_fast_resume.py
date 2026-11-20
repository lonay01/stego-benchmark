"""Add a readable fast-resume overlay to the existing live notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "COCO_Neural_Channel_FAST_RESUME"
BASE_SHA256 = "5b70653cf2fb7b23d6ff1b8585aa1b684808ba311d956cf5fc20da4b6a6311e2"


def build(original, output=None):
    if hashlib.sha256((ROOT / "dist/COCO_Neural_Channel_RESUMABLE_source.zip").read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Frozen source archive changed")
    notebook = json.loads(Path(original).read_text(encoding="utf-8"))
    if any(c["id"] == "fast-resume-code" for c in notebook["cells"]):
        raise ValueError("Use the original backup, not an already patched notebook")
    source = (ROOT / "repairs/neural_fast_resume.py").read_text(encoding="utf-8")
    assert "'''" not in source
    checksum = hashlib.sha256(source.encode()).hexdigest()
    code = f'''# Fast resume is an explicit trust-in-saved-results mode, not a fresh full audit.
FAST_RESUME_SOURCE = r\x27\x27\x27{source}\x27\x27\x27
FAST_RESUME_SHA256 = {checksum!r}
FAST_RESUME_PATH = PROJECT / "src/neural_fast_resume.py"
fast_resume_bytes = FAST_RESUME_SOURCE.encode("utf-8")
if hashlib.sha256(fast_resume_bytes).hexdigest() != FAST_RESUME_SHA256:
    raise ValueError("Fast-resume source checksum mismatch")
if FAST_RESUME_PATH.exists() and FAST_RESUME_PATH.read_bytes() != fast_resume_bytes:
    raise ValueError("Different fast-resume overlay exists; use new scratch, keep OUTPUT_ROOT.")
FAST_RESUME_PATH.parent.mkdir(parents=True, exist_ok=True)
FAST_RESUME_PATH.write_bytes(fast_resume_bytes)
if hashlib.sha256(FAST_RESUME_PATH.read_bytes()).hexdigest() != FAST_RESUME_SHA256:
    raise ValueError("Fast-resume readback failed")
ENV["WMBENCH_NEURAL_FAST_RESUME_SHA256"] = FAST_RESUME_SHA256
print("Fast resume ready: skip complete methods; reuse the current-size case index.")
print("RivaGAN uses exact hash-verified local PNGs; completed results remain untouched.")
'''
    for cell in notebook["cells"]:
        if cell["id"] in {"neural-08", "neural-10", "neural-12"}:
            text = "".join(cell["source"])
            assert text.count('"neural_invismark_io_fix"') == 1
            cell["source"] = text.replace('"neural_invismark_io_fix"', '"neural_fast_resume"').splitlines(True)
        if cell["cell_type"] == "code":
            # Historical outputs remain in the backup, not in the new execution view.
            cell["outputs"], cell["execution_count"] = [], None
            cell["metadata"].pop("executionInfo", None)
    position = next(i for i, c in enumerate(notebook["cells"]) if c["id"] == "invismark-io-repair-code") + 1
    notebook["cells"][position:position] = [
        dict(cell_type="markdown", id="fast-resume-notes", metadata={}, source=[
            "## 1d. Fast resume: continue from saved results\n\n",
            "Completed methods are skipped using their existing completion status, counts, "
            "case keys and exact image/message/mode coverage. Their PNGs and individual results "
            "are not rescanned. This trusts the saved completion summaries; it is not a fresh "
            "full integrity audit. A five-image canary cannot satisfy a 100-image selection.\n\n",
            "For unfinished methods, reuse the saved case index where it covers the requested N. "
            "New data, Clean replay before attacks, result commits and package deletion retain "
            "the original checks. RivaGAN reuses exact cached carrier bytes and already committed "
            "Clean/resize controls. Missing/corrupt bytes remain errors. No scientific parameters "
            "or completed measurements change. Run all cells in order; do not run two controllers.\n"]),
        dict(cell_type="code", id="fast-resume-code", metadata={}, outputs=[], execution_count=None,
             source=code.splitlines(True))]
    notebook["metadata"].setdefault("colab", {})["name"] = NAME + ".ipynb"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=cell["id"])
    output = Path(output) if output else ROOT / "dist" / (NAME + ".ipynb")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(build(args.original, args.output))
