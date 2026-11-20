"""Add the InvisMark I/O overlay to a downloaded live notebook, not its ZIP."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NAME = "COCO_Neural_Channel_INVISMARK_IO_FIX"
BASE_SHA256 = "5b70653cf2fb7b23d6ff1b8585aa1b684808ba311d956cf5fc20da4b6a6311e2"
ENTRY_CELLS = {"neural-08", "neural-10", "neural-12"}


def repair_cell(source):
    if "'''" in source:
        raise ValueError("Embedded source contains the string delimiter")
    checksum = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return f'''# InvisMark carrier I/O only. The original bank and release stay read-only.
INVISMARK_REPAIR_SOURCE = r\x27\x27\x27{source}\x27\x27\x27
INVISMARK_REPAIR_SHA256 = {checksum!r}
INVISMARK_REPAIR_PATH = PROJECT / "src/neural_invismark_io_fix.py"
invismark_repair_bytes = INVISMARK_REPAIR_SOURCE.encode("utf-8")
if hashlib.sha256(invismark_repair_bytes).hexdigest() != INVISMARK_REPAIR_SHA256:
    raise ValueError("InvisMark repair source checksum mismatch")
if INVISMARK_REPAIR_PATH.exists() and INVISMARK_REPAIR_PATH.read_bytes() != invismark_repair_bytes:
    raise ValueError("Different InvisMark overlay exists; use new scratch, keep OUTPUT_ROOT.")
INVISMARK_REPAIR_PATH.parent.mkdir(parents=True, exist_ok=True)
INVISMARK_REPAIR_PATH.write_bytes(invismark_repair_bytes)
if hashlib.sha256(INVISMARK_REPAIR_PATH.read_bytes()).hexdigest() != INVISMARK_REPAIR_SHA256:
    raise ValueError("InvisMark repair readback failed")
ENV["WMBENCH_INVISMARK_IO_FIX_SHA256"] = INVISMARK_REPAIR_SHA256
print("InvisMark I/O recovery ready; exact source SHA-256 and strict Clean replay required.")
print("Bank, completed results, attack packages and other methods are unchanged. No job started yet.")
'''


def build(original, output=None):
    archive = ROOT / "dist/COCO_Neural_Channel_RESUMABLE_source.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Frozen release archive changed")
    notebook = json.loads(Path(original).read_text(encoding="utf-8"))
    if any(c["id"] == "invismark-io-repair-code" for c in notebook["cells"]):
        raise ValueError("Already repaired; use the original backup as the build input")
    source = (ROOT / "repairs/neural_invismark_io_fix.py").read_text(encoding="utf-8")
    ast.parse(source)
    changed = set()
    for cell in notebook["cells"]:
        if cell["id"] in ENTRY_CELLS:
            text = "".join(cell["source"])
            assert text.count('"neural_videoseal_download_fix"') == 1
            cell["source"] = text.replace('"neural_videoseal_download_fix"',
                '"neural_invismark_io_fix"').splitlines(True)
            changed.add(cell["id"])
    assert changed == ENTRY_CELLS
    position = next(i for i, c in enumerate(notebook["cells"])
                    if c["id"] == "videoseal-repair-code") + 1
    notebook["cells"][position:position] = [
        dict(cell_type="markdown", id="invismark-io-repair-notes", metadata={}, source=[
            "## 1c. InvisMark: read the verified carrier cache\n\n",
            "The interrupted Clean replay reopened a PNG on Drive although geometry preparation "
            "had already cached its exact bytes on the runtime SSD. This overlay redirects only "
            "InvisMark's Clean carrier reads to that cache and verifies the saved SHA-256 again. "
            "If no cache is available, the original source read has bounded retries. "
            "Missing files and mismatched hashes still stop the run. No images are re-embedded; "
            "Clean comparisons, model weights, attack settings and completed results stay unchanged.\n\n",
            "Resume with the same bank, results folder, GPU and batch size. Run the cells in order "
            "in a runtime with no other active benchmark. Previously displayed outputs below are "
            "historical until those cells are executed again.\n"]),
        dict(cell_type="code", id="invismark-io-repair-code", metadata={}, outputs=[],
             execution_count=None, source=repair_cell(source).splitlines(True)),
    ]
    # Preserve live settings (including MAX_HOURS), all existing outputs, and metadata.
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
