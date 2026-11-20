"""Resume from saved manifests; do not audit completed PNGs again.

This is an explicit trust-in-saved-results mode, not a fresh full integrity audit.
Scientific operators, result commits, Clean replay and package hashes are unchanged.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

VERSION = "neural-fast-resume-v1"
ENTRYPOINT = "neural_fast_resume"
HASH_ENV = "WMBENCH_NEURAL_FAST_RESUME_SHA256"
PREVIOUS_SHA256 = "e83e3bf5d7838db84c1bc1fad840ba5a1332dfac64db85f7512b108e06970613"
MODES = ("native", "matched_39", "matched_42", "matched_45")


def module_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def saved_index(ctx, model):
    """Read two manifests, not thousands of bank records and PNGs.

    A five-image cache is never treated as a complete hundred-image selection.
    Existing keys still bind every case to the original scientific run identity.
    """
    from wmbench.io import read_json
    from wmbench_digital.spec import digest
    from wmbench_full_payload.storage import EvidenceError

    folder = Path(ctx["output"]) / model["id"]
    if not (folder / "cases.json").is_file() or not (folder / "coverage.json").is_file():
        return None
    coverage = read_json(folder / "coverage.json")
    expected = {(i["image_id"], r, m) for i in ctx["images"] for r in range(1, 6) for m in MODES}
    keys = [(r["image_id"], r["replicate"], r["mode"]) for r in coverage]
    if len(keys) != len(set(keys)):
        raise EvidenceError("Duplicate saved coverage entries")
    if set(keys) != expected:
        return None  # Different N: perform the original collection for this method only.
    if any(r["method"] != model["id"] or r["status"] not in {"saved", "unmatched"}
           or (r["mode"] == "native" and r["status"] != "saved") for r in coverage):
        raise EvidenceError("Invalid saved bank coverage")
    cases = read_json(folder / "cases.json")
    case_keys, ids = [], set()
    for case in cases:
        identity = case["id"]
        if identity in ids or case["method"] != model["id"]:
            raise EvidenceError("Duplicate or wrong-method saved case")
        ids.add(identity)
        body = {k: v for k, v in case.items() if k != "key"}
        if case["key"] != digest({"run": ctx["identity"], "case": body}):
            raise EvidenceError("Saved case belongs to a changed run or has changed metadata")
        case_keys.append((case["image_id"], case["replicate"], case["mode"]))
    saved = {k for k, r in zip(keys, coverage) if r["status"] == "saved"}
    if len(case_keys) != len(set(case_keys)) or set(case_keys) != saved:
        raise EvidenceError("Saved case index does not match coverage")
    return dict(cases=cases, coverage=coverage)


def completion(ctx, model, index):
    """Trust a complete report only when it covers this exact image selection."""
    from wmbench.io import read_json
    from wmbench_neural.spec import ATTACKS, digest

    if index is None:
        return None
    folder = Path(ctx["output"]) / model["id"]
    try:
        status = read_json(folder / "status.json")
        counts = read_json(folder / "tables/counts.json")
    except FileNotFoundError:
        return None
    total = len(index["cases"])
    planned = len(index["coverage"]) * len(ATTACKS)
    terminal = sum(counts.get(k, 0) for k in ("measured", "rejected", "blocked_generation"))
    if not (status.get("status") == "complete" and total > 0
            and counts.get("carriers") == counts.get("complete_carriers") == total
            and counts.get("planned_including_unmatched") == planned
            and counts.get("unmatched_excluded_evaluations") == planned - total * len(ATTACKS)
            and terminal == total * len(ATTACKS)
            and counts.get("error", 0) == counts.get("missing", 0) == 0):
        return None
    # The report was committed after all result reads; do not scan them again.
    # Missing report artifacts mean this method is not safe to skip as a whole.
    required = ("per_attack.csv.gz", "reference_and_clean.csv", "case_levels.json.gz",
                "attack_summary.csv", "macro_summary.csv", "matching_coverage.csv")
    if not all((folder / "tables" / name).is_file() for name in required):
        return None
    return dict(counts=counts, status=status, cases_sha256=digest(index["cases"]),
                coverage_sha256=digest(index["coverage"]), image_ids=[i["image_id"] for i in ctx["images"]])


class ResumePlan:
    def __init__(self):
        self.indexes = {}
        self.completed = {}

    def prepare(self, ctx):
        from wmbench.io import write_json
        pending = []
        for name in ctx["selected"]:
            index = saved_index(ctx, ctx["models"][name])
            self.indexes[name] = index
            receipt = completion(ctx, ctx["models"][name], index)
            if receipt:
                self.completed[name] = receipt
                print(f"FAST SKIP {name}: {len(index['cases'])} carriers already complete; "
                      "no PNG reads, no result rescan, no report rebuild", flush=True)
            else:
                pending.append(name)
                if index:
                    print(f"FAST INDEX {name}: reuse {len(index['cases'])} saved cases; "
                          "original PNG hashes checked when actually used", flush=True)
        target = Path(ctx["output"]) / "_repairs" / VERSION / "plans" / f"{time.time_ns()}.json"
        write_json(target, dict(version=VERSION, run_identity=ctx["identity"],
            mode="trust existing completion summaries; not a fresh full result/PNG audit",
            completed=self.completed, pending=pending, release_sha256=module_sha256()))
        print(f"RESUME PLAN: skip {len(self.completed)}, pending {len(pending)}; "
              f"next {pending[0] if pending else 'none'}. Audit: {target}", flush=True)
        return {**ctx, "selected": pending}

    def collect(self, original, ctx, model):
        index = self.indexes.get(model["id"])
        if index is not None:
            return index["cases"]
        return original(ctx, model)


def rivagan_carrier(job, case):
    """Read the same cached PNG bytes as geometry, never a replacement image."""
    import neural_invismark_io_fix as previous
    from wmbench.io import atomic_bytes
    from wmbench_full_payload.storage import EvidenceError, inside

    if job["model"]["id"] != "rivagan_benchmark" or case["method"] != "rivagan_benchmark":
        raise EvidenceError("RivaGAN carrier recovery called for another method")
    expected = case["carrier_sha256"]
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise EvidenceError("Invalid saved carrier checksum")
    source = inside(Path(job["bank"]), case["output"])
    target = inside(Path(job["slot"]) / "tmp/neural-inputs", case["id"] + ".png")

    def verify(data):
        if hashlib.sha256(data).hexdigest() != expected:
            raise EvidenceError("RivaGAN carrier SHA-256 mismatch; data preserved")

    try:
        data = target.read_bytes()
    except FileNotFoundError:
        for attempt in range(4):
            if time.time() >= job["deadline"]:
                raise TimeoutError("Carrier read budget reached")
            try:
                data = source.read_bytes()
                break
            except OSError as error:
                if error.errno not in previous.RETRYABLE or attempt == 3:
                    raise
                delay = previous.RETRY_DELAYS[attempt]
                if time.time() + delay >= job["deadline"]:
                    raise TimeoutError("Carrier retry budget reached") from error
                print(f"RIVAGAN source read retry {attempt + 1}/3: {type(error).__name__}", flush=True)
                time.sleep(delay)
        verify(data)
        if target.exists():
            verify(target.read_bytes())
        else:
            atomic_bytes(target, data)
        verify(target.read_bytes())
    else:
        verify(data)
    return target


def clean_wrapper(original, reuse_controls=False):
    def check(job, adapter, case, record):
        if job.get("model", {}).get("id") != "rivagan_benchmark":
            return original(job, adapter, case, record)
        from wmbench_neural import decode
        clean = record.get("rows", {}).get("clean", {})
        resize = record.get("resize_only", {})
        if (reuse_controls and clean.get("status") in {"measured", "rejected"}
                and resize.get("status") in {"measured", "rejected"}
                and clean.get("image_sha256") == case["carrier_sha256"]
                and decode.same(clean, case["clean"])):
            # Only the preflight stage may reuse its existing committed control.
            # Every new attack-decoder session still performs strict Clean replay.
            return None, clean.get("execution", {})
        carrier = rivagan_carrier(job, case)
        original_inside = decode.inside

        def lookup(root, relative):
            if Path(root) == Path(job["bank"]) and relative == case["output"]:
                return carrier
            return original_inside(root, relative)

        with patch.object(decode, "inside", lookup):
            return original(job, adapter, case, record)
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "validate", "prepare", "quality", "geometry", "controls", "generate", "decode", "report"))
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    checksum = module_sha256()
    if os.environ.get(HASH_ENV) != checksum:
        raise RuntimeError("Fast-resume checksum missing or changed; rerun its setup cell")
    import neural_invismark_io_fix as previous
    import neural_sdxl_identity_fix as identity
    if previous.module_sha256() != PREVIOUS_SHA256 or os.environ.get(previous.HASH_ENV) != PREVIOUS_SHA256:
        raise RuntimeError("Previous recovery changed; resume refused")
    from wmbench_neural import runner
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    original_context, original_collect = runner.context, runner.collect
    original_redirect = identity.redirect_child
    plan = ResumePlan()

    def context(project, config):
        return plan.prepare(original_context(project, config))

    def redirect(command, env, expected_sha256):
        forwarded, child_env = original_redirect(command, env, expected_sha256)
        if forwarded is not command:
            child_env = {**child_env, HASH_ENV: checksum}
        return forwarded, child_env

    with ExitStack() as stack:
        stack.enter_context(patch.object(previous, "ENTRYPOINT", ENTRYPOINT))
        stack.enter_context(patch.object(identity, "redirect_child", redirect))
        if args.action == "run":
            stack.enter_context(patch.object(runner, "context", context))
            stack.enter_context(patch.object(runner, "collect", lambda ctx, model: plan.collect(original_collect, ctx, model)))
        if args.action in {"geometry", "generate", "controls", "decode"} and settings["model"]["id"] == "rivagan_benchmark":
            if args.action in {"controls", "decode"}:
                from wmbench_neural import decode
                stack.enter_context(patch.object(decode, "check_clean", clean_wrapper(
                    decode.check_clean, reuse_controls=args.action == "controls")))
            else:
                from wmbench_neural import generate
                original_load = generate.load_images

                def load(bank, cases, cache=None):
                    # Native-byte cache is populated first; grid/Pillow stays unchanged.
                    for case in cases:
                        rivagan_carrier(settings, case)
                    return original_load(bank, cases, cache)

                stack.enter_context(patch.object(generate, "load_images", load))
        if args.action == "report":
            # Reuse existing complete tables; rebuild only unfinished methods.
            from wmbench_neural import report
            project = Path(runner.__file__).resolve().parents[2] / "production"
            ctx = original_context(project, settings)
            pending_ctx = plan.prepare(ctx)
            root = Path(settings["output"])
            for name in pending_ctx["selected"]:
                if (root / name / "cases.json").is_file():
                    report.method_report(root, name)
            report.final_report(root, pairwise=settings.get("pairwise", True))
        else:
            previous.main()


if __name__ == "__main__":
    main()
