"""Offline regression tests. Synthetic data is not benchmark evidence."""
import copy
import errno
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

import neural_fast_resume as fix
import neural_invismark_io_fix as previous
import neural_videoseal_download_fix as video
import neural_sdxl_identity_fix as identity
from test_neural import Fixture, FakeChannel, FakeMetric
from wmbench.io import read_json, write_json, sha256
from wmbench_digital.spec import digest
from wmbench_full_payload.storage import EvidenceError
from wmbench_neural import runner, decode, generate, storage


class PlanTests(Fixture):
    def setUp(self):
        super().setUp()
        self.ctx = dict(output=self.root, identity="run-test", selected=["synthetic"],
            models={"synthetic": self.model}, images=[{"image_id": i} for i in (139, 285)])
        coverage, cases = [], []
        for image in self.ctx["images"]:
            for rep in range(1, 6):
                for mode in fix.MODES:
                    coverage.append(dict(method="synthetic", image_id=image["image_id"],
                        replicate=rep, mode=mode, status="saved" if mode == "native" else "unmatched"))
                case = {**self.cases[0], "image_id": image["image_id"], "replicate": rep,
                    "id": f"{image['image_id']}_{rep}_native"}
                case.pop("key")
                case["key"] = digest({"run": self.ctx["identity"], "case": case})
                cases.append(case)
        self.cases = cases
        write_json(self.root / "synthetic/cases.json", cases)
        write_json(self.root / "synthetic/coverage.json", coverage)
        self.counts = dict(carriers=10, complete_carriers=10, measured=210,
            planned_including_unmatched=840, unmatched_excluded_evaluations=630)
        write_json(self.root / "synthetic/tables/counts.json", self.counts)
        write_json(self.root / "synthetic/status.json", {"status": "complete", "session": "reuse"})
        for name in ("per_attack.csv.gz", "reference_and_clean.csv", "case_levels.json.gz",
                     "attack_summary.csv", "macro_summary.csv", "matching_coverage.csv"):
            (self.root / "synthetic/tables" / name).write_bytes(b"synthetic artifact")

    def test_skip_without_opening_pngs_or_per_carrier_results(self):
        original = Path.open
        def opening(path, *args, **kwargs):
            if path.suffix == ".png" or "records" in path.parts:
                raise AssertionError("A completed method must not rescan carriers/results")
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", opening):
            result = fix.ResumePlan().prepare(self.ctx)
        self.assertEqual(result["selected"], [])
        self.assertEqual(read_json(self.root / "synthetic/tables/counts.json"), self.counts)

    def test_changed_n_never_skips_previous_canary(self):
        ctx = {**self.ctx, "images": self.ctx["images"] + [{"image_id": 900}]}
        self.assertIsNone(fix.saved_index(ctx, self.model))
        self.assertEqual(fix.ResumePlan().prepare(ctx)["selected"], ["synthetic"])

    def test_cached_index_for_pending_method_does_not_recollect_bank(self):
        write_json(self.root / "synthetic/status.json", {"status": "running"})
        plan = fix.ResumePlan()
        ctx = plan.prepare(self.ctx)
        original = Mock(side_effect=AssertionError("full collect was called"))
        self.assertEqual(plan.collect(original, ctx, self.model), self.cases)
        original.assert_not_called()

    def test_invalid_count_error_missing_status_or_artifact_prevents_skip(self):
        index = fix.saved_index(self.ctx, self.model)
        for change in ({"complete_carriers": 9}, {"error": 1}, {"missing": 1},
                       {"planned_including_unmatched": 420}, {"measured": 209},
                       {"unmatched_excluded_evaluations": 0}):
            write_json(self.root / "synthetic/tables/counts.json", {**self.counts, **change})
            self.assertIsNone(fix.completion(self.ctx, self.model, index))
        write_json(self.root / "synthetic/tables/counts.json", self.counts)
        (self.root / "synthetic/tables/per_attack.csv.gz").unlink()
        self.assertIsNone(fix.completion(self.ctx, self.model, index))

    def test_changed_run_or_metadata_stops(self):
        with self.assertRaises(EvidenceError):
            fix.saved_index({**self.ctx, "identity": "another-run"}, self.model)
        self.cases[0]["carrier_sha256"] = "0" * 64
        write_json(self.root / "synthetic/cases.json", self.cases)
        with self.assertRaises(EvidenceError):
            fix.saved_index(self.ctx, self.model)

    def test_missing_cache_calls_original_collection_once(self):
        (self.root / "synthetic/cases.json").unlink()
        plan = fix.ResumePlan()
        ctx = plan.prepare(self.ctx)
        original = Mock(return_value=["collected"])
        self.assertEqual(plan.collect(original, ctx, self.model), ["collected"])
        original.assert_called_once_with(ctx, self.model)

    def test_duplicate_coverage_and_cases_fail_closed(self):
        path = self.root / "synthetic/coverage.json"
        coverage = read_json(path)
        write_json(path, coverage + coverage[:1])
        with self.assertRaises(EvidenceError):
            fix.saved_index(self.ctx, self.model)
        write_json(path, coverage)
        write_json(self.root / "synthetic/cases.json", self.cases + self.cases[:1])
        with self.assertRaises(EvidenceError):
            fix.saved_index(self.ctx, self.model)


class RivaTests(Fixture):
    def setUp(self):
        super().setUp()
        self.job["model"] = {**self.model, "id": "rivagan_benchmark"}
        for case in self.cases:
            case["method"] = "rivagan_benchmark"
        for name in ("cases", "attack-cases"):
            write_json(self.root / "rivagan_benchmark" / (name + ".json"), self.cases)
        self.case = self.cases[0]
        self.source = self.bank / self.case["output"]
        self.target = Path(self.job["slot"]) / "tmp/neural-inputs" / (self.case["id"] + ".png")

    def seed(self):
        generate.prepare_geometry(self.job)

    def call(self, action):
        config = self.base / "job.json"
        write_json(config, self.job)
        env = {fix.HASH_ENV: fix.module_sha256(), previous.HASH_ENV: previous.module_sha256(),
               video.HASH_ENV: video.file_sha256(video.__file__), identity.HASH_ENV: identity.module_sha256()}
        with patch.dict(os.environ, env), patch.object(sys, "argv", ["fix", action, "--settings", str(config)]):
            fix.main()

    def test_cached_png_survives_drive_absence_and_clean_still_matches(self):
        self.seed()
        self.source.unlink()
        with patch.object(decode.worker, "measured", side_effect=self.fake_measured) as measured, \
                patch.object(decode.worker, "runtime_info", return_value={}):
            fix.clean_wrapper(decode.check_clean)(self.job, object(), self.case, {"rows": {}})
        self.assertEqual(measured.call_args.args[1], self.target)
        self.assertEqual(sha256(self.target), self.case["carrier_sha256"])

    def test_source_retry_and_persistent_failure_are_bounded(self):
        original = Path.read_bytes
        calls = []
        def read(path):
            if path == self.source:
                calls.append(1)
                if len(calls) < 3:
                    raise FileNotFoundError(errno.ENOENT, "synthetic transient")
            return original(path)
        with patch.object(Path, "read_bytes", read), patch.object(fix.time, "sleep"):
            self.assertEqual(fix.rivagan_carrier(self.job, self.case), self.target)
        self.assertEqual(len(calls), 3)
        self.source.unlink()
        self.target.unlink()
        with patch.object(fix.time, "sleep") as sleep, self.assertRaises(FileNotFoundError):
            fix.rivagan_carrier(self.job, self.case)
        self.assertEqual(sleep.call_count, 3)

    def test_corruption_deadline_and_wrong_method_are_not_ignored(self):
        self.seed()
        self.target.write_bytes(b"corrupt cache")
        with self.assertRaises(EvidenceError):
            fix.rivagan_carrier(self.job, self.case)
        self.assertEqual(self.target.read_bytes(), b"corrupt cache")
        self.target.unlink()
        with self.assertRaises(TimeoutError):
            fix.rivagan_carrier({**self.job, "deadline": time.time() - 1}, self.case)
        with self.assertRaises(EvidenceError):
            fix.rivagan_carrier(self.job, {**self.case, "method": "other"})

    def test_controls_resume_skips_saved_measurements_and_decode_does_not(self):
        self.seed()
        with patch.object(decode, "load", return_value=object()), \
                patch.object(decode.worker, "measured", side_effect=self.fake_measured) as measured, \
                patch.object(decode.worker, "runtime_info", return_value={}):
            self.call("controls")
            before = {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases}
            measured.reset_mock()
            self.call("controls")
            measured.assert_not_called()
            self.assertEqual(before, {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases})
            with patch.object(generate, "NeuralChannel", FakeChannel), patch.object(generate, "PerceptualMetric", FakeMetric):
                self.call("generate")
            self.source.unlink()
            self.call("decode")
            self.assertGreater(measured.call_count, 0)
            before = {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases}
            measured.reset_mock()
            self.call("decode")
            measured.assert_not_called()
            self.assertEqual(before, {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases})

    def test_clean_drift_is_still_an_error(self):
        self.seed()
        row = {**self.case["clean"], "ber": .5, "exact": False}
        with patch.object(decode.worker, "measured", return_value=row), \
                patch.object(decode.worker, "runtime_info", return_value={}), self.assertRaises(EvidenceError):
            fix.clean_wrapper(decode.check_clean)(self.job, object(), self.case, {"rows": {}})

    def test_other_methods_are_unchanged(self):
        original = Mock(return_value="delegated")
        with patch.object(fix, "rivagan_carrier", side_effect=AssertionError("wrong method")):
            result = fix.clean_wrapper(original)({**self.job, "model": self.model}, object(), self.case, {})
        self.assertEqual(result, "delegated")

    def test_worker_forwarding_retains_all_overlay_hashes(self):
        from wmbench import colab_canary
        self.job.update(output=str(self.root), project=str(self.base / "project"))
        prepared = self.root / "rivagan_benchmark/_meta/prepared.json"
        write_json(prepared, {"status": "ready", "python": "synthetic-decoder-python"})
        def run(project, settings):
            runner.invoke(self.job, "controls", lambda: None)
            return True
        with patch.object(runner, "run", side_effect=run), \
                patch.object(runner, "stage_environment", return_value={}), \
                patch.object(colab_canary, "monitored_process", return_value={"exit_code": 0, "reason": None}) as monitor:
            self.call("run")
        command, env = monitor.call_args.args[:2]
        self.assertIn(fix.ENTRYPOINT, command)
        for module in (fix, previous, video, identity):
            self.assertIn(module.HASH_ENV, env)


if __name__ == "__main__":
    unittest.main()
