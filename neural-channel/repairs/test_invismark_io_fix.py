"""Offline regression tests: synthetic fixtures, never benchmark measurements."""

import copy
import errno
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

import neural_invismark_io_fix as fix
import neural_sdxl_identity_fix as identity
import neural_videoseal_download_fix as previous
from test_neural import Fixture, FakeChannel, FakeMetric
from wmbench.io import write_json, sha256
from wmbench_full_payload.storage import EvidenceError
from wmbench_neural import decode, generate, runner, storage


class CarrierTests(Fixture):
    def setUp(self):
        super().setUp()
        self.job["model"] = {**self.model, "id": "invismark"}
        for case in self.cases:
            case["method"] = "invismark"
        write_json(self.root / "invismark/cases.json", self.cases)
        write_json(self.root / "invismark/attack-cases.json", self.cases)
        self.case = self.cases[0]
        self.source = self.bank / self.case["output"]
        self.target = Path(self.job["slot"]) / "tmp/neural-inputs" / (self.case["id"] + ".png")

    def seed_cache(self):
        generate.prepare_geometry(self.job)
        self.assertEqual(sha256(self.target), self.case["carrier_sha256"])

    def test_existing_geometry_cache_survives_source_disappearance(self):
        self.seed_cache()
        self.source.unlink()  # Synthetic fixture only.
        before = self.target.read_bytes()
        self.assertEqual(fix.verified_carrier(self.job, self.case), self.target)
        self.assertEqual(self.target.read_bytes(), before)
        self.assertFalse(self.source.exists())

    def test_absent_cache_copies_exact_bytes_without_changing_source(self):
        original = self.source.read_bytes()
        self.assertEqual(fix.verified_carrier(self.job, self.case), self.target)
        self.assertEqual(self.target.read_bytes(), original)
        self.assertEqual(self.source.read_bytes(), original)

    def test_transient_source_absence_retries_then_succeeds(self):
        original = Path.read_bytes
        calls = []

        def read(path):
            if path == self.source:
                calls.append(path)
                if len(calls) < 3:
                    raise FileNotFoundError(errno.ENOENT, "simulated FUSE absence")
            return original(path)

        with patch.object(Path, "read_bytes", read), patch.object(fix.time, "sleep") as sleep:
            fix.verified_carrier(self.job, self.case)
        self.assertEqual(len(calls), 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])
        self.assertEqual(sha256(self.target), self.case["carrier_sha256"])

    def test_persistent_absence_fails_after_four_reads(self):
        self.source.unlink()
        with patch.object(fix.time, "sleep") as sleep, self.assertRaises(FileNotFoundError):
            fix.verified_carrier(self.job, self.case)
        self.assertEqual(sleep.call_count, 3)
        self.assertFalse(self.target.exists())

    def test_permission_error_is_not_retried(self):
        original = Path.read_bytes

        def read(path):
            if path == self.source:
                raise PermissionError(errno.EACCES, "synthetic denied")
            return original(path)

        with patch.object(Path, "read_bytes", read), patch.object(fix.time, "sleep") as sleep, \
                self.assertRaises(PermissionError):
            fix.verified_carrier(self.job, self.case)
        sleep.assert_not_called()

    def test_corrupt_cache_is_not_replaced_with_valid_source(self):
        self.seed_cache()
        self.target.write_bytes(b"damaged fixture")
        with self.assertRaisesRegex(EvidenceError, "SHA-256 mismatch"):
            fix.verified_carrier(self.job, self.case)
        self.assertEqual(self.target.read_bytes(), b"damaged fixture")
        self.assertEqual(sha256(self.source), self.case["carrier_sha256"])

    def test_corrupt_source_is_not_published_or_retried(self):
        self.source.write_bytes(b"damaged source fixture")
        with patch.object(fix.time, "sleep") as sleep, self.assertRaises(EvidenceError):
            fix.verified_carrier(self.job, self.case)
        self.assertFalse(self.target.exists())
        sleep.assert_not_called()

    def test_deadline_prevents_fallback_source_read(self):
        with self.assertRaises(TimeoutError):
            fix.verified_carrier({**self.job, "deadline": time.time() - 1}, self.case)
        self.assertFalse(self.target.exists())

    def test_paths_and_expected_hash_remain_strict(self):
        for changed in ({"id": "../../escape"}, {"output": "../outside.png"},
                        {"carrier_sha256": "bad"}, {"method": "other"}):
            with self.subTest(changed=changed), self.assertRaises(EvidenceError):
                fix.verified_carrier(self.job, {**self.case, **changed})

    def test_other_methods_delegate_without_any_cache_io(self):
        original = Mock(return_value="delegated")
        with patch.object(fix, "verified_carrier", side_effect=AssertionError("cache used")):
            result = fix.clean_wrapper(original)({**self.job, "model": self.model},
                "adapter", self.case, {"rows": {}})
        self.assertEqual(result, "delegated")
        original.assert_called_once()

    def test_real_clean_logic_uses_cache_and_keeps_blind_metadata(self):
        self.seed_cache()
        before_case = copy.deepcopy(self.case)
        self.source.unlink()
        record = {"rows": {}}
        original_inside = decode.inside
        with patch.object(decode.worker, "measured", side_effect=self.fake_measured) as measured, \
                patch.object(decode.worker, "runtime_info", return_value={"fixture": True}):
            metadata, _ = fix.clean_wrapper(decode.check_clean)(self.job, object(), self.case, record)
        self.assertEqual(measured.call_args.args[1], self.target)
        self.assertEqual(metadata, self.bank / self.case["decoder_metadata"])
        self.assertEqual(self.case, before_case)
        self.assertEqual(record["rows"]["clean"]["image_sha256"], self.case["carrier_sha256"])
        self.assertTrue(record["rows"]["clean"]["exact"])
        self.assertIs(decode.inside, original_inside)

    def test_clean_drift_still_stops_and_restores_path_function(self):
        self.seed_cache()
        row = {**self.case["clean"], "ber": .5, "exact": False}
        original_inside = decode.inside
        with patch.object(decode.worker, "measured", return_value=row), \
                patch.object(decode.worker, "runtime_info", return_value={}), \
                self.assertRaisesRegex(EvidenceError, "Fresh Clean differs"):
            fix.clean_wrapper(decode.check_clean)(self.job, object(), self.case, {"rows": {}})
        self.assertIs(decode.inside, original_inside)

    def test_saved_neural_clean_cannot_be_changed(self):
        self.seed_cache()
        record = {"rows": {"clean": {**self.case["clean"], "ber": .5}}}
        before = copy.deepcopy(record)
        with patch.object(decode.worker, "measured", side_effect=self.fake_measured), \
                patch.object(decode.worker, "runtime_info", return_value={}), \
                self.assertRaisesRegex(EvidenceError, "Saved neural Clean differs"):
            fix.clean_wrapper(decode.check_clean)(self.job, object(), self.case, record)
        self.assertEqual(record, before)

    def test_payload_leak_is_still_rejected(self):
        self.seed_cache()
        write_json(self.bank / self.case["decoder_metadata"], {"payload": [1]})
        with patch.object(decode.worker, "measured") as measured, self.assertRaises(EvidenceError):
            fix.clean_wrapper(decode.check_clean)(self.job, object(), self.case, {"rows": {}})
        measured.assert_not_called()

    def call(self, action, config):
        with patch.dict(os.environ, {fix.HASH_ENV: fix.module_sha256(),
                previous.HASH_ENV: previous.file_sha256(previous.__file__),
                identity.HASH_ENV: identity.module_sha256()}), \
                patch.object(sys, "argv", ["repair", action, "--settings", str(config)]):
            fix.main()

    def test_actual_controls_resume_and_receipt_without_bank_changes(self):
        self.seed_cache()
        self.source.unlink()
        config = self.base / "job.json"
        write_json(config, self.job)
        before_bank = {p.name: sha256(p) for p in self.bank.iterdir()}
        with patch.object(decode, "load", return_value=object()), \
                patch.object(decode.worker, "measured", side_effect=self.fake_measured), \
                patch.object(decode.worker, "runtime_info", return_value={"fixture": True}):
            self.call("controls", config)
            first = {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases}
            self.call("controls", config)
            self.assertEqual(first, {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases})
        self.assertEqual(before_bank, {p.name: sha256(p) for p in self.bank.iterdir()})
        self.assertTrue((self.root / "_repairs" / fix.VERSION / "repair.json").is_file())

    def test_controller_worker_keeps_all_three_guards(self):
        from wmbench import colab_canary
        config = self.base / "controller.json"
        write_json(config, {"output": str(self.root)})
        job = {**self.job, "project": str(self.base / "project")}
        write_json(Path(job["output"]) / "invismark/_meta/prepared.json",
                   {"status": "ready", "python": "fixture-isolated-python"})

        def delegated_run(project, settings):
            runner.invoke(job, "controls", lambda: None)
            return True

        with patch.object(runner, "run", side_effect=delegated_run), \
                patch.object(runner, "stage_environment", return_value={"FIXTURE": "isolated"}), \
                patch.object(colab_canary, "monitored_process", return_value={"exit_code": 0, "reason": None}) as monitor:
            self.call("run", config)
        command, env = monitor.call_args.args[:2]
        self.assertIn(fix.ENTRYPOINT, command)
        self.assertNotIn("wmbench_neural.runner", command)
        self.assertEqual(env[fix.HASH_ENV], fix.module_sha256())
        self.assertEqual(env[previous.HASH_ENV], previous.file_sha256(previous.__file__))
        self.assertEqual(env[identity.HASH_ENV], identity.module_sha256())
        self.assertEqual(env["FIXTURE"], "isolated")

    def test_actual_attack_decode_resume_uses_original_cache_and_keeps_rows(self):
        self.seed_cache()
        config = self.base / "job.json"
        write_json(config, self.job)
        with patch.object(decode, "load", return_value=object()), \
                patch.object(decode.worker, "measured", side_effect=self.fake_measured), \
                patch.object(decode.worker, "runtime_info", return_value={"fixture": True}), \
                patch.object(generate, "NeuralChannel", FakeChannel), \
                patch.object(generate, "PerceptualMetric", FakeMetric):
            self.call("controls", config)
            generate.run(self.job)
            self.source.unlink()  # Simulate the observed failure, after cache preparation.
            self.call("decode", config)
            first = {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases}
            self.call("decode", config)
            self.assertEqual(first, {c["id"]: sha256(storage.result_path(self.root, c)) for c in self.cases})
        self.assertFalse(self.source.exists())
        self.assertEqual(sha256(self.target), self.case["carrier_sha256"])
        record = storage.read_result(storage.result_path(self.root, self.case), self.case)
        self.assertEqual(set(record["rows"]), {"clean", "vae_1", "vae_2"})

    def test_invalid_checksum_stops_before_any_work(self):
        with patch.dict(os.environ, {fix.HASH_ENV: "bad"}), \
                patch.object(sys, "argv", ["repair", "controls", "--settings", "absent.json"]), \
                self.assertRaisesRegex(RuntimeError, "checksum"):
            fix.main()


if __name__ == "__main__":
    unittest.main(verbosity=2)
