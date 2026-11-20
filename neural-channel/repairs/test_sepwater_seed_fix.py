"""CPU tests with fake subprocesses; no synthetic benchmark measurements."""
import json
from pathlib import Path
import tempfile
import unittest

import sepwater_seed_fix as fix


class PackageTests(unittest.TestCase):
    def test_pip_only(self):
        self.assertEqual(fix.pip_only(["pip==26.2.1", "torch==2.0.1"],
                                     ["pip==26.3", "torch==2.0.1"]), ["pip"])

    def test_missing_pip(self):
        self.assertEqual(fix.pip_only(["pip==26.2.1"], []), ["pip"])

    def test_forbidden_changes(self):
        for actual in (["pip==26.3", "torch==2.1"], ["pip==26.3"],
                       ["pip==26.3", "torch==2.0.1", "extra==1"]):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                fix.pip_only(["pip==26.2.1", "torch==2.0.1"], actual)

    def test_bad_snapshot(self):
        for lines in (["a==1", "A==1"], ["torch @ file:///x"], ["not-a-pin"]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                fix.packages(lines)

    def test_wrong_historical_pip(self):
        with self.assertRaises(ValueError):
            fix.pip_only(["pip==26.3"], ["pip==26.3"])


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project, self.output, self.scratch = [self.root / n for n in ("release", "results", "scratch")]
        self.meta = self.output / "_runtime/_author/_meta/sepwater"
        self.meta.mkdir(parents=True)
        self.expected = ["pip==26.2.1", "torch==2.0.1"]
        (self.meta / "installed_packages.json").write_text(json.dumps(self.expected), encoding="utf-8")
        self.lock = self.meta / "requirements.lock"
        self.lock.write_bytes(b"torch==2.0.1\n")
        self.shipped = self.project / "production/authors/locks/sepwater.txt"
        self.shipped.parent.mkdir(parents=True)
        self.shipped.write_bytes(self.lock.read_bytes())
        self.python = self.scratch / "slots/sepwater/environments/sepwater/bin/python"
        self.original = {p: p.read_bytes() for p in self.meta.iterdir()}
        self.calls = []
        self.actual = ["pip==26.3", "torch==2.0.1"]
        self.version = "3.10.18"
        self.fail_install = False
        self.ignore_install = False

    def command(self, args, **kwargs):
        self.calls.append(args)
        if "venv" in args:
            self.python.parent.mkdir(parents=True)
            self.python.touch()
        if "install" in args:
            if self.fail_install:
                raise RuntimeError("simulated download failure")
            if not self.ignore_install:
                self.actual = [x for x in self.actual if not x.startswith("pip==")] + ["pip==26.2.1"]

    def capture(self, args, **kwargs):
        return self.version if "-c" in args else "\n".join(self.actual)

    def restore(self):
        return fix.restore(self.project, self.output, self.scratch, "uv", self.command, self.capture)

    def assert_preserved(self):
        self.assertTrue(all(p.read_bytes() == b for p, b in self.original.items()))

    def test_new_environment_success(self):
        receipt = self.restore()
        self.assertEqual(json.loads(receipt.read_text())["after"], self.expected)
        self.assertTrue(any("venv" in c for c in self.calls))
        self.assert_preserved()

    def test_existing_environment_and_repeat(self):
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.restore()
        self.calls.clear()
        self.restore()
        self.assertFalse(any("install" in c or "venv" in c for c in self.calls))
        self.assert_preserved()

    def test_nonpip_mismatch_refused(self):
        self.actual.append("extra==1")
        with self.assertRaisesRegex(ValueError, "Non-pip"):
            self.restore()
        self.assertFalse(any("install" in c for c in self.calls))
        self.assert_preserved()

    def test_changed_lock_refused_before_mutation(self):
        self.shipped.write_bytes(b"torch==2.1\n")
        with self.assertRaisesRegex(ValueError, "lock differs"):
            self.restore()
        self.assertEqual(self.calls, [])
        self.assert_preserved()

    def test_python_mismatch(self):
        self.version = "3.10.19"
        with self.assertRaisesRegex(ValueError, "Python"):
            self.restore()
        self.assertFalse(any("sync" in c for c in self.calls))

    def test_failed_install_preserves_evidence(self):
        self.fail_install = True
        with self.assertRaisesRegex(RuntimeError, "download failure"):
            self.restore()
        self.assert_preserved()

    def test_failed_readback(self):
        self.ignore_install = True
        with self.assertRaisesRegex(ValueError, "readback"):
            self.restore()
        self.assert_preserved()


if __name__ == "__main__":
    unittest.main()
