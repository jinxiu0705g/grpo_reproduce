import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from llm.records import (CONDITIONS, append, digest, paired_effects, read_json, records,
                         trim_logs, verify_completed, write_json)
from llm.plot import summarize


class TestResults(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def make(self, name="base", n=2):
        path = self.root / (name + "_s0")
        path.mkdir()
        high, red = CONDITIONS[name]
        write_json(path / "config.json", dict(high=high, reduction=red, seed=0, steps=2,
                                               eval_every=2, test_n=n, dev_size=1))
        for step in [1, 2]:
            append(path / "train.jsonl", dict(step=step))
        for step, split in [(0, "test"), (0, "dev"), (2, "dev"), (2, "test")]:
            count = n if split == "test" else 1
            append(path / "eval.jsonl", dict(step=step, split=split, n=count, hits="1"*count, acc=1.0))
        self.seal(path)
        return path

    def seal(self, path):
        write_json(path / "complete.json", {f: digest(path / f) for f in ("config.json", "train.jsonl", "eval.jsonl")})

    def test_invalid_log(self):
        path = self.make()
        verify_completed(path, "base", 0)
        append(path / "train.jsonl", dict(step=2))
        with self.assertRaises(ValueError):
            verify_completed(path, "base", 0)
        self.seal(path)
        with self.assertRaises(ValueError):
            verify_completed(path, "base", 0)

    def test_denominator_and_incomplete_pair(self):
        path = self.make()
        with self.assertRaises(FileNotFoundError):
            summarize(self.root, [0])
        cfg = read_json(path / "config.json")
        write_json(path / "config.json", dict(cfg, test_n=1319))
        self.seal(path)
        with self.assertRaises(ValueError):
            verify_completed(path, "base", 0)

    def test_paired_report(self):
        for key in CONDITIONS:
            self.make(key)
        cfg, runs, effects = summarize(self.root, [0])
        self.assertEqual(cfg["test_n"], 2)
        self.assertEqual(len(runs), 4)
        self.assertIsNone(effects["interaction"]["sample_sd_pp"])
        with self.assertRaises(ValueError):
            summarize(self.root, [0, 0])

    def test_effects_pp(self):
        data = {(k, s): v for s in (0, 1) for k, v in zip(CONDITIONS, [.3, .4, .4, .55])}
        effects = paired_effects(data, [0, 1])
        self.assertAlmostEqual(effects["interaction"]["mean_pp"], 5)
        self.assertAlmostEqual(effects["clip | sequence"]["mean_pp"], 10)

    def test_restore_partial_line(self):
        path = self.make()
        with (path / "train.jsonl").open("a") as f:
            f.write('{"step"')
        trim_logs(path, 1)
        self.assertEqual(records(path / "train.jsonl"), [{"step": 1}])
        self.assertEqual([r["step"] for r in records(path / "eval.jsonl")], [0, 0])
