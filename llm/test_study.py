import unittest

from llm.study import ROOT, condition_rows, contrast_rows, load, spike_rows, table


class PublishedStudyTests(unittest.TestCase):
    def test_records_and_published_tables(self):
        cfg, runs = load()
        self.assertEqual(len(runs), 12)
        for name, fn in [("conditions", condition_rows), ("contrasts", contrast_rows), ("spikes", spike_rows)]:
            self.assertEqual(table(fn(runs)), (ROOT / f"{name}.csv").read_text(encoding="utf8"))
        for row in contrast_rows(runs):
            if row["contrast"] == "token_1.20":
                s = row["seed"]
                def correct(name):
                    return runs[name, s][1][-1]["hits"].count("1")
                self.assertEqual(row["gained"] - row["lost"], correct("token") - correct("base"))
                self.assertAlmostEqual(row["delta_pp"], 100*(correct("token") - correct("base"))/cfg["test_n"])
