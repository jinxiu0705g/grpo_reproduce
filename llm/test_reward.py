import unittest
from fractions import Fraction

from llm.reward import gold_answer, last_boxed, reward, to_number


class RewardTest(unittest.TestCase):
    def test_last_boxed_handles_nesting_and_multiple(self):
        self.assertEqual(last_boxed(r"\boxed{1} then \boxed{\frac{3}{4}}"), r"\frac{3}{4}")
        self.assertIsNone(last_boxed(r"\boxed{12"))
        self.assertIsNone(last_boxed("no answer"))

    def test_number_normalisation(self):
        self.assertEqual(to_number("1,234"), 1234)
        self.assertEqual(to_number(r"\$18.00"), 18)
        self.assertEqual(to_number(r"\frac{3}{4}"), Fraction(3, 4))
        self.assertEqual(to_number(r"75\%"), 75)
        self.assertEqual(to_number(r"42 \text{ apples}"), 42)
        self.assertIsNone(to_number("3 or 4"))

    def test_invalid_number_and_trailing_claims(self):
        for invalid in [r"\sqrt{49}", "1,2", "1/0", r"\frac{1}{0}", "42 or none",
                        "10+5", "5!", "1,0000", "12e2", "3.4.5", r"\boxed{7}"]:
            with self.subTest(invalid=invalid):
                self.assertIsNone(to_number(invalid))
        self.assertEqual(to_number(".5"), Fraction(1, 2))
        self.assertEqual(reward(r"\boxed{.5}", 5), 0.0)
        self.assertEqual(reward(r"\boxed{42} Actually 43", 42), 0.0)
        self.assertEqual(reward(r"\boxed{\sqrt{49}}", 49), 0.0)
        self.assertEqual(reward(r"\boxed{1,2}", 12), 0.0)
        self.assertEqual(reward(r"\boxed garbage {12}", 12), 0.0)
        self.assertEqual(reward(r"\[\boxed{1,234}\].", 1234), 1.0)
        self.assertEqual(reward(r"$\boxed{-\frac{3}{4}}$.", Fraction(-3, 4)), 1)
        with self.assertRaises(ValueError):
            gold_answer("72")

    def test_reward_against_gold(self):
        gold = gold_answer("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72")
        self.assertEqual(reward(r"So the total is \boxed{72}.", gold), 1.0)
        self.assertEqual(reward(r"\boxed{72.0}", gold), 1.0)
        self.assertEqual(reward(r"\boxed{71}", gold), 0.0)
        self.assertEqual(reward("The answer is 72.", gold), 0.0)  # format is part of the task


if __name__ == "__main__":
    unittest.main()
