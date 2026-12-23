import math
import unittest

import torch

from experiment import train
from objective import Config, advantage, objective


class ObjectiveTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.full((1, 2, 3), -1., dtype=torch.double)
        self.mask = torch.tensor([[[True, False, False], [True, True, True]]])
        self.r = torch.tensor([[0., 1.]])

    def test_prompt_isolation(self):
        r = torch.tensor([[0., 1.], [101., 100.], [4., 4.]], requires_grad=True)
        self.assertEqual(advantage(r).tolist(), [[-1., 1.], [1., -1.], [0., 0.]])
        self.assertFalse(advantage(r).requires_grad)

    def test_masked_padding_never_contributes(self):
        x = self.x.masked_fill(~self.mask, -torch.inf).requires_grad_()
        loss = objective(x, x, x, self.r, self.mask)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(x.grad[~self.mask].abs().sum().item(), 0.)

    def test_reduction_changes_weight(self):
        x = self.x
        self.assertEqual(objective(x, x, x, self.r, self.mask, Config(reduction="token")), -.5)

    def test_kl_direction(self):
        x = self.x
        ref = x - math.log(2)
        loss = objective(x, x, ref, self.r, self.mask, Config(beta=1))
        self.assertAlmostEqual(loss.item(), .5 + math.log(2) - 1)

    def test_clip_higher(self):
        for high, expected in ((.20, 0.), (.28, -.62)):
            x = (self.x + math.log(1.24)).requires_grad_()
            objective(x, self.x, self.x, self.r, self.mask, Config(high=high, beta=0)).backward()
            self.assertAlmostEqual(x.grad[0, 1].sum().item(), expected)

    def test_lower_clip_for_negative_advantage(self):
        x = (self.x + math.log(.7)).requires_grad_()
        objective(x, self.x, self.x, self.r, self.mask, Config(beta=0)).backward()
        self.assertEqual(x.grad[0, 0].sum().item(), 0.)

    def test_frozen_inputs(self):
        old, ref, x = (self.x.clone().requires_grad_() for _ in range(3))
        objective(x, old, ref, self.r, self.mask).backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertIsNotNone(x.grad)

    def test_empty_completions_fail(self):
        with self.assertRaises(ValueError):
            objective(self.x, self.x, self.x, self.r, ~self.mask)

    def test_seeded_learning(self):
        a = train(Config(), 7, rounds=6)
        self.assertEqual(a, train(Config(), 7, rounds=6))
        self.assertGreater(a[-1], a[0])


if __name__ == "__main__":
    unittest.main()
