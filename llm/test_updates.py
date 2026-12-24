import unittest

import torch

from llm.updates import clipped_update


class UpdateTests(unittest.TestCase):
    def test_large_finite_gradient(self):
        model = torch.nn.Linear(1, 1, bias=False)
        before = model.weight.detach().clone()
        model.weight.grad = torch.full_like(before, 500_000.)
        norm = clipped_update(model, torch.optim.SGD(model.parameters(), lr=0.1))
        self.assertEqual(norm, 500_000.)
        torch.testing.assert_close(before - model.weight, torch.full_like(before, 0.1))

    def test_nonfinite_does_not_step(self):
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value):
                model = torch.nn.Linear(1, 1, bias=False)
                opt = torch.optim.AdamW(model.parameters())
                before = model.weight.detach().clone()
                model.weight.grad = torch.full_like(before, value)
                with self.assertRaises(RuntimeError):
                    clipped_update(model, opt)
                self.assertFalse(opt.state)
                torch.testing.assert_close(before, model.weight)
