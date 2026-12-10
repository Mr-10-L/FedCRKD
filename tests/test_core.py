"""CPU unit tests: python -m unittest discover -s tests -v."""

import unittest

import torch
import torch.nn.functional as F
from torch import nn

from fedcrkd import (cgra_loss, freeze_round_start, mutual_step, natural_nckd,
                     rpkr_loss, rpkr_terms, tckd)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_full_kl_decomposition(self):
        student = torch.randn(12, 6, dtype=torch.float64)
        teacher = torch.randn_like(student)
        labels = torch.randint(0, 6, (12,))
        for tau in (0.5, 1.0, 2.0):
            expected = F.kl_div(F.log_softmax(student / tau, 1),
                                F.softmax(teacher / tau, 1),
                                reduction="none").sum(1) * tau**2
            actual = tckd(student, teacher, labels, tau) + natural_nckd(
                student, teacher, labels, tau
            )
            torch.testing.assert_close(actual, expected)

    def test_three_states_and_unchanged_target_term(self):
        teacher = torch.tensor([[4., 2., 1., 0.], [2., 4., 1., 0.],
                                [1., 4., 3., 0.]], dtype=torch.float64)
        student = torch.randn_like(teacher)
        labels = torch.zeros(3, dtype=torch.long)
        target, selected, ranks = rpkr_terms(student, teacher, labels)
        self.assertEqual(ranks.tolist(), [1, 2, 3])
        torch.testing.assert_close(target, tckd(student, teacher, labels))
        torch.testing.assert_close(selected[0], natural_nckd(student, teacher, labels)[0])
        retained = torch.tensor([2, 3])
        mass = F.softmax(teacher[1], 0)[retained].sum()
        expected = mass * F.kl_div(F.log_softmax(student[1, retained], 0),
                                   F.softmax(teacher[1, retained], 0),
                                   reduction="sum")
        torch.testing.assert_close(selected[1], expected)
        self.assertEqual(selected[2].item(), 0.)

    def test_teacher_gradients_are_detached(self):
        labels = torch.tensor([0, 1, 2])
        private = torch.randn(3, 4, requires_grad=True)
        global_logits = torch.randn(3, 4, requires_grad=True)
        frozen = torch.randn(3, 4, requires_grad=True)
        rpkr_loss(private, global_logits, labels)["loss"].backward()
        self.assertIsNotNone(private.grad)
        self.assertIsNone(global_logits.grad)
        private.grad = None
        cgra_loss(global_logits, private, frozen, labels)["loss"].backward()
        self.assertIsNone(private.grad)
        self.assertIsNone(frozen.grad)
        self.assertIsNotNone(global_logits.grad)

    def test_ties_binary_and_extreme_logits(self):
        labels = torch.zeros(2, dtype=torch.long)
        for teacher in (torch.zeros(2, 2), torch.tensor([[0., 100.], [100., 0.]])):
            student = torch.randn(2, 2, requires_grad=True)
            terms = rpkr_loss(student, teacher, labels)
            self.assertTrue(torch.isfinite(terms["loss"]).item())
            terms["loss"].backward()
            self.assertTrue(torch.isfinite(student.grad).all().item())
        self.assertEqual(rpkr_terms(torch.zeros(2, 2), torch.zeros(2, 2), labels)[2].tolist(), [2, 2])

    def test_snapshot_stays_fixed(self):
        private = nn.Linear(5, 4)
        local_global = nn.Linear(5, 4)
        frozen = freeze_round_start(local_global)
        before = {k: v.clone() for k, v in frozen.state_dict().items()}
        optim_p = torch.optim.SGD(private.parameters(), lr=0.01)
        optim_g = torch.optim.SGD(local_global.parameters(), lr=0.01)
        metrics = mutual_step(private, local_global, frozen, optim_p, optim_g,
                              torch.randn(8, 5), torch.randint(0, 4, (8,)))
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        for key, value in frozen.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))

    def test_cgra_objective_matches_parts(self):
        logits = [torch.randn(7, 5, dtype=torch.float64) for _ in range(3)]
        labels = torch.randint(0, 5, (7,))
        result = cgra_loss(*logits, labels)
        expected = 0.5 * result["ce"] + 0.5 * (result["full_kd"] + 0.1 * result["anchor_nckd"])
        torch.testing.assert_close(result["loss"], expected)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            rpkr_loss(torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(3))
        with self.assertRaises(ValueError):
            rpkr_loss(torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(3, dtype=torch.long), temperature=0)


if __name__ == "__main__":
    unittest.main()
