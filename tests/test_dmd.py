"""Small CPU checks of the V13 training objective and evaluation isolation."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from rvr.evaluation.eval_dmd import fresh_view, summary
from rvr.training.train_dmd import direction, flow_sample, surrogate, fit_auxiliary, score_update, step


class ToyRenderer(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix = nn.Linear(1, 1)
        block = nn.Module()
        block.ffn = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1))
        self.blocks = nn.ModuleList([block])
        self.head = nn.Module()
        self.head.head = nn.Linear(1, 1)


class DMDTests(unittest.TestCase):
    def test_flow_target_recovers_clean_and_is_detached(self):
        x = torch.ones(2, 3, requires_grad=True)
        eps = torch.full_like(x, -.25)
        z, v = flow_sample(x, eps, 5/6)
        self.assertFalse(z.requires_grad or v.requires_grad)
        torch.testing.assert_close(z - v*(5/6), x)
        for t in (0, 1, -1, float('nan')):
            with self.assertRaises(ValueError):
                flow_sample(x, eps, t)

    def test_normalize_per_sample(self):
        x = torch.tensor([[0., 2.], [20., 0.]])
        teacher = torch.zeros_like(x)
        auxiliary = torch.ones_like(x)
        expected = torch.tensor([[1., 1.], [.1, .1]])
        torch.testing.assert_close(direction(x, teacher, auxiliary), expected)
        self.assertTrue(torch.isfinite(direction(x, x, x)).all())

    def test_gradient_sign_and_detach(self):
        x = nn.Parameter(torch.tensor([[1., 1.]]))
        teacher = nn.Parameter(torch.tensor([[0., 2.]]))
        fake = nn.Parameter(x.detach().clone())
        g = direction(x, teacher, fake)
        self.assertFalse(g.requires_grad)
        loss = surrogate(x, g)
        loss.backward()
        torch.testing.assert_close(x.grad, torch.tensor([[1., -1.]]))
        self.assertIsNone(teacher.grad)
        self.assertIsNone(fake.grad)
        self.assertLess(((x - .1*x.grad) - teacher).square().sum(),
                        (x - teacher).square().sum())

    def test_detached_surrogate_and_zero_direction(self):
        x = torch.randn(1, 2, requires_grad=True)
        update = torch.zeros_like(x, requires_grad=True)
        surrogate(x, update).backward()
        self.assertFalse(x.grad.any())
        self.assertIsNone(update.grad)
        with self.assertRaises(ValueError):
            surrogate(x, x[:, :1])

    def test_auxiliary_learns_without_backpropagating_into_student(self):
        # One token. A zero clean teacher makes the ideal velocity
        # residual -student/sigma, independent of which noise was drawn.
        def null_teacher(teacher, pair, history, noisy, sigma):
            return torch.zeros_like(noisy), torch.ones(1, 1)
        sample = nn.Parameter(torch.ones(1,16,1,2,2))
        history = nn.Parameter(torch.ones_like(sample))
        aux = nn.Linear(1,64,bias=False)
        nn.init.zeros_(aux.weight)
        opt = torch.optim.SGD(aux.parameters(), lr=1.)
        rng = torch.Generator().manual_seed(41)
        with patch('rvr.training.train_dmd.denoise', null_teacher):
            zero, _, _ = score_update(None, aux, {}, history, sample, .75, rng)
            self.assertFalse(zero.any())
            fit_auxiliary(None, aux, opt, {}, history, sample, .75, rng)
            self.assertIsNone(sample.grad)
            self.assertIsNone(history.grad)
            before = aux.weight.detach().clone()
            g, base, learned = score_update(None, aux, {}, history, sample, .75, rng)
            self.assertLess(learned, base)
            self.assertTrue((g > 0).all())
            self.assertFalse(g.requires_grad)
            torch.testing.assert_close(aux.weight, before)

    def test_reject_nonfinite_updates(self):
        model = nn.Linear(1,1)
        opt = torch.optim.SGD(model.parameters(), lr=1.)
        with self.assertRaises(FloatingPointError):
            step(model, opt, torch.tensor(float('nan')))

    def test_merged_adapter_never_writes_to_shared_base(self):
        base = ToyRenderer().eval().requires_grad_(False)
        with patch('rvr.evaluation.eval_dmd.Renderer', ToyRenderer):
            arm = fresh_view(base)
        self.assertEqual(arm.prefix.weight.data_ptr(), base.prefix.weight.data_ptr())
        for a,b in ((arm.head.head,base.head.head), (arm.blocks[-1].ffn[2],base.blocks[-1].ffn[2])):
            for k in ('weight','bias'):
                self.assertNotEqual(getattr(a,k).data_ptr(), getattr(b,k).data_ptr())

    def test_summary_does_not_treat_missing_scores_as_zero(self):
        result = summary([dict(mae=1., lpips=None),dict(mae=3., lpips=None)])
        self.assertEqual(result, dict(mae=2.))


if __name__ == '__main__':
    unittest.main()
