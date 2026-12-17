import math
import unittest

import torch

from train import combined_objective, assert_lambda0_gradient_equivalence


class CombinedObjectiveTests(unittest.TestCase):
    def test_lambda_zero_matches_adapted_gradient(self):
        x = torch.tensor([2.0], requires_grad=True)
        adapted = (x - 3).square().sum()
        before = (x + 4).square().sum()
        expected = torch.autograd.grad(adapted, (x,), retain_graph=True)[0]
        actual = torch.autograd.grad(combined_objective(adapted, before, 0), (x,))[0]
        self.assertTrue(torch.equal(expected, actual))

    def test_weighted_gradient_matches_direct_sum(self):
        x = torch.tensor([2.0], requires_grad=True)
        adapted = (x - 3).square().sum()
        before = (x + 4).square().sum()
        expected = torch.autograd.grad(adapted + .5 * before, (x,), retain_graph=True)[0]
        actual = torch.autograd.grad(combined_objective(adapted, before, .5), (x,))[0]
        self.assertTrue(torch.equal(expected, actual))

    def test_rejects_invalid_weight(self):
        x = torch.tensor([1.0], requires_grad=True)
        with self.assertRaises(ValueError):
            combined_objective(x.sum(), x.sum(), -1)
        with self.assertRaises(ValueError):
            combined_objective(x.sum(), x.sum(), math.inf)

    def test_real_runner_lambda0_gradients_match_direct_after(self):
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.7]))

            def _head_input(self, support):
                return support['x']

            def forward(self, batch):
                return batch['x'] * self.weight

        class FakeEvaluator:
            @staticmethod
            def adapted_head(model, features, support, create_graph):
                return {'weight': model.weight}, {}

            @staticmethod
            def query_objective(model, head, query):
                prediction = query['x'] * head['weight']
                return torch.nn.functional.smooth_l1_loss(prediction, query['label'])

        model = FakeModel()
        episodes = []
        for offset in range(4):
            support = {'x': torch.tensor([[1.0], [2.0]]), 'label': torch.tensor([[1.5], [2.5]])}
            query = {'x': torch.tensor([[3.0], [4.0]]), 'label': torch.tensor([[2.0], [3.0]])}
            episodes.append((support, query))
        assert_lambda0_gradient_equivalence(model, episodes, FakeEvaluator())

    def test_before_loss_does_not_mutate_input(self):
        x = torch.tensor([2.0], requires_grad=True)
        before = (x + 4).square().sum()
        original = x.detach().clone()
        combined_objective(x.sum(), before, 1.)
        self.assertTrue(torch.equal(x.detach(), original))


if __name__ == '__main__':
    unittest.main()
