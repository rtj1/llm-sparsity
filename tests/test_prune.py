"""Tests for pruning functions."""

import pytest
import torch
import torch.nn as nn
import sys
sys.path.insert(0, '..')

from src.prune import (
    compute_sparsity,
    magnitude_prune,
    magnitude_prune_unstructured,
    structured_prune_neurons,
    semi_structured_prune_2_4,
    iterative_magnitude_prune,
    PrunedLinear,
    wanda_prune,
    compute_model_sparsity,
)


class TestComputeSparsity:
    def test_all_zeros(self):
        tensor = torch.zeros(10, 10)
        assert compute_sparsity(tensor) == 1.0

    def test_no_zeros(self):
        tensor = torch.ones(10, 10)
        assert compute_sparsity(tensor) == 0.0

    def test_half_sparse(self):
        tensor = torch.tensor([0.0, 1.0, 0.0, 1.0])
        assert compute_sparsity(tensor) == 0.5


class TestMagnitudePrune:
    def test_zero_sparsity(self):
        tensor = torch.randn(10, 10)
        pruned, mask = magnitude_prune(tensor, 0.0)
        assert torch.allclose(pruned, tensor)
        assert mask.sum() == mask.numel()

    def test_full_sparsity(self):
        tensor = torch.randn(10, 10)
        pruned, mask = magnitude_prune(tensor, 1.0)
        assert pruned.sum() == 0
        assert mask.sum() == 0

    def test_half_sparsity(self):
        tensor = torch.randn(100, 100)
        pruned, mask = magnitude_prune(tensor, 0.5)
        actual_sparsity = compute_sparsity(pruned)
        assert 0.45 <= actual_sparsity <= 0.55  # Allow some tolerance

    def test_prunes_smallest_magnitude(self):
        tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
        pruned, mask = magnitude_prune(tensor, 0.5)
        # Should keep 3.0 and 4.0 (largest magnitude)
        assert pruned[2] == 3.0
        assert pruned[3] == 4.0
        assert pruned[0] == 0.0
        assert pruned[1] == 0.0


class TestMagnitudePruneUnstructured:
    def test_model_pruning(self):
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        )
        pruned_model = magnitude_prune_unstructured(model, 0.5)

        # Check that masks were registered
        for name, module in pruned_model.named_modules():
            if isinstance(module, nn.Linear):
                assert hasattr(module, 'weight_mask')

    def test_original_unchanged(self):
        model = nn.Linear(10, 10)
        original_weight = model.weight.data.clone()
        pruned_model = magnitude_prune_unstructured(model, 0.5)

        # Original should be unchanged
        assert torch.allclose(model.weight.data, original_weight)


class TestStructuredPruneNeurons:
    def test_output_size_reduction(self):
        linear = nn.Linear(10, 100)
        pruned, kept_indices = structured_prune_neurons(linear, 0.5)
        assert pruned.out_features == 50

    def test_keeps_important_neurons(self):
        # Create linear where first neuron has much larger weights
        linear = nn.Linear(10, 4, bias=False)
        linear.weight.data = torch.tensor([
            [10.0] * 10,  # Very important
            [0.1] * 10,   # Not important
            [0.1] * 10,   # Not important
            [5.0] * 10,   # Important
        ])
        pruned, kept_indices = structured_prune_neurons(linear, 0.5)
        assert 0 in kept_indices  # Largest weights
        assert 3 in kept_indices  # Second largest


class TestSemiStructured24:
    def test_exact_50_percent_sparsity(self):
        tensor = torch.randn(16, 16)
        pruned, mask = semi_structured_prune_2_4(tensor)
        sparsity = compute_sparsity(pruned)
        assert 0.49 <= sparsity <= 0.51

    def test_keeps_largest_two_per_four(self):
        tensor = torch.tensor([1.0, 4.0, 2.0, 3.0])  # Groups of 4
        pruned, mask = semi_structured_prune_2_4(tensor)
        # Should keep 4.0 and 3.0
        assert pruned[1] == 4.0
        assert pruned[3] == 3.0
        assert pruned[0] == 0.0
        assert pruned[2] == 0.0


class TestIterativePrune:
    def test_reaches_target_sparsity(self):
        model = nn.Linear(100, 100)
        pruned_model = iterative_magnitude_prune(model, target_sparsity=0.8, num_steps=5)
        stats = compute_model_sparsity(pruned_model)
        assert 0.75 <= stats['total'] <= 0.85

    def test_callback_called(self):
        model = nn.Linear(10, 10)
        call_count = [0]

        def callback(m, s):
            call_count[0] += 1

        iterative_magnitude_prune(model, 0.5, num_steps=10, callback=callback)
        assert call_count[0] == 10


class TestPrunedLinear:
    def test_from_linear(self):
        linear = nn.Linear(10, 20)
        pruned = PrunedLinear.from_linear(linear, sparsity=0.5)
        assert pruned.in_features == 10
        assert pruned.out_features == 20

    def test_forward_applies_mask(self):
        torch.manual_seed(42)
        linear = nn.Linear(10, 10, bias=False)
        # Use varying weights so pruning has clear targets
        linear.weight.data = torch.randn(10, 10)
        pruned = PrunedLinear.from_linear(linear, sparsity=0.5)

        x = torch.ones(1, 10)
        out_sparse = pruned(x)
        out_dense = nn.functional.linear(x, linear.weight.data)
        # Sparse output magnitude should be less due to masked weights
        assert out_sparse.abs().sum() < out_dense.abs().sum()

    def test_update_mask(self):
        pruned = PrunedLinear(10, 10, sparsity=0.0)
        assert compute_sparsity(pruned.weight_mask) == 0.0

        pruned.update_mask(sparsity=0.5)
        sparsity = compute_sparsity(pruned.weight_mask)
        assert 0.45 <= sparsity <= 0.55


class TestWandaPrune:
    def test_uses_activation_info(self):
        linear = nn.Linear(4, 2, bias=False)
        linear.weight.data = torch.ones(2, 4)

        # High activations for first two features
        activations = torch.tensor([[[10.0, 10.0, 0.1, 0.1]]])

        pruned, mask = wanda_prune(linear, activations, sparsity=0.5)

        # Should keep weights connected to high-activation features
        # First two columns should have more 1s in mask
        assert mask[:, :2].sum() > mask[:, 2:].sum()


class TestComputeModelSparsity:
    def test_returns_per_layer_stats(self):
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.Linear(20, 10),
        )
        # Prune first layer only
        model[0].weight.data[:10] = 0

        stats = compute_model_sparsity(model)
        assert '0' in stats or len([k for k in stats.keys() if k != 'total']) == 2
        assert 'total' in stats


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
