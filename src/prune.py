"""
Pruning algorithms for LLM weight sparsification.

Implements:
- Magnitude pruning (unstructured)
- Structured pruning (neuron/head level)
- Semi-structured 2:4 sparsity (NVIDIA Ampere+)
- Iterative magnitude pruning with fine-tuning
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Dict
import copy


def compute_sparsity(tensor: torch.Tensor) -> float:
    """Compute sparsity ratio (fraction of zeros)."""
    return (tensor == 0).float().mean().item()


def magnitude_prune(
    tensor: torch.Tensor,
    sparsity: float,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Prune tensor by magnitude (unstructured).

    Args:
        tensor: Weight tensor to prune
        sparsity: Target sparsity (0.0 to 1.0)
        mask: Optional existing mask to combine with

    Returns:
        Pruned tensor and binary mask
    """
    if sparsity <= 0:
        mask = torch.ones_like(tensor)
        return tensor, mask
    if sparsity >= 1:
        mask = torch.zeros_like(tensor)
        return torch.zeros_like(tensor), mask

    # Compute threshold for target sparsity
    abs_weights = tensor.abs()
    if mask is not None:
        # Only consider non-masked weights
        abs_weights = abs_weights * mask

    k = int((1 - sparsity) * tensor.numel())
    if k == 0:
        return torch.zeros_like(tensor), torch.zeros_like(tensor)

    threshold = torch.topk(abs_weights.flatten(), k, largest=True)[0].min()

    # Create mask: 1 where weight >= threshold
    new_mask = (abs_weights >= threshold).float()

    if mask is not None:
        new_mask = new_mask * mask

    pruned = tensor * new_mask
    return pruned, new_mask


def magnitude_prune_unstructured(
    model: nn.Module,
    sparsity: float,
    module_types: Tuple = (nn.Linear,),
) -> nn.Module:
    """
    Apply unstructured magnitude pruning to model.

    Args:
        model: PyTorch model
        sparsity: Target sparsity ratio
        module_types: Module types to prune

    Returns:
        Pruned model (modified in-place)
    """
    model = copy.deepcopy(model)

    for name, module in model.named_modules():
        if isinstance(module, module_types):
            if hasattr(module, 'weight') and module.weight is not None:
                pruned_weight, mask = magnitude_prune(module.weight.data, sparsity)
                module.weight.data = pruned_weight
                # Store mask for potential fine-tuning
                module.register_buffer('weight_mask', mask)

    return model


def structured_prune_neurons(
    linear: nn.Linear,
    sparsity: float,
    importance_metric: str = "l2",
) -> Tuple[nn.Linear, torch.Tensor]:
    """
    Structured pruning: remove entire neurons (output features).

    Args:
        linear: Linear layer to prune
        sparsity: Fraction of neurons to remove
        importance_metric: "l1", "l2", or "linf" norm

    Returns:
        Pruned linear layer and indices of kept neurons
    """
    weight = linear.weight.data
    out_features, in_features = weight.shape

    # Compute importance per output neuron
    if importance_metric == "l1":
        importance = weight.abs().sum(dim=1)
    elif importance_metric == "l2":
        importance = weight.pow(2).sum(dim=1).sqrt()
    elif importance_metric == "linf":
        importance = weight.abs().max(dim=1)[0]
    else:
        raise ValueError(f"Unknown metric: {importance_metric}")

    # Keep top (1-sparsity) neurons
    k = max(1, int((1 - sparsity) * out_features))
    _, keep_indices = torch.topk(importance, k, largest=True)
    keep_indices = keep_indices.sort()[0]

    # Create pruned layer
    new_linear = nn.Linear(in_features, k, bias=linear.bias is not None)
    new_linear.weight.data = weight[keep_indices]
    if linear.bias is not None:
        new_linear.bias.data = linear.bias.data[keep_indices]

    return new_linear, keep_indices


def semi_structured_prune_2_4(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply 2:4 semi-structured sparsity pattern.

    For every 4 consecutive elements, keeps the 2 largest by magnitude.
    This pattern is accelerated by NVIDIA Ampere+ Tensor Cores.

    Args:
        tensor: Weight tensor (must have even dimensions for 4-element groups)

    Returns:
        Pruned tensor and mask
    """
    original_shape = tensor.shape

    # Flatten and pad to multiple of 4
    flat = tensor.flatten()
    pad_size = (4 - flat.numel() % 4) % 4
    if pad_size > 0:
        flat = torch.cat([flat, torch.zeros(pad_size, device=flat.device)])

    # Reshape to groups of 4
    grouped = flat.view(-1, 4)

    # Find top 2 indices in each group
    abs_vals = grouped.abs()
    _, top2_idx = abs_vals.topk(2, dim=1, largest=True)

    # Create mask
    mask = torch.zeros_like(grouped)
    mask.scatter_(1, top2_idx, 1.0)

    # Apply mask
    pruned = grouped * mask

    # Reshape back
    pruned = pruned.flatten()[:tensor.numel()].view(original_shape)
    mask = mask.flatten()[:tensor.numel()].view(original_shape)

    return pruned, mask


def semi_structured_prune_model(
    model: nn.Module,
    module_types: Tuple = (nn.Linear,),
) -> nn.Module:
    """
    Apply 2:4 semi-structured sparsity to model.

    Args:
        model: PyTorch model
        module_types: Module types to apply sparsity

    Returns:
        Model with 2:4 sparsity (50% sparse)
    """
    model = copy.deepcopy(model)

    for name, module in model.named_modules():
        if isinstance(module, module_types):
            if hasattr(module, 'weight') and module.weight is not None:
                pruned_weight, mask = semi_structured_prune_2_4(module.weight.data)
                module.weight.data = pruned_weight
                module.register_buffer('weight_mask', mask)

    return model


def iterative_magnitude_prune(
    model: nn.Module,
    target_sparsity: float,
    num_steps: int = 10,
    callback=None,
) -> nn.Module:
    """
    Iterative/gradual magnitude pruning.

    Increases sparsity gradually over multiple steps, allowing
    the model to adapt between pruning steps.

    Args:
        model: PyTorch model
        target_sparsity: Final target sparsity
        num_steps: Number of pruning steps
        callback: Optional function called after each step with (model, current_sparsity)

    Returns:
        Pruned model
    """
    model = copy.deepcopy(model)

    # Cubic sparsity schedule (slower start, faster end)
    def sparsity_schedule(step: int) -> float:
        progress = step / num_steps
        return target_sparsity * (progress ** 3)

    for step in range(1, num_steps + 1):
        current_sparsity = sparsity_schedule(step)

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                if hasattr(module, 'weight') and module.weight is not None:
                    existing_mask = getattr(module, 'weight_mask', None)
                    pruned_weight, mask = magnitude_prune(
                        module.weight.data,
                        current_sparsity,
                        mask=existing_mask,
                    )
                    module.weight.data = pruned_weight
                    module.register_buffer('weight_mask', mask)

        if callback is not None:
            callback(model, current_sparsity)

    return model


class PrunedLinear(nn.Module):
    """Linear layer with persistent sparse mask for training."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        sparsity: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        self.register_buffer('weight_mask', torch.ones(out_features, in_features))
        self.sparsity = sparsity

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def update_mask(self, sparsity: Optional[float] = None):
        """Update pruning mask based on current weight magnitudes."""
        if sparsity is not None:
            self.sparsity = sparsity
        _, self.weight_mask = magnitude_prune(self.weight.data, self.sparsity)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply mask during forward pass
        masked_weight = self.weight * self.weight_mask
        return nn.functional.linear(x, masked_weight, self.bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear, sparsity: float = 0.0) -> "PrunedLinear":
        """Create PrunedLinear from existing Linear layer."""
        pruned = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            sparsity=sparsity,
        )
        pruned.weight.data = linear.weight.data.clone()
        if linear.bias is not None:
            pruned.bias.data = linear.bias.data.clone()
        pruned.update_mask()
        return pruned


def wanda_prune(
    linear: nn.Linear,
    activations: torch.Tensor,
    sparsity: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    WANDA: Pruning by Weights and Activations.

    Prunes weights with smallest |w| * ||x||_2 product, where
    x is the input activation for that weight's input feature.

    Args:
        linear: Linear layer to prune
        activations: Sample input activations [batch, seq, in_features]
        sparsity: Target sparsity

    Returns:
        Pruned weight tensor and mask
    """
    weight = linear.weight.data  # [out_features, in_features]

    # Compute activation norms per input feature
    # activations: [batch, seq, in_features] -> [in_features]
    act_norms = activations.reshape(-1, activations.shape[-1]).pow(2).mean(0).sqrt()

    # Importance = |weight| * activation_norm
    importance = weight.abs() * act_norms.unsqueeze(0)

    # Prune by importance
    k = int((1 - sparsity) * weight.numel())
    threshold = torch.topk(importance.flatten(), k, largest=True)[0].min()

    mask = (importance >= threshold).float()
    pruned_weight = weight * mask

    return pruned_weight, mask


def compute_model_sparsity(model: nn.Module) -> Dict[str, float]:
    """
    Compute sparsity statistics for each layer.

    Returns:
        Dict mapping layer name to sparsity ratio
    """
    stats = {}
    total_params = 0
    total_zeros = 0

    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, PrunedLinear)):
            weight = module.weight.data
            sparsity = compute_sparsity(weight)
            stats[name] = sparsity
            total_params += weight.numel()
            total_zeros += (weight == 0).sum().item()

    stats['total'] = total_zeros / total_params if total_params > 0 else 0
    return stats
