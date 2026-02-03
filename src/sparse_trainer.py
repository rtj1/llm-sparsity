"""
Sparse fine-tuning utilities.

Enables fine-tuning with fixed sparsity patterns to recover accuracy
after pruning.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Callable
from .prune import PrunedLinear, compute_model_sparsity


class SparseFineTuner:
    """
    Fine-tuner that maintains sparsity during training.

    Supports:
    - Fixed mask training (mask applied after each optimizer step)
    - Gradual pruning during training
    - Sparse gradient computation (zero gradients for pruned weights)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        mask_mode: str = "fixed",  # "fixed" or "gradual"
        target_sparsity: float = 0.0,
        pruning_start_step: int = 0,
        pruning_end_step: int = 1000,
    ):
        """
        Initialize sparse fine-tuner.

        Args:
            model: Model to fine-tune
            optimizer: PyTorch optimizer
            mask_mode: "fixed" to maintain existing sparsity, "gradual" to increase over training
            target_sparsity: Target sparsity for gradual pruning
            pruning_start_step: Step to begin gradual pruning
            pruning_end_step: Step to reach target sparsity
        """
        self.model = model
        self.optimizer = optimizer
        self.mask_mode = mask_mode
        self.target_sparsity = target_sparsity
        self.pruning_start_step = pruning_start_step
        self.pruning_end_step = pruning_end_step
        self.current_step = 0

        # Store masks for fixed mode
        self.masks: Dict[str, torch.Tensor] = {}
        self._collect_masks()

    def _collect_masks(self):
        """Collect existing masks from model."""
        for name, module in self.model.named_modules():
            if hasattr(module, 'weight_mask'):
                self.masks[name] = module.weight_mask.clone()
            elif hasattr(module, 'weight') and isinstance(module, nn.Linear):
                # Create mask from existing zeros
                mask = (module.weight.data != 0).float()
                self.masks[name] = mask

    def _compute_current_sparsity(self) -> float:
        """Compute sparsity for current training step (gradual mode)."""
        if self.current_step <= self.pruning_start_step:
            return 0.0
        if self.current_step >= self.pruning_end_step:
            return self.target_sparsity

        # Cubic schedule
        progress = (self.current_step - self.pruning_start_step) / (
            self.pruning_end_step - self.pruning_start_step
        )
        return self.target_sparsity * (progress ** 3)

    def _apply_masks(self):
        """Apply masks to weights (zero out pruned positions)."""
        for name, module in self.model.named_modules():
            if name in self.masks:
                if hasattr(module, 'weight') and module.weight is not None:
                    module.weight.data *= self.masks[name].to(module.weight.device)

    def _update_masks_gradual(self):
        """Update masks for gradual pruning mode."""
        current_sparsity = self._compute_current_sparsity()

        for name, module in self.model.named_modules():
            if hasattr(module, 'weight') and isinstance(module, nn.Linear):
                weight = module.weight.data
                abs_weight = weight.abs()

                k = int((1 - current_sparsity) * weight.numel())
                if k > 0:
                    threshold = torch.topk(abs_weight.flatten(), k, largest=True)[0].min()
                    mask = (abs_weight >= threshold).float()
                else:
                    mask = torch.zeros_like(weight)

                self.masks[name] = mask

    def _zero_pruned_gradients(self):
        """Zero out gradients for pruned weights."""
        for name, module in self.model.named_modules():
            if name in self.masks:
                if hasattr(module, 'weight') and module.weight.grad is not None:
                    module.weight.grad *= self.masks[name].to(module.weight.grad.device)

    def step(self, loss: torch.Tensor):
        """
        Perform one training step with sparsity maintenance.

        Args:
            loss: Loss tensor to backpropagate
        """
        self.optimizer.zero_grad()
        loss.backward()

        # Zero gradients for pruned weights
        self._zero_pruned_gradients()

        self.optimizer.step()

        # Update masks if gradual pruning
        if self.mask_mode == "gradual":
            self._update_masks_gradual()

        # Apply masks to enforce sparsity
        self._apply_masks()

        self.current_step += 1

    def get_sparsity_stats(self) -> Dict[str, float]:
        """Get current sparsity statistics."""
        return compute_model_sparsity(self.model)


def sparse_training_loop(
    model: nn.Module,
    train_dataloader,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    target_sparsity: float = 0.5,
    pruning_epochs: int = 5,
    device: str = "cuda",
    callback: Optional[Callable] = None,
) -> nn.Module:
    """
    Training loop with gradual sparsity increase.

    Args:
        model: Model to train
        train_dataloader: Training data loader
        loss_fn: Loss function
        optimizer: Optimizer
        num_epochs: Total training epochs
        target_sparsity: Final sparsity target
        pruning_epochs: Epochs over which to increase sparsity
        device: Device to train on
        callback: Optional callback(epoch, loss, sparsity)

    Returns:
        Trained sparse model
    """
    model = model.to(device)
    total_steps = len(train_dataloader) * pruning_epochs

    trainer = SparseFineTuner(
        model=model,
        optimizer=optimizer,
        mask_mode="gradual",
        target_sparsity=target_sparsity,
        pruning_start_step=0,
        pruning_end_step=total_steps,
    )

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        for batch in train_dataloader:
            # Move batch to device
            if isinstance(batch, dict):
                batch = {k: v.to(device) for k, v in batch.items()}
            elif isinstance(batch, (list, tuple)):
                batch = [b.to(device) for b in batch]
            else:
                batch = batch.to(device)

            # Compute loss
            loss = loss_fn(model, batch)
            trainer.step(loss)

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        stats = trainer.get_sparsity_stats()

        if callback is not None:
            callback(epoch, avg_loss, stats.get('total', 0))

    return model
