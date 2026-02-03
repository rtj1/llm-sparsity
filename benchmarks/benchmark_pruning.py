"""
Benchmark pruning methods on a small transformer model.

Measures:
- Sparsity achieved
- Memory reduction
- Inference speedup
- Accuracy impact (MSE from original)
"""

import torch
import torch.nn as nn
import time
import sys
sys.path.insert(0, '..')

from src.prune import (
    magnitude_prune_unstructured,
    semi_structured_prune_model,
    iterative_magnitude_prune,
    compute_model_sparsity,
)


class SmallTransformerBlock(nn.Module):
    """Minimal transformer block for testing."""

    def __init__(self, d_model=256, n_heads=4, d_ff=1024):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # Self-attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        # FFN
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Self-attention
        residual = x
        x = self.norm1(x)
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, -1).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, -1).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, -1).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        x = residual + self.o_proj(out)

        # FFN
        residual = x
        x = self.norm2(x)
        x = residual + self.fc2(torch.relu(self.fc1(x)))

        return x


class SmallTransformer(nn.Module):
    """Small transformer model for benchmarking."""

    def __init__(self, vocab_size=1000, d_model=256, n_layers=4, n_heads=4, d_ff=1024):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            SmallTransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def count_parameters(model):
    """Count total and non-zero parameters."""
    total = 0
    nonzero = 0
    for p in model.parameters():
        total += p.numel()
        nonzero += (p != 0).sum().item()
    return total, nonzero


def estimate_size_mb(model):
    """Estimate model size in MB (assuming sparse storage)."""
    total, nonzero = count_parameters(model)
    # Dense: 4 bytes per float32
    # Sparse: ~6 bytes per nonzero (value + index overhead)
    dense_size = total * 4 / (1024 * 1024)
    sparse_size = nonzero * 6 / (1024 * 1024)
    return dense_size, sparse_size


def benchmark_inference(model, input_tensor, num_runs=100, warmup=10):
    """Benchmark inference time."""
    model.eval()
    device = next(model.parameters()).device

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    # Benchmark
    if device.type == 'cuda':
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(input_tensor)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    return elapsed / num_runs


def compute_output_mse(model1, model2, input_tensor):
    """Compute MSE between two models' outputs."""
    model1.eval()
    model2.eval()
    with torch.no_grad():
        out1 = model1(input_tensor)
        out2 = model2(input_tensor)
        mse = ((out1 - out2) ** 2).mean().item()
    return mse


def main():
    print("=" * 70)
    print("LLM Sparsity Benchmark")
    print("=" * 70)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Create model
    torch.manual_seed(42)
    model = SmallTransformer(vocab_size=1000, d_model=256, n_layers=4).to(device)

    # Test input
    test_input = torch.randint(0, 1000, (4, 64)).to(device)

    # Get baseline
    dense_size, _ = estimate_size_mb(model)
    base_time = benchmark_inference(model, test_input)
    total_params, _ = count_parameters(model)

    print(f"\nBaseline Model:")
    print(f"  Parameters: {total_params:,}")
    print(f"  Size: {dense_size:.2f} MB")
    print(f"  Inference: {base_time * 1000:.2f} ms")

    results = []

    # Test different sparsity levels
    sparsity_levels = [0.5, 0.7, 0.9]

    print("\n" + "=" * 70)
    print("Unstructured Magnitude Pruning")
    print("=" * 70)

    for sparsity in sparsity_levels:
        pruned_model = magnitude_prune_unstructured(model, sparsity).to(device)
        stats = compute_model_sparsity(pruned_model)
        actual_sparsity = stats['total']

        _, nonzero = count_parameters(pruned_model)
        _, sparse_size = estimate_size_mb(pruned_model)
        prune_time = benchmark_inference(pruned_model, test_input)
        mse = compute_output_mse(model, pruned_model, test_input)

        print(f"\n  Target Sparsity: {sparsity:.0%}")
        print(f"  Actual Sparsity: {actual_sparsity:.1%}")
        print(f"  Non-zero params: {nonzero:,}")
        print(f"  Sparse size: {sparse_size:.2f} MB ({sparse_size/dense_size:.1%} of dense)")
        print(f"  Inference: {prune_time * 1000:.2f} ms ({prune_time/base_time:.2f}x)")
        print(f"  Output MSE: {mse:.6f}")

        results.append({
            'method': 'Magnitude',
            'target_sparsity': sparsity,
            'actual_sparsity': actual_sparsity,
            'size_mb': sparse_size,
            'time_ms': prune_time * 1000,
            'mse': mse,
        })

    print("\n" + "=" * 70)
    print("Semi-Structured 2:4 Sparsity")
    print("=" * 70)

    pruned_24 = semi_structured_prune_model(model).to(device)
    stats_24 = compute_model_sparsity(pruned_24)
    actual_sparsity_24 = stats_24['total']

    _, nonzero_24 = count_parameters(pruned_24)
    _, sparse_size_24 = estimate_size_mb(pruned_24)
    time_24 = benchmark_inference(pruned_24, test_input)
    mse_24 = compute_output_mse(model, pruned_24, test_input)

    print(f"\n  Actual Sparsity: {actual_sparsity_24:.1%}")
    print(f"  Non-zero params: {nonzero_24:,}")
    print(f"  Sparse size: {sparse_size_24:.2f} MB ({sparse_size_24/dense_size:.1%} of dense)")
    print(f"  Inference: {time_24 * 1000:.2f} ms ({time_24/base_time:.2f}x)")
    print(f"  Output MSE: {mse_24:.6f}")

    results.append({
        'method': '2:4 Semi-structured',
        'target_sparsity': 0.5,
        'actual_sparsity': actual_sparsity_24,
        'size_mb': sparse_size_24,
        'time_ms': time_24 * 1000,
        'mse': mse_24,
    })

    print("\n" + "=" * 70)
    print("Iterative Magnitude Pruning")
    print("=" * 70)

    for target in [0.7, 0.9]:
        step_count = [0]

        def callback(m, s):
            step_count[0] += 1

        iterative_model = iterative_magnitude_prune(
            model, target_sparsity=target, num_steps=10, callback=callback
        ).to(device)

        stats_iter = compute_model_sparsity(iterative_model)
        actual_iter = stats_iter['total']

        _, nonzero_iter = count_parameters(iterative_model)
        _, sparse_iter = estimate_size_mb(iterative_model)
        time_iter = benchmark_inference(iterative_model, test_input)
        mse_iter = compute_output_mse(model, iterative_model, test_input)

        print(f"\n  Target Sparsity: {target:.0%}")
        print(f"  Pruning Steps: {step_count[0]}")
        print(f"  Actual Sparsity: {actual_iter:.1%}")
        print(f"  Non-zero params: {nonzero_iter:,}")
        print(f"  Sparse size: {sparse_iter:.2f} MB ({sparse_iter/dense_size:.1%} of dense)")
        print(f"  Inference: {time_iter * 1000:.2f} ms ({time_iter/base_time:.2f}x)")
        print(f"  Output MSE: {mse_iter:.6f}")

        results.append({
            'method': 'Iterative',
            'target_sparsity': target,
            'actual_sparsity': actual_iter,
            'size_mb': sparse_iter,
            'time_ms': time_iter * 1000,
            'mse': mse_iter,
        })

    # Summary table
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"\n{'Method':<25} {'Sparsity':>10} {'Size (MB)':>12} {'Time (ms)':>12} {'MSE':>12}")
    print("-" * 70)
    print(f"{'Baseline (Dense)':<25} {'0%':>10} {dense_size:>12.2f} {base_time*1000:>12.2f} {'0':>12}")

    for r in results:
        print(f"{r['method']:<25} {r['actual_sparsity']:>10.1%} {r['size_mb']:>12.2f} {r['time_ms']:>12.2f} {r['mse']:>12.6f}")

    print("\n" + "=" * 70)
    print("Benchmark Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
