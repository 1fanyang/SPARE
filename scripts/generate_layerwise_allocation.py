#!/usr/bin/env python3
"""
Generate manual layerwise sparsity allocation files.

This script helps create custom layerwise sparsity allocations for pruning.
You can use various strategies like:
- Linear: gradually increase/decrease compression across layers
- Symmetric: higher compression in middle layers, lower at ends
- Reverse: higher compression at early layers
- Custom: based on your own analysis

Usage:
    python scripts/generate_layerwise_allocation.py \
        --num-layers 28 \
        --strategy linear_increase \
        --min-ratio 0.1 \
        --max-ratio 0.5 \
        --output allocation.json
"""

import argparse
import json
import numpy as np


def linear_increase(num_layers: int, min_ratio: float, max_ratio: float) -> dict:
    """Linearly increase compression from first to last layer."""
    ratios = np.linspace(min_ratio, max_ratio, num_layers)
    return {str(i): round(float(ratios[i]), 4) for i in range(num_layers)}


def linear_decrease(num_layers: int, min_ratio: float, max_ratio: float) -> dict:
    """Linearly decrease compression from first to last layer."""
    ratios = np.linspace(max_ratio, min_ratio, num_layers)
    return {str(i): round(float(ratios[i]), 4) for i in range(num_layers)}


def symmetric(num_layers: int, min_ratio: float, max_ratio: float) -> dict:
    """Higher compression in middle layers, lower at ends."""
    middle = num_layers // 2
    ratios = []
    for i in range(num_layers):
        dist_from_middle = abs(i - middle) / middle if middle > 0 else 0
        ratio = max_ratio - dist_from_middle * (max_ratio - min_ratio)
        ratios.append(ratio)
    return {str(i): round(float(ratios[i]), 4) for i in range(num_layers)}


def inverse_symmetric(num_layers: int, min_ratio: float, max_ratio: float) -> dict:
    """Lower compression in middle layers, higher at ends."""
    middle = num_layers // 2
    ratios = []
    for i in range(num_layers):
        dist_from_middle = abs(i - middle) / middle if middle > 0 else 0
        ratio = min_ratio + dist_from_middle * (max_ratio - min_ratio)
        ratios.append(ratio)
    return {str(i): round(float(ratios[i]), 4) for i in range(num_layers)}


def first_n_layers(num_layers: int, min_ratio: float, max_ratio: float, n: int = 4) -> dict:
    """Higher compression in first n layers, lower in rest."""
    ratios = [max_ratio if i < n else min_ratio for i in range(num_layers)]
    return {str(i): round(float(ratios[i]), 4) for i in range(num_layers)}


def last_n_layers(num_layers: int, min_ratio: float, max_ratio: float, n: int = 4) -> dict:
    """Higher compression in last n layers, lower in rest."""
    ratios = [min_ratio if i < num_layers - n else max_ratio for i in range(num_layers)]
    return {str(i): round(float(ratios[i]), 4) for i in range(num_layers)}


def uniform(num_layers: int, ratio: float) -> dict:
    """Uniform compression across all layers."""
    return {str(i): round(float(ratio), 4) for i in range(num_layers)}


def main():
    parser = argparse.ArgumentParser(
        description="Generate layerwise sparsity allocation files"
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        required=True,
        help="Number of layers in the model",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=[
            "linear_increase",
            "linear_decrease",
            "symmetric",
            "inverse_symmetric",
            "first_n_layers",
            "last_n_layers",
            "uniform",
        ],
        help="Allocation strategy",
    )
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.1,
        help="Minimum compression ratio (for strategies that vary)",
    )
    parser.add_argument(
        "--max-ratio",
        type=float,
        default=0.5,
        help="Maximum compression ratio (for strategies that vary)",
    )
    parser.add_argument(
        "--uniform-ratio",
        type=float,
        default=0.25,
        help="Uniform compression ratio (for uniform strategy only)",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=4,
        help="Number of layers for first_n/last_n strategies",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON file path",
    )
    
    args = parser.parse_args()
    
    # Generate allocation based on strategy
    if args.strategy == "linear_increase":
        allocation = linear_increase(args.num_layers, args.min_ratio, args.max_ratio)
    elif args.strategy == "linear_decrease":
        allocation = linear_decrease(args.num_layers, args.min_ratio, args.max_ratio)
    elif args.strategy == "symmetric":
        allocation = symmetric(args.num_layers, args.min_ratio, args.max_ratio)
    elif args.strategy == "inverse_symmetric":
        allocation = inverse_symmetric(args.num_layers, args.min_ratio, args.max_ratio)
    elif args.strategy == "first_n_layers":
        allocation = first_n_layers(args.num_layers, args.min_ratio, args.max_ratio, args.n_layers)
    elif args.strategy == "last_n_layers":
        allocation = last_n_layers(args.num_layers, args.min_ratio, args.max_ratio, args.n_layers)
    elif args.strategy == "uniform":
        allocation = uniform(args.num_layers, args.uniform_ratio)
    else:
        raise ValueError(f"Unknown strategy: {args.strategy}")
    
    # Add metadata
    output = {
        "allocation": allocation,
        "metadata": {
            "num_layers": args.num_layers,
            "strategy": args.strategy,
            "min_ratio": args.min_ratio,
            "max_ratio": args.max_ratio,
            "average_ratio": round(sum(allocation.values()) / len(allocation), 4),
        }
    }
    
    # Save to file
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Generated layerwise allocation file: {args.output}")
    print(f"Strategy: {args.strategy}")
    print(f"Average compression ratio: {output['metadata']['average_ratio']:.2%}")
    print(f"Layer-wise ratios:")
    for layer_idx in sorted(allocation.keys(), key=int):
        print(f"  Layer {layer_idx}: {allocation[layer_idx]:.2%}")


if __name__ == "__main__":
    main()
