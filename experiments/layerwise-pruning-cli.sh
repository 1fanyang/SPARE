#!/bin/bash
# Layerwise Sparsity Allocation Pruning Experiment Script
# 
# This script demonstrates how to run layerwise sparsity allocation pruning.
# Each layer can have a different compression ratio based on layer importance.
#
# Usage:
#   bash experiments/layerwise-pruning-cli.sh <CUDA_DEVICES> [MODEL_NAME] [PRUNE_METHOD] [SEED] [COMPRESSION_RATIO] [ALLOCATION_METHOD] [DATASET_NAME]
#
# Example:
#   bash experiments/layerwise-pruning-cli.sh 0 Qwen/Qwen3-30B-A3B reap 42 0.25 entropy theblackcat102/evol-codealpaca-v1

set -e

# Parse arguments
CUDA_DEVICES=${1:-0}
MODEL_NAME=${2:-"Qwen/Qwen3-30B-A3B"}
PRUNE_METHOD=${3:-"reap"}
SEED=${4:-42}
COMPRESSION_RATIO=${5:-0.25}
ALLOCATION_METHOD=${6:-"entropy"}  # entropy, frequency_variance, activation_magnitude, manual
DATASET_NAME=${7:-"theblackcat102/evol-codealpaca-v1"}

# Evaluation flags
RUN_LM_EVAL=${8:-"true"}
RUN_EVALPLUS=${9:-"true"}
RUN_LIVE_CODE_BENCH=${10:-"true"}
RUN_MATH=${11:-"false"}
RUN_WILDBENCH=${12:-"false"}

echo "=========================================="
echo "Layerwise Sparsity Allocation Pruning"
echo "=========================================="
echo "CUDA Devices: $CUDA_DEVICES"
echo "Model: $MODEL_NAME"
echo "Prune Method: $PRUNE_METHOD"
echo "Seed: $SEED"
echo "Compression Ratio: $COMPRESSION_RATIO"
echo "Allocation Method: $ALLOCATION_METHOD"
echo "Dataset: $DATASET_NAME"
echo "=========================================="

# Set CUDA devices
export CUDA_VISIBLE_DEVICES=$CUDA_DEVICES

# Optional: Create manual allocation file if using manual method
MANUAL_ALLOCATION_FILE=""
if [ "$ALLOCATION_METHOD" = "manual" ]; then
    # Example: Create a manual allocation file
    # This would prune layer 0 at 50%, layer 1 at 30%, etc.
    MANUAL_FILE="/tmp/manual_allocation_${SEED}.json"
    cat > "$MANUAL_FILE" << 'EOF'
{
  "0": 0.5,
  "1": 0.3,
  "2": 0.4,
  "3": 0.2,
  "4": 0.5,
  "5": 0.3,
  "6": 0.4,
  "7": 0.2
}
EOF
    MANUAL_ALLOCATION_FILE="--layerwise_sparsity_file $MANUAL_FILE"
    echo "Using manual allocation from: $MANUAL_FILE"
fi

# Run pruning with layerwise sparsity
python src/spare/prune.py \
    --model-name "$MODEL_NAME" \
    --dataset-name "$DATASET_NAME" \
    --prune-method "$PRUNE_METHOD" \
    --compression-ratio "$COMPRESSION_RATIO" \
    --seed "$SEED" \
    --use_layerwise_sparsity \
    --layerwise_allocation_method "$ALLOCATION_METHOD" \
    --min_layer_compression 0.0 \
    --max_layer_compression 0.9 \
    $MANUAL_ALLOCATION_FILE \
    --do_eval \
    --run-lm-eval "$RUN_LM_EVAL" \
    --run-evalplus "$RUN_EVALPLUS" \
    --run-livecodebench "$RUN_LIVE_CODE_BENCH" \
    --run-math "$RUN_MATH" \
    --run-wildbench "$RUN_WILDBENCH"

echo "=========================================="
echo "Layerwise pruning completed!"
echo "=========================================="
