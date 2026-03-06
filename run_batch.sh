#!/bin/bash

# ============================================================================
# Batch Experiment Runner
# ============================================================================
# This script wraps batch_experiment.py with configurable parameters.
# Edit the values below to customize your experiment run.
# ============================================================================

# ===== EXPERIMENT CONFIGURATION =====
# Path to the experiment matrix YAML (default: config/experiment_matrix.yaml)
MATRIX_FILE="config/experiment_matrix.yaml"

# Output directory for results
# Leave empty to auto-generate as results/batch_<batch_id> (recommended)
OUTPUT_DIR=""

# Number of repeats (override matrix value if set)
# Leave empty to use matrix value (currently: 3 for smoke, set to 30 for full run)
REPEATS=""

# Random seed base for workload generation (override if set)
BASE_SEED=""

# ===== EXECUTION PARAMETERS =====
# Maximum number of retries per run on failure
MAX_RETRIES=""

# Timeout in seconds per individual run
# Session experiments can be slower than flat batch:
#   s13 chaos: 500 sessions x 10 turns x ~500ms x 8 policies ≈ 2000s worst-case
# Default in matrix is 2700. Override here only if needed.
TIMEOUT_SEC=""

# Number of parallel experiment slots (each slot = 1 router + 2 workers)
# 11 scenarios x 3 repeats = 33 runs; PARALLELISM=3 finishes in ~11 batches
# For full 30-repeat run: PARALLELISM=3-5 recommended
PARALLELISM=4

# Limit number of runs after resume filter (leave empty for no limit)
LIMIT=""

# ===== BEHAVIOR FLAGS =====
# Resume from last successful run (set to "true" or "false")
RESUME="true"

# Dry-run mode: print planned runs without execution
DRY_RUN="false"

# ============================================================================
# BUILD COMMAND
# ============================================================================

PYTHON=${PYTHON:-python3}
CMD="$PYTHON batch_experiment.py \
  --matrix \"$MATRIX_FILE\" \
  --parallelism $PARALLELISM"

# Add optional parameters only if they are specified
[ -n "$OUTPUT_DIR" ] && CMD="$CMD --output-dir \"$OUTPUT_DIR\""
[ -n "$REPEATS" ] && CMD="$CMD --repeats $REPEATS"
[ -n "$BASE_SEED" ] && CMD="$CMD --base-seed $BASE_SEED"
[ -n "$MAX_RETRIES" ] && CMD="$CMD --max-retries $MAX_RETRIES"
[ -n "$TIMEOUT_SEC" ] && CMD="$CMD --timeout-sec $TIMEOUT_SEC"
[ -n "$LIMIT" ] && CMD="$CMD --limit $LIMIT"
[ "$RESUME" = "true" ] && CMD="$CMD --resume"
[ "$DRY_RUN" = "true" ] && CMD="$CMD --dry-run"

# ============================================================================
# EXECUTE
# ============================================================================

echo "=== Batch Experiment Runner ==="
echo "Matrix: $MATRIX_FILE"
[ -n "$OUTPUT_DIR" ] && echo "Output: $OUTPUT_DIR" || echo "Output: results/batch_<auto>"
[ -n "$REPEATS" ] && echo "Repeats: $REPEATS" || echo "Repeats: (from matrix)"
echo "Parallelism: $PARALLELISM"
[ "$RESUME" = "true" ] && echo "Mode: RESUME"
[ "$DRY_RUN" = "true" ] && echo "Mode: DRY-RUN"
echo ""
echo "Executing: $CMD"
echo ""

eval "$CMD"
