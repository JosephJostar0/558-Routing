# LLM Router Demo - Quick Start Guide

This project demonstrates an intelligent routing system for LLM requests across multiple workers with different capabilities and latencies.

## Overview

The system consists of three main components:
- **Router**: Accepts client requests and routes them to appropriate workers based on a selected policy.
- **Workers**: Process predictions (simulated LLM inference with configurable performance).
- **Client**: Sends requests to the router and collects statistics.

This demo runs with two workers to showcase the routing behavior:
- **Fast Worker** (50ms latency, lower capability): Handles simple requests quickly.
- **Slow Worker** (500ms latency, high capability): Handles complex requests with high quality.

## Prerequisites

- Python 3.12+
- Conda (or pip)

## Setup

### 1. Create and Activate Environment

```bash
# Using Conda
conda env create -f environment.yml
conda activate llm-router

# Or using pip
pip install grpcio grpcio-tools protobuf numpy pydantic pyyaml typing_extensions typer
```

### 2. Generate Protocol Buffer Files

```bash
bash gen_proto.sh
```

This generates the gRPC service stubs from `protos/llm_service.proto`.

## Running Experiments (Batch Workflow)

This project uses a unified batch experiment framework to run multiple scenarios systematically.

### Quick Start with Configuration Script

For convenience, use the provided shell script that pre-configures common parameters:

```bash
# Review and edit parameters in the script
vim run_batch.sh

# Run with configured parameters
./run_batch.sh
```

The script lets you easily set:
- **Parallelism** (default in `run_batch.sh`: 4) — Number of concurrent slots
- **Repeats** — Number of times to repeat each scenario
- **Output directory** — Where to save results
- **Timeout & Retries** — Per-run execution parameters
- **Resume / Dry-Run** — Behavior flags (true/false)

Edit the script to change any parameter, then run it. Examples:

```bash
# Change parallelism to 6 in run_batch.sh, then:
./run_batch.sh

# Or set REPEATS=1 for quick smoke test, then:
./run_batch.sh
```

### One-Command Quick Start (Smoke Test)

To verify the system works correctly, run a single repeat of all scenarios:

```bash
python batch_experiment.py --repeats 1 --output-dir results/batch_smoke_test
```

This will:
- Generate all scenarios defined in `config/experiment_matrix.yaml` (currently 12)
- Run 1 repeat of each scenario (parallel slots controlled by `--parallelism`, default 3 for CLI)
- Collect results into `results/batch_smoke_test/manifest.jsonl`

### Full Experimental Run (30 Repeats)

For comprehensive results with statistical significance:

```bash
python batch_experiment.py --repeats 30 --output-dir results/batch_full_30r
```

This runs **(number of scenarios in matrix) × 30 repeats** experiments.

With the current matrix (12 scenarios), that is **12 × 30 = 360 runs**.

Current matrix includes:
- Baseline heterogeneity/workload scenarios (mid/large × simple/complex/balanced)
- Session-depth ablation scenarios
- Fast-failure-trap scenario
- Two chaos/fault-injection robustness scenarios
- Retry-convergence scenario

By default, `batch_experiment.py` runs 3 experiments in parallel (`--parallelism 3`).
If you use `run_batch.sh`, default is `PARALLELISM=4`.

### Controlling Parallelism

Adjust the number of concurrent experiment slots (each slot = 1 router + 2 workers with dedicated ports):

```bash
# Run with 6 parallel slots (faster, uses more CPU/memory)
python batch_experiment.py --repeats 30 --output-dir results/batch_full_30r --parallelism 6

# Run serially (similar to original behavior)
python batch_experiment.py --repeats 30 --output-dir results/batch_full_30r --parallelism 1
```

**Why parallelism helps:**
- Each slot has isolated ports: router port = 9000+slot, worker ports = 50051+slot×10, 50052+slot×10
- Experiment configs (seed, worker profiles) are fully isolated
- Results are deterministic and reproducible (no cross-contamination between slots)
- Slot assignment is tracked in `manifest.jsonl` for debugging

**Recommended for R7-9700X:**
- `--parallelism 3` to 6: Good balance of speed without overwhelming the system

### Resume Interrupted Runs

If the batch experiment is interrupted, resume from the last successful run:

```bash
python batch_experiment.py --repeats 30 --output-dir results/batch_full_30r --resume
```

The script tracks successful runs in `manifest.jsonl` and skips them.

### Experiment Configuration

The experiment matrix is defined in [config/experiment_matrix.yaml](config/experiment_matrix.yaml):

- **Batch Config**: Total repeats, base seed, retry policy, timeout
- **Global Config**: Shared settings (request count, concurrent limit, LUCB parameters)
- **Scenarios**: currently 12 scenarios (baseline grid + idea-driven stress tests)

### Aggregating Results

After experiments complete, aggregate and analyze the results:

```bash
python aggregate_batch_results.py --manifest results/batch_full_30r/manifest.jsonl
```

This generates three CSV files in the batch directory:
- **summary.csv** - Detailed per-run-per-policy metrics (throughput, latency percentiles, success rate)
- **summary_deltas.csv** - LUCB vs baseline comparisons for each run
- **scenario_summary.csv** - High-level scenario aggregation showing avg improvements and win rates

The **scenario_summary.csv** is the most useful for quick analysis, showing for each scenario:
- `qps_improvement_pct` - Average QPS improvement vs baselines
- `qps_win_rate` - Percentage of runs where LUCB outperforms baseline
- `p95_improvement_pct` - Average P95 latency improvement
- `p95_win_rate` - Percentage of runs where LUCB has lower latency

### Individual Experiment Run

To run a single experiment with custom configuration:

```bash
# First create a config file (example in config/default.yaml)
python experiment_runner.py --config config/default.yaml --compare
```

Options:
- `--compare`: Test all policies instead of just the default
- `--output-dir`: Specify output directory for results (default: `./results`)
- `--show-summary-only`: Print summary without detailed logs

Results will be saved to `<output_dir>/results_<label>_<timestamp>.json`

## File Structure

```
project/
├── src/
│   ├── router/          # Router implementation and policies
│   ├── worker/          # Worker server implementation
│   ├── client/          # Client workload generator
│   └── utils/           # Generated protobuf files
├── protos/              # Protocol buffer definitions
├── config/
│   ├── default.yaml              # Default runner config
│   └── experiment_matrix.yaml    # Experiment scenarios definition
├── results/
│   ├── batch_full_30r/           # Example full batch output directory
│   ├── batch_smoke_test/         # Quick validation run (1 repeat of all matrix scenarios)
│   └── batch_*/                  # Any other batch output directories
├── batch_experiment.py            # Script to orchestrate batch experiments
├── experiment_runner.py            # Script to run individual experiments
├── aggregate_batch_results.py      # Script to aggregate and analyze results
├── run_test.py                    # Legacy quick integration script
├── test_worker_connection.py      # Basic worker connectivity test
└── gen_proto.sh                   # Generate protobuf stubs
```

## Output & Results

Each batch experiment produces a dedicated directory structure under `results/batch_<id>/`:

```
results/
├── batch_full_30r/
│   ├── configs/              # YAML config for each run (for reproducibility)
│   ├── results/              # Individual experiment results
│   │   ├── results_compare_*.json    # Per-run policy comparison metrics
│   │   └── results_compare_*.txt     # Per-run detailed logs
│   ├── manifest.jsonl        # Metadata and status for all runs
│   ├── summary.csv           # Detailed breakdown (all raw metrics)
│   ├── summary_deltas.csv    # Comparative analysis (LUCB vs baselines)
│   └── scenario_summary.csv  # High-level aggregation (recommended for analysis)
├── batch_smoke_test/         # Example smoke test results
└── batch_*/                  # Other batch results
```

### Files in Each Batch

- **Manifest** (`manifest.jsonl`) - Metadata for each run
  - Fields: `batch_id`, `run_id`, `scenario_id`, `repeat`, `status`, `duration_sec`, `result_json_path`, etc.
  
- **Configs** (`configs/` directory) - YAML configurations generated for each run
  - Enables full reproducibility of any specific run
  
- **Individual Results** (`results/` directory) - Output from `experiment_runner.py`
  - JSON files: Per-policy metrics (throughput, latency percentiles, success rate)
  - TXT files: Detailed execution logs for debugging

### Aggregated Analysis

Running `aggregate_batch_results.py` produces three CSV files for comprehensive analysis:

- **summary.csv** - Detailed breakdown: one row per (run, policy) combination
  - Contains all raw metrics: QPS, latency percentiles (mean, p95, p99), success rates, etc.
  
- **summary_deltas.csv** - Comparative analysis: LUCB vs each baseline for each run
  - Columns: `delta_qps`, `delta_p95_ms` showing absolute improvements
  
- **scenario_summary.csv** - High-level scenario aggregation (recommended for analysis)
  - One row per scenario, aggregated across all repeats and baselines
  - Shows: average improvements (`*_improvement_pct`), win rates (`*_win_rate`), consistency metrics
