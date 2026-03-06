#!/usr/bin/env python3
"""
Analyze and visualize batch experiment results.
Generates comparison charts and saves them to figures/ directory.
"""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import pandas as pd
import argparse
# import csv
# import json
from pathlib import Path
# from typing import Any
import warnings

warnings.filterwarnings('ignore')


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

MAX_FIGURE_WIDTH_PX = 2560
MAX_FIGURE_HEIGHT_PX = 1440

PREFERRED_POLICY_ORDER = [
    'linucb',
    'quality_threshold',
    'success_rate_greedy',
    'bucketed_success_rate_greedy',
    'oracle_capability',
    'round_robin',
    'random',
    'least_outstanding',
]

PRIMARY_BASELINES = [
    'quality_threshold',
    'success_rate_greedy',
    'bucketed_success_rate_greedy',
    'oracle_capability',
]

REFERENCE_BASELINES = [
    'round_robin',
    'random',
    'least_outstanding',
]

POLICY_ABBR = {
    'linucb': 'LUCB',
    'quality_threshold': 'QT',
    'success_rate_greedy': 'SRG',
    'bucketed_success_rate_greedy': 'BSRG',
    'oracle_capability': 'ORC',
    'round_robin': 'RR',
    'random': 'RND',
    'least_outstanding': 'LO',
}


def ordered_policies(policies: list[str]) -> list[str]:
    order_map = {name: idx for idx, name in enumerate(PREFERRED_POLICY_ORDER)}
    return sorted(policies, key=lambda x: (order_map.get(x, 10_000), x))


def policy_abbr(policy: str) -> str:
    return POLICY_ABBR.get(policy, policy[:10].upper())


def build_scenario_code_map(scenarios: list[str]) -> dict[str, str]:
    return {scenario: f"S{idx + 1}" for idx, scenario in enumerate(sorted(scenarios))}


def write_alias_maps(
    output_dir: Path,
    policies: list[str],
    scenarios: list[str],
) -> None:
    policy_alias_path = output_dir / "00_policy_aliases.csv"
    scenario_alias_path = output_dir / "00_scenario_aliases.csv"

    policy_rows = [{"policy": p, "abbr": policy_abbr(p)} for p in policies]
    scenario_map = build_scenario_code_map(scenarios)
    scenario_rows = [
        {"scenario_id": scenario, "abbr": scenario_map[scenario]}
        for scenario in sorted(scenarios)
    ]

    pd.DataFrame(policy_rows).to_csv(policy_alias_path, index=False)
    pd.DataFrame(scenario_rows).to_csv(scenario_alias_path, index=False)
    print(f"Saved: {policy_alias_path}")
    print(f"Saved: {scenario_alias_path}")


def save_figure_capped(fig: Figure, output_path: Path, target_dpi: int = 200) -> None:
    """Save figure with a hard pixel cap (max 2560x1440 by default)."""
    width_in, height_in = fig.get_size_inches()
    max_dpi_by_width = MAX_FIGURE_WIDTH_PX / max(width_in, 1e-6)
    max_dpi_by_height = MAX_FIGURE_HEIGHT_PX / max(height_in, 1e-6)
    effective_dpi = max(
        50, int(min(target_dpi, max_dpi_by_width, max_dpi_by_height)))
    fig.savefig(output_path, dpi=effective_dpi)


def read_csv(path: Path) -> pd.DataFrame:
    """Read CSV file into DataFrame."""
    return pd.read_csv(path)


def resolve_latest_summary(project_root: Path, summary_arg: str | None) -> tuple[Path, Path, Path]:
    """Resolve paths to summary CSVs (latest batch by default)."""
    if summary_arg:
        p = Path(summary_arg)
        batch_dir = p.parent if p.is_file() else p
    else:
        batch_dirs = sorted(
            (project_root / "results").glob("batch_*"), key=lambda x: x.stat().st_mtime)
        if not batch_dirs:
            raise FileNotFoundError(
                "No batch_* directory found under results/. Please run batch_experiment.py first.")
        batch_dir = batch_dirs[-1]

    summary_csv = batch_dir / "summary.csv"
    delta_csv = batch_dir / "summary_deltas.csv"
    scenario_csv = batch_dir / "scenario_summary.csv"

    if not summary_csv.exists():
        raise FileNotFoundError(f"summary.csv not found in {batch_dir}")
    if not delta_csv.exists():
        raise FileNotFoundError(f"summary_deltas.csv not found in {batch_dir}")
    if not scenario_csv.exists():
        raise FileNotFoundError(
            f"scenario_summary.csv not found in {batch_dir}")

    return summary_csv, delta_csv, scenario_csv


def plot_performance_comparison(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot performance metrics comparison between LUCB and baselines.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2))
    fig.suptitle('LUCB vs Baselines (Primary Focus)',
                 fontsize=16, fontweight='bold')
    available_policies = df_summary['policy'].dropna().astype(
        str).unique().tolist()
    preferred = ['linucb'] + PRIMARY_BASELINES + REFERENCE_BASELINES
    policies = [p for p in preferred if p in available_policies]
    policies += [p for p in ordered_policies(
        available_policies) if p not in policies]
    palette = sns.color_palette('tab10', n_colors=max(len(policies), 1))
    color_map = {p: palette[idx % len(palette)]
                 for idx, p in enumerate(policies)}

    # 1. QPS Comparison
    ax = axes[0, 0]
    qps_data = df_summary.groupby('policy')[['qps']].mean()
    qps_data = qps_data.reindex(policies).dropna()
    qps_colors = [color_map[p] for p in qps_data.index]
    x = np.arange(len(qps_data.index))
    bars = ax.bar(x, qps_data['qps'].to_numpy(), color=qps_colors)
    ax.set_xticks(x)
    ax.set_xticklabels([policy_abbr(p) for p in qps_data.index], rotation=0)
    ax.set_ylabel('Avg QPS', fontsize=11, fontweight='bold')
    ax.set_title('Avg QPS by Policy', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    y_max = ax.get_ylim()[1]
    for bar in bars:
        height = bar.get_height()
        label_y = min(height, y_max * 0.98)
        ax.text(bar.get_x() + bar.get_width()/2., label_y,
                f'{height:.1f}', ha='center', va='bottom', fontsize=9,
                clip_on=True)

    # 2. P95 Latency Comparison
    ax = axes[0, 1]
    p95_data = df_summary.groupby('policy')[['rt_p95_ms']].mean()
    p95_data = p95_data.reindex(policies).dropna()
    p95_colors = [color_map[p] for p in p95_data.index]
    x = np.arange(len(p95_data.index))
    bars = ax.bar(x, p95_data['rt_p95_ms'].to_numpy(), color=p95_colors)
    ax.set_xticks(x)
    ax.set_xticklabels([policy_abbr(p) for p in p95_data.index], rotation=0)
    ax.set_ylabel('P95 Latency (ms)', fontsize=11, fontweight='bold')
    ax.set_title('Avg P95 by Policy',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    y_max = ax.get_ylim()[1]
    for bar in bars:
        height = bar.get_height()
        label_y = min(height, y_max * 0.98)
        ax.text(bar.get_x() + bar.get_width()/2., label_y,
                f'{height:.0f}', ha='center', va='bottom', fontsize=9,
                clip_on=True)

    # 3. Success Rate Comparison
    ax = axes[1, 0]
    sr_data = df_summary.groupby('policy')[['success_rate']].mean()
    sr_data = sr_data.reindex(policies).dropna()
    sr_values = sr_data['success_rate'].astype(float)
    sr_percent = sr_values * 100 if sr_values.max() <= 1.5 else sr_values
    sr_colors = [color_map[p] for p in sr_data.index]
    x = np.arange(len(sr_data.index))
    bars = ax.bar(x, sr_percent.to_numpy(), color=sr_colors)
    ax.set_xticks(x)
    ax.set_xticklabels([policy_abbr(p) for p in sr_data.index], rotation=0)
    ax.set_ylabel('Success Rate (%)', fontsize=11, fontweight='bold')
    ax.set_title('Avg Success Rate by Policy',
                 fontsize=12, fontweight='bold')
    ax.set_ylim([0, 105])
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        label_y = min(height, 102)
        ax.text(bar.get_x() + bar.get_width()/2., label_y,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9,
                clip_on=True)

    # 4. Worker Distribution (Fast/Slow ratio)
    ax = axes[1, 1]
    policy_list = policies
    fast_ratios = []
    slow_ratios = []
    for policy in policy_list:
        policy_df = df_summary[df_summary['policy'] == policy]
        fast_ratios.append(policy_df['worker_fast_ratio'].mean())
        slow_ratios.append(policy_df['worker_slow_ratio'].mean())

    x = np.arange(len(policy_list))
    width = 0.6
    ax.bar(x, fast_ratios, width, label='F',
           color='#2ca02c', alpha=0.8)
    ax.bar(x, slow_ratios, width, bottom=fast_ratios,
           label='S', color='#d62728', alpha=0.8)
    ax.set_ylabel('Ratio', fontsize=11, fontweight='bold')
    ax.set_title('Avg Request Distribution (F/S)',
                 fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([policy_abbr(p) for p in policy_list], rotation=0)
    ax.legend()
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "01_performance_comparison.png"
    save_figure_capped(fig, output_path)
    print(f"Saved: {output_path}")
    plt.close()


def plot_scenario_improvements(df_scenario: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot LUCB improvements over baselines by scenario.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('LUCB Improvements by Scenario (Primary Baselines)',
                 fontsize=16, fontweight='bold')

    # Extract scenario info
    scenarios = df_scenario['scenario_id'].tolist()
    scenario_code_map = build_scenario_code_map(scenarios)
    scenario_codes = [scenario_code_map[s] for s in scenarios]
    x_pos = np.arange(len(scenarios))

    # 1. QPS Improvement
    ax = axes[0]
    qps_improvement = df_scenario['qps_improvement_pct'].tolist()
    colors = ['#2ca02c' if x > 0 else '#d62728' for x in qps_improvement]
    bars = ax.bar(x_pos, qps_improvement, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(scenario_codes, rotation=0)
    ax.set_ylabel('QPS Improve (%)', fontsize=11, fontweight='bold')
    ax.set_title('QPS Improve: LUCB vs Focus Baselines',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, qps_improvement):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)

    # 2. P95 Latency Improvement (negative is better)
    ax = axes[1]
    p95_improvement = df_scenario['p95_improvement_pct'].tolist()
    colors = ['#2ca02c' if x > 0 else '#d62728' for x in p95_improvement]
    bars = ax.bar(x_pos, p95_improvement, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(scenario_codes, rotation=0)
    ax.set_ylabel('P95 Improve (%)',
                  fontsize=11, fontweight='bold')
    ax.set_title('P95 Improve: LUCB vs Focus Baselines\n(+ = lower latency)',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, p95_improvement):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)

    plt.tight_layout()
    output_path = output_dir / "02_scenario_improvements.png"
    save_figure_capped(fig, output_path)
    print(f"Saved: {output_path}")
    plt.close()


def plot_delta_heatmap(df_delta: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot heatmap of performance deltas (LUCB vs baselines).
    """
    # Prepare data: rows = scenarios, columns = baselines
    scenarios = sorted(
        df_delta['scenario_id'].dropna().astype(str).unique().tolist())
    available_baselines = df_delta['baseline'].dropna().astype(
        str).unique().tolist()
    baselines = [b for b in PRIMARY_BASELINES if b in available_baselines]
    baselines += [b for b in REFERENCE_BASELINES if b in available_baselines]
    baselines += [b for b in ordered_policies(
        available_baselines) if b not in baselines]
    scenario_code_map = build_scenario_code_map(scenarios)

    # QPS Delta Heatmap
    qps_matrix = np.zeros((len(scenarios), len(baselines)))
    for i, scenario in enumerate(scenarios):
        for j, baseline in enumerate(baselines):
            mask = (df_delta['scenario_id'] == scenario) & (
                df_delta['baseline'] == baseline)
            if mask.any():
                qps_matrix[i, j] = df_delta[mask]['delta_qps'].mean()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(qps_matrix, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                xticklabels=[policy_abbr(b) for b in baselines],
                yticklabels=[scenario_code_map[s] for s in scenarios],
                cbar_kws={'label': 'ΔQPS'}, ax=ax)
    ax.set_title('ΔQPS: LUCB vs Baselines\n(+ = LUCB better)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Baseline', fontsize=11, fontweight='bold')
    ax.set_ylabel('Scenario', fontsize=11, fontweight='bold')
    plt.tight_layout()
    output_path = output_dir / "03_qps_delta_heatmap.png"
    save_figure_capped(fig, output_path)
    print(f"Saved: {output_path}")
    plt.close()

    # P95 Latency Delta Heatmap
    p95_matrix = np.zeros((len(scenarios), len(baselines)))
    for i, scenario in enumerate(scenarios):
        for j, baseline in enumerate(baselines):
            mask = (df_delta['scenario_id'] == scenario) & (
                df_delta['baseline'] == baseline)
            if mask.any():
                p95_matrix[i, j] = df_delta[mask]['delta_p95_ms'].mean()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(p95_matrix, annot=True, fmt='.1f', cmap='RdYlGn_r', center=0,
                xticklabels=[policy_abbr(b) for b in baselines],
                yticklabels=[scenario_code_map[s] for s in scenarios],
                cbar_kws={'label': 'ΔP95 (ms)'}, ax=ax)
    ax.set_title('ΔP95: LUCB vs Baselines\n(- = LUCB lower latency)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Baseline', fontsize=11, fontweight='bold')
    ax.set_ylabel('Scenario', fontsize=11, fontweight='bold')
    plt.tight_layout()
    output_path = output_dir / "04_p95_delta_heatmap.png"
    save_figure_capped(fig, output_path)
    print(f"Saved: {output_path}")
    plt.close()


def plot_per_scenario_breakdown(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot metrics breakdown for each scenario.
    """
    scenario_map = build_scenario_code_map(
        df_summary['scenario_id'].dropna().astype(str).unique().tolist())

    def draw_scenario_subplot(ax: Axes, scenario_df: pd.DataFrame, scenario: str) -> None:
        policies = ordered_policies(
            scenario_df['policy'].dropna().astype(str).unique().tolist())
        x = np.arange(len(policies))
        width = 0.35

        qps_values = [scenario_df[scenario_df['policy'] == p]['qps'].mean()
                      for p in policies]
        rt_values = [scenario_df[scenario_df['policy'] == p]
                     ['rt_p95_ms'].mean() for p in policies]

        ax_twin = ax.twinx()

        ax.bar(x - width/2, qps_values, width,
               label='QPS', color='#1f77b4', alpha=0.8)
        ax_twin.bar(x + width/2, rt_values, width,
                    label='P95 Latency', color='#ff7f0e', alpha=0.8)

        ax.set_xlabel('Policy', fontsize=10, fontweight='bold')
        ax.set_ylabel('QPS (req/sec)', fontsize=10,
                      color='#1f77b4', fontweight='bold')
        ax_twin.set_ylabel('P95 Latency (ms)', fontsize=10,
                           color='#ff7f0e', fontweight='bold')
        scenario_code = scenario_map.get(scenario, scenario)
        ax.set_title(f'Scenario {scenario_code}',
                     fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([policy_abbr(p) for p in policies], rotation=0)
        ax.tick_params(axis='y', labelcolor='#1f77b4')
        ax_twin.tick_params(axis='y', labelcolor='#ff7f0e')
        ax.grid(axis='y', alpha=0.3)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2,
                  loc='upper left', fontsize=9)

    scenarios = sorted(df_summary['scenario_id'].unique())
    n_scenarios = len(scenarios)

    # Create subplots for each scenario (2 cols x ceil(n/2) rows)
    n_cols = 2
    n_rows = (n_scenarios + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for idx, scenario in enumerate(scenarios):
        ax = axes[idx]
        scenario_df = df_summary[df_summary['scenario_id'] == scenario]
        draw_scenario_subplot(ax, scenario_df, scenario)

    # Hide unused subplots
    for idx in range(n_scenarios, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    output_path = output_dir / "05_per_scenario_breakdown.png"
    save_figure_capped(fig, output_path)
    print(f"Saved: {output_path}")
    plt.close()

    small_plots_dir = output_dir / output_path.stem
    small_plots_dir.mkdir(exist_ok=True)

    for scenario in scenarios:
        scenario_df = df_summary[df_summary['scenario_id'] == scenario]
        fig_single, ax_single = plt.subplots(1, 1, figsize=(8, 4.5))
        draw_scenario_subplot(ax_single, scenario_df, scenario)
        fig_single.tight_layout()
        scenario_filename = f"{scenario.replace('/', '_').replace(' ', '_')}.png"
        save_figure_capped(fig_single, small_plots_dir / scenario_filename)
        plt.close(fig_single)

    print(f"Saved per-scenario plots: {small_plots_dir}")


def plot_session_metrics(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot session-level retry and turn statistics.
    Only rendered when session_mean_retries data is available
    (i.e., scenarios that used send_sessions() mode).
    """
    session_df = df_summary.dropna(subset=['session_mean_retries'])
    if session_df.empty:
        print("No session metrics found — skipping session chart.")
        return

    scenarios = sorted(
        session_df['scenario_id'].dropna().astype(str).unique().tolist())
    available_policies = session_df['policy'].dropna().astype(
        str).unique().tolist()
    policies = ordered_policies(available_policies)
    scenario_code_map = build_scenario_code_map(
        df_summary['scenario_id'].dropna().astype(str).unique().tolist()
    )

    palette = sns.color_palette('tab10', n_colors=max(len(policies), 1))
    color_map = {p: palette[i % len(palette)] for i, p in enumerate(policies)}

    n_scenarios = len(scenarios)
    fig, axes = plt.subplots(1, 2, figsize=(max(10, 2 * n_scenarios + 4), 6))
    fig.suptitle('Session Metrics: Retry & Turn Statistics by Scenario',
                 fontsize=14, fontweight='bold')

    x = np.arange(n_scenarios)
    width = 0.8 / max(len(policies), 1)

    for ax_idx, (metric_col, ylabel, title) in enumerate([
        ('session_mean_retries', 'Mean Retries / Session', 'Avg Retries per Session'),
        ('session_mean_turns',   'Mean Turns to Success', 'Avg Turns to Success'),
    ]):
        ax = axes[ax_idx]
        for p_idx, policy in enumerate(policies):
            values = []
            for scenario in scenarios:
                mask = (session_df['scenario_id'] == scenario) & \
                       (session_df['policy'] == policy)
                sub = session_df[mask][metric_col].dropna()
                values.append(float(sub.mean()) if not sub.empty else 0.0)
            offset = (p_idx - len(policies) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width,
                          label=policy_abbr(policy),
                          color=color_map[policy], alpha=0.85)
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f'{val:.2f}',
                        ha='center', va='bottom', fontsize=7, rotation=0
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [scenario_code_map.get(s, s) for s in scenarios], rotation=0
        )
        ax.set_ylabel(ylabel, fontsize=10, fontweight='bold')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    output_path = output_dir / '06_session_retry_metrics.png'
    save_figure_capped(fig, output_path)
    print(f'Saved: {output_path}')
    plt.close()


def plot_business_metrics_focus(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot business-focused metrics: Success Rate, Retry Efficiency, and Trade-offs.
    This chart emphasizes what matters for actual task completion, not just system throughput.
    """
    available_policies = df_summary['policy'].dropna().astype(
        str).unique().tolist()
    policies = ordered_policies(available_policies)
    palette = sns.color_palette('tab10', n_colors=max(len(policies), 1))
    color_map = {p: palette[idx % len(palette)]
                 for idx, p in enumerate(policies)}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Business Metrics: Success Rate & Retry Efficiency (Core Focus)',
                 fontsize=16, fontweight='bold')

    # 1. Success Rate by Policy (Primary Metric)
    ax = axes[0, 0]
    sr_data = df_summary.groupby('policy')['success_rate'].agg(['mean', 'std'])
    sr_data = sr_data.reindex(policies).dropna()
    sr_mean = sr_data['mean'].astype(float)  # already in percentage format
    sr_std = sr_data['std'].astype(float)
    sr_colors = [color_map[p] for p in sr_data.index]
    x = np.arange(len(sr_data.index))
    bars = ax.bar(x, sr_mean.to_numpy(), yerr=sr_std.to_numpy(),
                  color=sr_colors, alpha=0.8, capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels([policy_abbr(p) for p in sr_data.index], rotation=0)
    ax.set_ylabel('Success Rate (%)', fontsize=11, fontweight='bold')
    ax.set_title('Success Rate (Primary Metric)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim([0, 105])
    ax.grid(axis='y', alpha=0.3)
    # ax.axhline(y=70, color='orange', linestyle='--',
    #    linewidth=1, alpha=0.7, label='70% Target')
    for bar, val in zip(bars, sr_mean):
        ax.text(bar.get_x() + bar.get_width()/2., min(val + 0.5, 102),
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    ax.legend()

    # 2. Mean Retries per Session (Lower is Better)
    ax = axes[0, 1]
    session_df = df_summary.dropna(subset=['session_mean_retries'])
    if not session_df.empty:
        retry_data = session_df.groupby(
            'policy')['session_mean_retries'].agg(['mean', 'std'])
        retry_data = retry_data.reindex(
            [p for p in policies if p in retry_data.index]).dropna()
        retry_mean = retry_data['mean']
        retry_std = retry_data['std']
        retry_colors = [color_map[p] for p in retry_data.index]
        x = np.arange(len(retry_data.index))
        bars = ax.bar(x, retry_mean.to_numpy(), yerr=retry_std.to_numpy(),
                      color=retry_colors, alpha=0.8, capsize=5)
        ax.set_xticks(x)
        ax.set_xticklabels([policy_abbr(p)
                           for p in retry_data.index], rotation=0)
        ax.set_ylabel('Mean Retries / Session', fontsize=11, fontweight='bold')
        ax.set_title('Retry Overhead (Lower = More Efficient)',
                     fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, retry_mean):
            ax.text(bar.get_x() + bar.get_width()/2., val + 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    else:
        ax.text(0.5, 0.5, 'No session retry data available',
                ha='center', va='center', transform=ax.transAxes)

    # 3. Success Rate vs Mean Retries (Efficiency Scatter)
    ax = axes[1, 0]
    session_df = df_summary.dropna(subset=['session_mean_retries'])
    if not session_df.empty:
        for policy in policies:
            policy_df = session_df[session_df['policy'] == policy]
            if not policy_df.empty:
                sr = policy_df['success_rate'].astype(
                    float)  # already in percentage
                retries = policy_df['session_mean_retries']
                ax.scatter(retries, sr, label=policy_abbr(policy),
                           color=color_map[policy], s=100, alpha=0.7, edgecolors='black')
                # Add mean point
                ax.scatter(retries.mean(), sr.mean(), color=color_map[policy],
                           s=300, alpha=0.9, edgecolors='black', linewidths=2, marker='*')
        ax.set_xlabel('Mean Retries per Session',
                      fontsize=11, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=11, fontweight='bold')
        ax.set_title('Success Rate vs Retry Cost\n(Upper-Left Quadrant = Best)',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='best')
        ax.set_ylim([0, 105])
    else:
        ax.text(0.5, 0.5, 'No session retry data available',
                ha='center', va='center', transform=ax.transAxes)

    # 4. P95 Retries (Tail Performance)
    ax = axes[1, 1]
    session_df = df_summary.dropna(subset=['session_p95_retries'])
    if not session_df.empty:
        p95_data = session_df.groupby(
            'policy')['session_p95_retries'].agg(['mean', 'std'])
        p95_data = p95_data.reindex(
            [p for p in policies if p in p95_data.index]).dropna()
        p95_mean = p95_data['mean']
        p95_std = p95_data['std']
        p95_colors = [color_map[p] for p in p95_data.index]
        x = np.arange(len(p95_data.index))
        bars = ax.bar(x, p95_mean.to_numpy(), yerr=p95_std.to_numpy(),
                      color=p95_colors, alpha=0.8, capsize=5)
        ax.set_xticks(x)
        ax.set_xticklabels([policy_abbr(p)
                           for p in p95_data.index], rotation=0)
        ax.set_ylabel('P95 Retries / Session', fontsize=11, fontweight='bold')
        ax.set_title('P95 Retry Count (Tail Behavior)',
                     fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, p95_mean):
            ax.text(bar.get_x() + bar.get_width()/2., val + 0.05,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    else:
        ax.text(0.5, 0.5, 'No P95 retry data available',
                ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    output_path = output_dir / '07_business_metrics_focus.png'
    save_figure_capped(fig, output_path)
    print(f'Saved: {output_path}')
    plt.close()


def plot_success_rate_heatmap(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot success rate heatmap across policies and scenarios.
    Shows which policy works best in which scenario.
    """
    available_policies = df_summary['policy'].dropna().astype(
        str).unique().tolist()
    policies = ordered_policies(available_policies)
    scenarios = sorted(
        df_summary['scenario_id'].dropna().astype(str).unique().tolist())
    scenario_code_map = build_scenario_code_map(scenarios)

    # Build pivot table
    pivot_data = []
    for scenario in scenarios:
        row = []
        for policy in policies:
            mask = (df_summary['scenario_id'] == scenario) & (
                df_summary['policy'] == policy)
            sr = df_summary[mask]['success_rate'].astype(
                float)  # already in percentage
            row.append(sr.mean() if not sr.empty else 0.0)
        pivot_data.append(row)

    pivot_df = pd.DataFrame(pivot_data,
                            index=[scenario_code_map.get(
                                s, s) for s in scenarios],
                            columns=[policy_abbr(p) for p in policies])

    fig, ax = plt.subplots(
        figsize=(max(10, len(policies) * 1.2), max(6, len(scenarios) * 0.6)))
    sns.heatmap(pivot_df, annot=True, fmt='.1f', cmap='RdYlGn',
                vmin=0, vmax=100, cbar_kws={'label': 'Success Rate (%)'},
                linewidths=0.5, ax=ax)
    ax.set_title('Success Rate Heatmap by Policy × Scenario\n(Higher = Better)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Policy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Scenario', fontsize=12, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / '08_success_rate_heatmap.png'
    save_figure_capped(fig, output_path)
    print(f'Saved: {output_path}')
    plt.close()


def plot_retry_efficiency_comparison(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Compare retry efficiency: mean turns to success vs mean retries.
    Shows how efficiently each policy resolves sessions.
    """
    session_df = df_summary.dropna(
        subset=['session_mean_retries', 'session_mean_turns'])
    if session_df.empty:
        print("No session data for retry efficiency plot — skipping.")
        return

    available_policies = session_df['policy'].dropna().astype(
        str).unique().tolist()
    policies = ordered_policies(available_policies)
    scenarios = sorted(
        session_df['scenario_id'].dropna().astype(str).unique().tolist())
    scenario_code_map = build_scenario_code_map(scenarios)

    palette = sns.color_palette('tab10', n_colors=max(len(policies), 1))
    color_map = {p: palette[idx % len(palette)]
                 for idx, p in enumerate(policies)}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Retry Efficiency: Turns vs Retries per Successful Session',
                 fontsize=14, fontweight='bold')

    # 1. Mean Turns to Success (grouped by scenario)
    ax = axes[0]
    n_scenarios = len(scenarios)
    x = np.arange(n_scenarios)
    width = 0.8 / max(len(policies), 1)

    for p_idx, policy in enumerate(policies):
        values = []
        for scenario in scenarios:
            mask = (session_df['scenario_id'] == scenario) & (
                session_df['policy'] == policy)
            sub = session_df[mask]['session_mean_turns']
            values.append(float(sub.mean()) if not sub.empty else 0.0)
        offset = (p_idx - len(policies) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=policy_abbr(policy),
                      color=color_map[policy], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([scenario_code_map.get(s, s)
                       for s in scenarios], rotation=0)
    ax.set_ylabel('Mean Turns to Success', fontsize=11, fontweight='bold')
    ax.set_title('Avg Dialog Turns (Lower = Faster Resolution)',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')

    # 2. Overall efficiency score: Success Rate / (1 + Mean Retries)
    ax = axes[1]
    efficiency_scores = []
    policy_labels = []
    for policy in policies:
        policy_df = session_df[session_df['policy'] == policy]
        if not policy_df.empty:
            sr = policy_df['success_rate'].astype(
                float).mean()  # already in percentage
            retries = policy_df['session_mean_retries'].mean()
            # Efficiency = (success_rate / 100) / (1 + retries), higher is better
            efficiency = (sr / 100.0) / (1 + retries)
            efficiency_scores.append(efficiency)
            policy_labels.append(policy)

    if efficiency_scores:
        colors = [color_map[p] for p in policy_labels]
        x = np.arange(len(policy_labels))
        bars = ax.bar(x, efficiency_scores, color=colors, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([policy_abbr(p) for p in policy_labels], rotation=0)
        ax.set_ylabel('Efficiency Score', fontsize=11, fontweight='bold')
        ax.set_title('Overall Efficiency: (Success Rate / 100) / (1 + Retries)\n(Higher = Better)',
                     fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, efficiency_scores):
            ax.text(bar.get_x() + bar.get_width()/2., val + 0.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    output_path = output_dir / '09_retry_efficiency_comparison.png'
    save_figure_capped(fig, output_path)
    print(f'Saved: {output_path}')
    plt.close()


def plot_scenario_breakdown_business_metrics(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot success rate and retry metrics broken down by scenario.
    Shows how each policy performs in each specific scenario.
    Saves individual high-resolution plots to a subdirectory.
    """
    scenarios = sorted(
        df_summary['scenario_id'].dropna().astype(str).unique().tolist())
    if not scenarios:
        return

    available_policies = df_summary['policy'].dropna().astype(
        str).unique().tolist()
    policies = ordered_policies(available_policies)
    scenario_code_map = build_scenario_code_map(scenarios)

    palette = sns.color_palette('tab10', n_colors=max(len(policies), 1))
    color_map = {p: palette[idx % len(palette)]
                 for idx, p in enumerate(policies)}

    # Create subdirectory for individual scenario plots
    small_plots_dir = output_dir / "10_scenario_breakdown_business_metrics"
    small_plots_dir.mkdir(exist_ok=True)

    # Function to draw one scenario's metrics
    def draw_scenario_business_metrics(scenario: str, figsize: tuple = (12, 5)):
        """Draw success rate and retries for a single scenario."""
        scenario_df = df_summary[df_summary['scenario_id'] == scenario]
        scenario_code = scenario_code_map.get(scenario, scenario)

        fig, (ax_sr, ax_retry) = plt.subplots(1, 2, figsize=figsize)
        fig.suptitle(f'{scenario_code}: Success Rate & Retry Metrics',
                     fontsize=13, fontweight='bold')

        # Left subplot: Success Rate
        sr_data = []
        labels = []
        colors = []
        for policy in policies:
            policy_df = scenario_df[scenario_df['policy'] == policy]
            if not policy_df.empty:
                sr = policy_df['success_rate'].astype(float).mean()
                sr_data.append(sr)
                labels.append(policy_abbr(policy))
                colors.append(color_map[policy])

        if sr_data:
            x = np.arange(len(sr_data))
            bars = ax_sr.bar(x, sr_data, color=colors,
                             alpha=0.85, edgecolor='black', linewidth=1.5)
            ax_sr.set_xticks(x)
            ax_sr.set_xticklabels(labels, rotation=45, ha='right', fontsize=11)
            ax_sr.set_ylabel('Success Rate (%)',
                             fontsize=12, fontweight='bold')
            ax_sr.set_title('Success Rate by Policy',
                            fontsize=12, fontweight='bold')
            ax_sr.set_ylim([0, 105])
            ax_sr.grid(axis='y', alpha=0.3)
            # ax_sr.axhline(y=70, color='orange', linestyle='--',
            #               linewidth=2, alpha=0.7, label='70% Target')

            # Add value labels
            for bar, val in zip(bars, sr_data):
                ax_sr.text(bar.get_x() + bar.get_width()/2., val + 1.5,
                           f'{val:.0f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
            ax_sr.legend(fontsize=10)

        # Right subplot: Mean Retries
        session_data = df_summary[(df_summary['scenario_id'] == scenario) &
                                  (df_summary['session_mean_retries'].notna())]

        retry_data = []
        labels = []
        colors = []
        for policy in policies:
            policy_df = session_data[session_data['policy'] == policy]
            if not policy_df.empty:
                retries = policy_df['session_mean_retries'].astype(
                    float).mean()
                retry_data.append(retries)
                labels.append(policy_abbr(policy))
                colors.append(color_map[policy])

        if retry_data:
            x = np.arange(len(retry_data))
            bars = ax_retry.bar(x, retry_data, color=colors,
                                alpha=0.85, edgecolor='black', linewidth=1.5)
            ax_retry.set_xticks(x)
            ax_retry.set_xticklabels(
                labels, rotation=45, ha='right', fontsize=11)
            ax_retry.set_ylabel('Mean Retries / Session',
                                fontsize=12, fontweight='bold')
            ax_retry.set_title(
                'Retry Overhead by Policy (Lower = Better)', fontsize=12, fontweight='bold')
            ax_retry.grid(axis='y', alpha=0.3)

            # Add value labels
            for bar, val in zip(bars, retry_data):
                ax_retry.text(bar.get_x() + bar.get_width()/2., val + 0.03,
                              f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        else:
            ax_retry.text(0.5, 0.5, 'No retry data available',
                          ha='center', va='center', transform=ax_retry.transAxes, fontsize=11)

        return fig

    # Generate individual plots for each scenario
    for scenario in scenarios:
        try:
            fig = draw_scenario_business_metrics(scenario, figsize=(12, 5))
            scenario_filename = f"{scenario.replace('/', '_').replace(' ', '_')}.png"
            save_figure_capped(fig, small_plots_dir / scenario_filename)
            plt.close(fig)
            print(f"  Saved: {small_plots_dir / scenario_filename}")
        except Exception as e:
            print(f"  Error generating plot for {scenario}: {e}")
            plt.close('all')

    print(f"Saved per-scenario business metrics: {small_plots_dir}")


def plot_scenario_comprehensive_breakdown(df_summary: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot comprehensive metrics for each scenario and save individual subplots in subdirectories.
    Each scenario gets its own folder with 8 individual metric plots plus a combined figure.
    """
    scenarios = sorted(
        df_summary['scenario_id'].dropna().astype(str).unique().tolist())
    if not scenarios:
        return

    available_policies = df_summary['policy'].dropna().astype(
        str).unique().tolist()
    policies = ordered_policies(available_policies)
    scenario_code_map = build_scenario_code_map(scenarios)

    palette = sns.color_palette('tab10', n_colors=max(len(policies), 1))
    color_map = {p: palette[idx % len(palette)]
                 for idx, p in enumerate(policies)}

    # Create root subdirectory for comprehensive scenario plots
    small_plots_dir = output_dir / "11_scenario_comprehensive_breakdown"
    small_plots_dir.mkdir(exist_ok=True)

    def create_individual_plots(scenario: str, scenario_df: pd.DataFrame, scenario_code: str, scenario_dir: Path):
        """Create and save individual metric plots for a scenario."""
        x_pos = np.arange(len(policies))
        colors = [color_map[p] for p in policies]

        # 1. QPS
        fig, ax = plt.subplots(figsize=(11, 7))
        qps_data = [scenario_df[scenario_df['policy'] == p]['qps'].astype(float).mean()
                    if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        bars = ax.bar(x_pos, qps_data, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=11)
        ax.set_ylabel('QPS (req/sec)', fontsize=12, fontweight='bold')
        ax.set_title(f'{scenario_code}: Average QPS',
                     fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, qps_data):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., val + 1, f'{val:.0f}',
                        ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "01_qps.png")
        plt.close(fig)

        # 2. P95 Latency
        fig, ax = plt.subplots(figsize=(11, 7))
        p95_data = [scenario_df[scenario_df['policy'] == p]['rt_p95_ms'].astype(float).mean()
                    if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        bars = ax.bar(x_pos, p95_data, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=11)
        ax.set_ylabel('P95 Latency (ms)', fontsize=12, fontweight='bold')
        ax.set_title(f'{scenario_code}: Average P95 Latency',
                     fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, p95_data):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., val + 5, f'{val:.0f}',
                        ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "02_p95_latency.png")
        plt.close(fig)

        # 3. Success Rate
        fig, ax = plt.subplots(figsize=(11, 7))
        sr_data = [scenario_df[scenario_df['policy'] == p]['success_rate'].astype(float).mean()
                   if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        sr_std = [scenario_df[scenario_df['policy'] == p]['success_rate'].astype(float).std()
                  if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        bars = ax.bar(x_pos, sr_data, yerr=sr_std, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=1.5, capsize=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=11)
        ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'{scenario_code}: Success Rate',
                     fontsize=13, fontweight='bold')
        ax.set_ylim([0, 105])
        # ax.axhline(y=70, color='orange', linestyle='--',
        #            linewidth=1.5, alpha=0.6, label='70% target')
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=11)
        for bar, val in zip(bars, sr_data):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., val + 1, f'{val:.0f}%',
                        ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "03_success_rate.png")
        plt.close(fig)

        # 4. Mean Retries
        fig, ax = plt.subplots(figsize=(11, 7))
        retry_data = [scenario_df[scenario_df['policy'] == p]['session_mean_retries'].astype(float).mean()
                      if (not scenario_df[scenario_df['policy'] == p].empty and
                          scenario_df[scenario_df['policy'] == p]['session_mean_retries'].notna().any()) else 0
                      for p in policies]
        if any(retry_data):
            bars = ax.bar(x_pos, retry_data, color=colors,
                          alpha=0.85, edgecolor='black', linewidth=1.5)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([policy_abbr(p) for p in policies],
                               rotation=45, ha='right', fontsize=11)
            ax.set_ylabel('Mean Retries', fontsize=12, fontweight='bold')
            ax.set_title(f'{scenario_code}: Mean Retries per Session',
                         fontsize=13, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            for bar, val in zip(bars, retry_data):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., val + 0.02, f'{val:.2f}',
                            ha='center', va='bottom', fontsize=10)
        else:
            ax.text(0.5, 0.5, 'No retry data available', ha='center', va='center',
                    fontsize=12, transform=ax.transAxes)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "04_mean_retries.png")
        plt.close(fig)

        # 5. Request Distribution
        fig, ax = plt.subplots(figsize=(11, 7))
        fast_ratios = [scenario_df[scenario_df['policy'] == p]['worker_fast_ratio'].astype(float).mean()
                       if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        slow_ratios = [scenario_df[scenario_df['policy'] == p]['worker_slow_ratio'].astype(float).mean()
                       if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        x = np.arange(len(policies))
        width = 0.6
        ax.bar(x, fast_ratios, width, label='Fast Worker',
               color='#2ca02c', alpha=0.85, edgecolor='black', linewidth=1.5)
        ax.bar(x, slow_ratios, width, bottom=fast_ratios, label='Slow Worker',
               color='#d62728', alpha=0.85, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Request Ratio', fontsize=12, fontweight='bold')
        ax.set_title(f'{scenario_code}: Request Distribution',
                     fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=11)
        ax.legend(fontsize=11, loc='upper right')
        ax.set_ylim([0, 1.0])
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "05_request_distribution.png")
        plt.close(fig)

        # 6. QPS vs Success Rate
        fig, ax = plt.subplots(figsize=(11, 7))
        for policy in policies:
            policy_df = scenario_df[scenario_df['policy'] == policy]
            if not policy_df.empty:
                sr = policy_df['success_rate'].astype(float).mean()
                qps = policy_df['qps'].astype(float).mean()
                ax.scatter(qps, sr, s=350, color=color_map[policy], alpha=0.7,
                           edgecolors='black', linewidth=2, label=policy_abbr(policy))
        ax.set_xlabel('QPS (req/sec)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'{scenario_code}: QPS vs Success Rate',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        ax.legend(fontsize=11)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "06_qps_vs_sr.png")
        plt.close(fig)

        # 7. Success Rate vs Retries
        fig, ax = plt.subplots(figsize=(11, 7))
        for policy in policies:
            policy_df = scenario_df[scenario_df['policy'] == policy]
            if not policy_df.empty and policy_df['session_mean_retries'].notna().any():
                sr = policy_df['success_rate'].astype(float).mean()
                retries = policy_df['session_mean_retries'].astype(
                    float).mean()
                ax.scatter(retries, sr, s=350, color=color_map[policy], alpha=0.7,
                           edgecolors='black', linewidth=2, label=policy_abbr(policy))
        ax.set_xlabel('Mean Retries / Session', fontsize=12, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'{scenario_code}: Success Rate vs Retries\n(Upper-Left = Best)',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        ax.legend(fontsize=11)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "07_sr_vs_retries.png")
        plt.close(fig)

        # 8. Mean Turns to Success
        fig, ax = plt.subplots(figsize=(11, 7))
        turns_data = [scenario_df[scenario_df['policy'] == p]['session_mean_turns'].astype(float).mean()
                      if (not scenario_df[scenario_df['policy'] == p].empty and
                          scenario_df[scenario_df['policy'] == p]['session_mean_turns'].notna().any()) else 0
                      for p in policies]
        if any(turns_data):
            bars = ax.bar(x_pos, turns_data, color=colors,
                          alpha=0.85, edgecolor='black', linewidth=1.5)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([policy_abbr(p) for p in policies],
                               rotation=45, ha='right', fontsize=11)
            ax.set_ylabel('Mean Turns', fontsize=12, fontweight='bold')
            ax.set_title(f'{scenario_code}: Mean Turns to Success',
                         fontsize=13, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            for bar, val in zip(bars, turns_data):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., val + 0.05, f'{val:.2f}',
                            ha='center', va='bottom', fontsize=10)
        else:
            ax.text(0.5, 0.5, 'No turns data available', ha='center', va='center',
                    fontsize=12, transform=ax.transAxes)
        plt.tight_layout()
        save_figure_capped(fig, scenario_dir / "08_mean_turns.png")
        plt.close(fig)

    def draw_comprehensive_scenario_metrics(scenario: str):
        """Draw all 8 metrics in one comprehensive figure."""
        scenario_df = df_summary[df_summary['scenario_id'] == scenario]
        scenario_code = scenario_code_map.get(scenario, scenario)

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

        fig.suptitle(f'Scenario {scenario_code}: Comprehensive Metrics Breakdown',
                     fontsize=14, fontweight='bold', y=0.98)

        x_pos = np.arange(len(policies))
        colors = [color_map[p] for p in policies]

        # 1. QPS (top-left)
        ax = fig.add_subplot(gs[0, 0])
        qps_data = [scenario_df[scenario_df['policy'] == p]['qps'].astype(float).mean()
                    if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        bars = ax.bar(x_pos, qps_data, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('QPS (req/sec)', fontsize=10, fontweight='bold')
        ax.set_title('Avg QPS', fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # 2. P95 Latency (top-middle)
        ax = fig.add_subplot(gs[0, 1])
        p95_data = [scenario_df[scenario_df['policy'] == p]['rt_p95_ms'].astype(float).mean()
                    if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        bars = ax.bar(x_pos, p95_data, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('P95 Latency (ms)', fontsize=10, fontweight='bold')
        ax.set_title('Avg P95 Latency', fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # 3. Success Rate (top-right)
        ax = fig.add_subplot(gs[0, 2])
        sr_data = [scenario_df[scenario_df['policy'] == p]['success_rate'].astype(float).mean()
                   if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        bars = ax.bar(x_pos, sr_data, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Success Rate (%)', fontsize=10, fontweight='bold')
        ax.set_title('Success Rate', fontsize=11, fontweight='bold')
        ax.set_ylim([0, 105])
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=70, color='orange', linestyle='--',
                   linewidth=1.5, alpha=0.6)

        # 4. Mean Retries (middle-left)
        ax = fig.add_subplot(gs[1, 0])
        retry_data = [scenario_df[scenario_df['policy'] == p]['session_mean_retries'].astype(float).mean()
                      if (not scenario_df[scenario_df['policy'] == p].empty and
                          scenario_df[scenario_df['policy'] == p]['session_mean_retries'].notna().any()) else 0
                      for p in policies]
        if any(retry_data):
            bars = ax.bar(x_pos, retry_data, color=colors,
                          alpha=0.85, edgecolor='black', linewidth=1)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([policy_abbr(p) for p in policies],
                               rotation=45, ha='right', fontsize=9)
            ax.set_ylabel('Mean Retries', fontsize=10, fontweight='bold')
            ax.set_title('Mean Retries / Session',
                         fontsize=11, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No retry data', ha='center',
                    va='center', transform=ax.transAxes)

        # 5. Request Distribution (middle-middle & middle-right)
        ax = fig.add_subplot(gs[1, 1:])
        fast_ratios = [scenario_df[scenario_df['policy'] == p]['worker_fast_ratio'].astype(float).mean()
                       if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        slow_ratios = [scenario_df[scenario_df['policy'] == p]['worker_slow_ratio'].astype(float).mean()
                       if not scenario_df[scenario_df['policy'] == p].empty else 0 for p in policies]
        x = np.arange(len(policies))
        width = 0.6
        ax.bar(x, fast_ratios, width, label='Fast Worker',
               color='#2ca02c', alpha=0.85, edgecolor='black', linewidth=1)
        ax.bar(x, slow_ratios, width, bottom=fast_ratios, label='Slow Worker',
               color='#d62728', alpha=0.85, edgecolor='black', linewidth=1)
        ax.set_ylabel('Request Ratio', fontsize=10, fontweight='bold')
        ax.set_title('Request Distribution (Fast/Slow Worker)',
                     fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([policy_abbr(p) for p in policies],
                           rotation=45, ha='right', fontsize=9)
        ax.legend(fontsize=10, loc='upper right')
        ax.set_ylim([0, 1.0])
        ax.grid(axis='y', alpha=0.3)

        # 6. QPS vs Success Rate (bottom-left)
        ax = fig.add_subplot(gs[2, 0])
        for policy in policies:
            policy_df = scenario_df[scenario_df['policy'] == policy]
            if not policy_df.empty:
                sr = policy_df['success_rate'].astype(float).mean()
                qps = policy_df['qps'].astype(float).mean()
                ax.scatter(
                    qps, sr, s=200, color=color_map[policy], alpha=0.7, edgecolors='black', linewidth=1.5)
        ax.set_xlabel('QPS (req/sec)', fontsize=10, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=10, fontweight='bold')
        ax.set_title('QPS vs Success Rate', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])

        # 7. Success Rate vs Retries (bottom-middle)
        ax = fig.add_subplot(gs[2, 1])
        for policy in policies:
            policy_df = scenario_df[scenario_df['policy'] == policy]
            if not policy_df.empty and policy_df['session_mean_retries'].notna().any():
                sr = policy_df['success_rate'].astype(float).mean()
                retries = policy_df['session_mean_retries'].astype(
                    float).mean()
                ax.scatter(
                    retries, sr, s=200, color=color_map[policy], alpha=0.7, edgecolors='black', linewidth=1.5)
        ax.set_xlabel('Mean Retries / Session', fontsize=10, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=10, fontweight='bold')
        ax.set_title('Success Rate vs Retries\n(Upper-Left = Best)',
                     fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])

        # 8. Mean Turns to Success (bottom-right)
        ax = fig.add_subplot(gs[2, 2])
        turns_data = [scenario_df[scenario_df['policy'] == p]['session_mean_turns'].astype(float).mean()
                      if (not scenario_df[scenario_df['policy'] == p].empty and
                          scenario_df[scenario_df['policy'] == p]['session_mean_turns'].notna().any()) else 0
                      for p in policies]
        if any(turns_data):
            bars = ax.bar(x_pos, turns_data, color=colors,
                          alpha=0.85, edgecolor='black', linewidth=1)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([policy_abbr(p) for p in policies],
                               rotation=45, ha='right', fontsize=9)
            ax.set_ylabel('Mean Turns', fontsize=10, fontweight='bold')
            ax.set_title('Mean Turns to Success',
                         fontsize=11, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No turns data', ha='center',
                    va='center', transform=ax.transAxes)

        return fig

    # Generate plots for each scenario
    for scenario in scenarios:
        try:
            scenario_df = df_summary[df_summary['scenario_id'] == scenario]
            scenario_code = scenario_code_map.get(scenario, scenario)

            # Create scenario-specific subdirectory
            scenario_dir = small_plots_dir / \
                scenario.replace('/', '_').replace(' ', '_')
            scenario_dir.mkdir(exist_ok=True)

            # Save individual metric plots
            create_individual_plots(
                scenario, scenario_df, scenario_code, scenario_dir)

            # Also save combined comprehensive figure
            fig = draw_comprehensive_scenario_metrics(scenario)
            scenario_filename = f"{scenario.replace('/', '_').replace(' ', '_')}_combined.png"
            save_figure_capped(fig, scenario_dir / scenario_filename)
            plt.close(fig)

            print(
                f"  Saved comprehensive plots for {scenario_code} to {scenario_dir}/")
        except Exception as e:
            print(f"  Error generating plots for {scenario}: {e}")
            plt.close('all')

    print(
        f"Saved comprehensive scenario breakdowns with individual metrics: {small_plots_dir}")


def print_summary_stats(df_summary: pd.DataFrame, df_scenario: pd.DataFrame) -> None:
    """Print summary statistics."""
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY STATISTICS")
    print("="*60)

    print("\n📊 Overall Performance by Policy:")
    print("-" * 60)
    policy_stats = df_summary.groupby('policy').agg({
        'qps': ['mean', 'std'],
        'rt_p95_ms': ['mean', 'std'],
        'success_rate': ['mean', 'std'],
        'worker_fast_ratio': 'mean'
    })
    available_policies = ordered_policies(policy_stats.index.tolist())
    for policy in available_policies:
        if policy in policy_stats.index:
            stats = policy_stats.loc[policy]
            sr_mean_raw = stats[('success_rate', 'mean')]
            sr_std_raw = stats[('success_rate', 'std')]
            if isinstance(sr_mean_raw, pd.Series):
                sr_mean_raw = sr_mean_raw.iloc[0]
            if isinstance(sr_std_raw, pd.Series):
                sr_std_raw = sr_std_raw.iloc[0]
            sr_mean = float(sr_mean_raw)
            sr_std = float(sr_std_raw)
            if sr_mean <= 1.5:
                sr_mean *= 100
                sr_std *= 100
            print(f"\n{policy.upper()}:")
            print(
                f"  QPS: {stats[('qps', 'mean')]:.1f} ± {stats[('qps', 'std')]:.1f} req/sec")
            print(
                f"  P95 Latency: {stats[('rt_p95_ms', 'mean')]:.0f} ± {stats[('rt_p95_ms', 'std')]:.0f} ms")
            print(
                f"  Success Rate: {sr_mean:.1f} ± {sr_std:.1f}%")
            print(
                f"  Fast Worker Ratio: {stats[('worker_fast_ratio', 'mean')]:.1%}")

    print("\n" + "-" * 60)
    print("🎯 LUCB Improvement Summary by Scenario:")
    print("-" * 60)
    for _, row in df_scenario.iterrows():
        scenario = row['scenario_id']
        qps_imp = row['qps_improvement_pct']
        p95_imp = row['p95_improvement_pct']
        focus_set = row['focus_baseline_set'] if 'focus_baseline_set' in row else 'unknown'
        print(f"\n{scenario}:")
        print(f"  Focus Baselines: {focus_set}")
        print(f"  QPS Improvement: {qps_imp:+.1f}%")
        print(f"  P95 Latency Improvement: {p95_imp:+.1f}%")
        print(f"  QPS Win Rate: {row['qps_win_rate']:.1f}%")
        print(f"  P95 Win Rate: {row['p95_win_rate']:.1f}%")

    session_df = df_summary.dropna(subset=['session_mean_retries'])
    if not session_df.empty:
        print("\n" + "-" * 60)
        print("🔄 Session / Retry Statistics (session scenarios only):")
        print("-" * 60)
        session_stats = session_df.groupby('policy').agg(
            mean_retries=('session_mean_retries', 'mean'),
            p95_retries=('session_p95_retries', 'mean'),
            mean_turns=('session_mean_turns', 'mean'),
        )
        for policy in ordered_policies(session_stats.index.tolist()):
            if policy in session_stats.index:
                s = session_stats.loc[policy]
                print(f"\n{policy.upper()}:")
                print(f"  Mean Retries/Session : {s['mean_retries']:.3f}")
                print(f"  P95  Retries/Session : {s['p95_retries']:.2f}")
                print(f"  Mean Turns to Success: {s['mean_turns']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize batch experiment results")
    parser.add_argument(
        "--summary",
        default=None,
        help="Path to summary.csv (default: latest results/batch_*/summary.csv)",
    )
    parser.add_argument(
        "--output",
        default=None,
        type=str,
        help="Output directory for figures (default: ./figures)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    output_dir = Path(args.output) if args.output else project_root / "figures"
    output_dir.mkdir(exist_ok=True)

    try:
        summary_csv, delta_csv, scenario_csv = resolve_latest_summary(
            project_root, args.summary)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    print(f"📂 Loading results from: {summary_csv.parent}")
    df_summary = read_csv(summary_csv)
    df_delta = read_csv(delta_csv)
    df_scenario = read_csv(scenario_csv)

    print("📈 Generating visualizations...")
    print(f"💾 Output directory: {output_dir.absolute()}")

    write_alias_maps(
        output_dir,
        df_summary['policy'].dropna().astype(str).unique().tolist(),
        df_summary['scenario_id'].dropna().astype(str).unique().tolist(),
    )

    # Generate visualizations - Business metrics first (more important)
    print("\n📊 Generating business-focused visualizations...")
    plot_business_metrics_focus(df_summary, output_dir)
    plot_success_rate_heatmap(df_summary, output_dir)
    plot_retry_efficiency_comparison(df_summary, output_dir)
    plot_scenario_breakdown_business_metrics(df_summary, output_dir)
    plot_scenario_comprehensive_breakdown(df_summary, output_dir)

    print("\n📈 Generating technical performance visualizations...")
    plot_performance_comparison(df_summary, output_dir)
    plot_scenario_improvements(df_scenario, output_dir)
    plot_delta_heatmap(df_delta, output_dir)
    plot_per_scenario_breakdown(df_summary, output_dir)
    plot_session_metrics(df_summary, output_dir)

    print_summary_stats(df_summary, df_scenario)

    print("\n" + "="*60)
    print("✅ All visualizations generated successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
