"""Create RQ3 Likert plots and aggregated tables.

Usage:
    python rq3_plots.py /path/to/Survey.csv --output-dir results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


DIFFICULTY_MAP = [
    ("Easy", "Q8", "Q9"),
    ("Medium", "Q11", "Q10"),
    ("Hard", "Q13", "Q12"),
]
ALL_QUESTIONS = [1, 2, 3, 4, 5, 7, 8]
REVERSE_CODED_Q = 5
LIKERT_MIN, LIKERT_MAX = 1, 7
LIKERT_LABELS = [
    "Strongly disagree",
    "Disagree",
    "Somewhat disagree",
    "Neither agree nor disagree",
    "Somewhat agree",
    "Agree",
    "Strongly agree",
]
COLORS = {
    "Strongly disagree": "#d95f82",
    "Disagree": "#e7a3b2",
    "Somewhat disagree": "#f3d6dc",
    "Neither agree nor disagree": "#d9d9d9",
    "Somewhat agree": "#c7cbe9",
    "Agree": "#9fa8e0",
    "Strongly agree": "#6f7fd8",
}
UNQUALIFIED_IPS = {
    "68.235.46.85", "58.200.129.217", "114.241.81.183",
    "166.111.185.186", "219.142.99.1", "108.7.200.108", "64.228.77.63",
}


def build_long_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[~df["IPAddress"].isin(UNQUALIFIED_IPS)]
    records = []
    for difficulty, control_prefix, treatment_prefix in DIFFICULTY_MAP:
        for question in ALL_QUESTIONS:
            control_col = f"{control_prefix}_{question}"
            treatment_col = f"{treatment_prefix}_{question}"
            if control_col not in df or treatment_col not in df:
                continue
            control = pd.to_numeric(df[control_col], errors="coerce").to_numpy()
            treatment = pd.to_numeric(df[treatment_col], errors="coerce").to_numpy()
            if question == REVERSE_CODED_Q:
                control = (LIKERT_MAX + LIKERT_MIN) - control
                treatment = (LIKERT_MAX + LIKERT_MIN) - treatment
            for participant, (control_score, treatment_score) in enumerate(
                zip(control, treatment)
            ):
                records.append({
                    "participant": participant,
                    "difficulty": difficulty,
                    "question": question,
                    "control": control_score,
                    "treatment": treatment_score,
                })
    return pd.DataFrame(records)


def build_agg_table(long_df: pd.DataFrame, difficulty: str, condition: str) -> pd.DataFrame:
    subset = long_df[long_df["difficulty"] == difficulty]
    rows = []
    for question in ALL_QUESTIONS:
        scores = subset.loc[subset["question"] == question, condition].dropna()
        rows.append({
            label: (scores == value).mean()
            for value, label in enumerate(LIKERT_LABELS, start=1)
        })
    return pd.DataFrame(rows, index=[f"Q{q}" for q in ALL_QUESTIONS]).fillna(0)


def add_summary_columns(table: pd.DataFrame) -> pd.DataFrame:
    table = (table * 100).round(2)
    table["Negative (%)"] = table[["Strongly disagree", "Disagree", "Somewhat disagree"]].sum(axis=1)
    table["Neutral (%)"] = table[["Neither agree nor disagree"]].sum(axis=1)
    table["Positive (%)"] = table[["Somewhat agree", "Agree", "Strongly agree"]].sum(axis=1)
    return table


def plot_likert(ax, table: pd.DataFrame, title: str) -> None:
    y = np.arange(len(table))
    neutral = table["Neither agree nor disagree"].to_numpy()
    negative = ["Strongly disagree", "Disagree", "Somewhat disagree"]
    positive = ["Somewhat agree", "Agree", "Strongly agree"]

    left = -(neutral / 2)
    for label in reversed(negative):
        values = -table[label].to_numpy()
        ax.barh(y, values, left=left, color=COLORS[label], edgecolor="none")
        left += values
    ax.barh(y, neutral, left=-(neutral / 2), color=COLORS["Neither agree nor disagree"], edgecolor="none")
    left = neutral / 2
    for label in positive:
        values = table[label].to_numpy()
        ax.barh(y, values, left=left, color=COLORS[label], edgecolor="none")
        left += values

    ax.set_yticks(y, [f"Q{q}{'*' if q == REVERSE_CODED_Q else ''}" for q in ALL_QUESTIONS])
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -.5, 0, .5, 1], [100, 50, 0, 50, 100])
    ax.axvline(0, color="black", linewidth=1)
    ax.grid(axis="x", alpha=0.12)
    ax.set_title(title, fontsize=11, fontweight="bold")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="Qualtrics survey CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    long_df = build_long_data(args.data)
    tables = {
        (difficulty, condition): build_agg_table(long_df, difficulty, condition)
        for difficulty, _, _ in DIFFICULTY_MAP
        for condition in ("control", "treatment")
    }
    with pd.ExcelWriter(args.output_dir / "aggregated_likert_tables.xlsx") as writer:
        for (difficulty, condition), table in tables.items():
            add_summary_columns(table.copy()).to_excel(
                writer, sheet_name=f"{difficulty[:3]}_{condition[:5]}"
            )

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True, sharey=True)
    for row, (difficulty, _, _) in enumerate(DIFFICULTY_MAP):
        plot_likert(axes[row, 0], tables[(difficulty, "control")], f"{difficulty} – Control")
        plot_likert(axes[row, 1], tables[(difficulty, "treatment")], f"{difficulty} – Treatment")
    handles = [patches.Patch(color=COLORS[label], label=label) for label in LIKERT_LABELS]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8)
    fig.supxlabel("Percentage (%)")
    fig.supylabel("Survey Questions")
    fig.text(0.5, 0.01, "* Q5 is reverse-coded", ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(args.output_dir / "rq3_likert_grid.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tables and plot to {args.output_dir}")


if __name__ == "__main__":
    main()
