"""Statistical analysis for the RQ3 survey.

Usage:
    python rq3_analysis.py /path/to/Survey.csv --output-dir results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DIFFICULTY_MAP = [
    ("Easy", "Q8", "Q9"),
    ("Medium", "Q11", "Q10"),
    ("Hard", "Q13", "Q12"),
]
ALL_QUESTIONS = [1, 2, 3, 4, 5, 7, 8]
H1_QUESTIONS = [1, 2, 3]
H2_QUESTIONS = [4, 5, 7, 8]
REVERSE_CODED_Q = 5
LIKERT_MIN = 1
LIKERT_MAX = 7
UNQUALIFIED_IPS = {
    "68.235.46.85",
    "58.200.129.217",
    "114.241.81.183",
    "166.111.185.186",
    "219.142.99.1",
    "108.7.200.108",
    "64.228.77.63",
}


def load_survey(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "IPAddress" not in df.columns:
        raise ValueError("The survey data must contain an IPAddress column.")
    return df[~df["IPAddress"].isin(UNQUALIFIED_IPS)].copy()


def build_long_data(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for difficulty, control_prefix, treatment_prefix in DIFFICULTY_MAP:
        for question in ALL_QUESTIONS:
            control_col = f"{control_prefix}_{question}"
            treatment_col = f"{treatment_prefix}_{question}"
            missing = {control_col, treatment_col} - set(df.columns)
            if missing:
                print(f"Skipping missing column(s): {', '.join(sorted(missing))}")
                continue

            control = pd.to_numeric(df[control_col], errors="coerce").to_numpy()
            treatment = pd.to_numeric(df[treatment_col], errors="coerce").to_numpy()
            if question == REVERSE_CODED_Q:
                control = (LIKERT_MAX + LIKERT_MIN) - control
                treatment = (LIKERT_MAX + LIKERT_MIN) - treatment

            for participant, (control_score, treatment_score) in enumerate(
                zip(control, treatment)
            ):
                records.append(
                    {
                        "participant": participant,
                        "difficulty": difficulty,
                        "question": question,
                        "control": control_score,
                        "treatment": treatment_score,
                    }
                )
    return pd.DataFrame(records)


def holm_correct(p_values: list[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, (index, p_value) in enumerate(indexed):
        running_max = max(running_max, p_value * (len(p_values) - rank))
        adjusted[index] = min(running_max, 1.0)
    return adjusted


def rank_biserial_paired(treatment: np.ndarray, control: np.ndarray) -> float:
    differences = treatment - control
    differences = differences[differences != 0]
    if len(differences) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(differences))
    positive = ranks[differences > 0].sum()
    negative = ranks[differences < 0].sum()
    return float((positive - negative) / (positive + negative))


def effect_magnitude(value: float) -> str:
    value = abs(value)
    if value < 0.1:
        return "negligible"
    if value < 0.3:
        return "small"
    if value < 0.5:
        return "medium"
    return "large"


def run_wilcoxon_family(
    long_df: pd.DataFrame, questions: list[int], hypothesis: str
) -> pd.DataFrame:
    results = []
    for difficulty, _, _ in DIFFICULTY_MAP:
        for question in questions:
            subset = long_df[
                (long_df["difficulty"] == difficulty)
                & (long_df["question"] == question)
            ].dropna(subset=["control", "treatment"])
            control = subset["control"].to_numpy()
            treatment = subset["treatment"].to_numpy()
            if len(control) == 0:
                continue
            try:
                statistic, p_value = stats.wilcoxon(
                    treatment, control, alternative="greater"
                )
            except ValueError as error:
                print(f"Skipping {difficulty} Q{question}: {error}")
                continue
            effect = rank_biserial_paired(treatment, control)
            results.append(
                {
                    "hypothesis": hypothesis,
                    "difficulty": difficulty,
                    "question": f"Q{question}",
                    "n": len(control),
                    "W_stat": statistic,
                    "p_raw": p_value,
                    "rank_biserial": effect,
                    "magnitude": effect_magnitude(effect),
                }
            )

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df["p_adjusted"] = holm_correct(result_df["p_raw"].tolist())
        result_df["significant"] = result_df["p_adjusted"] < 0.05
    return result_df


def run_friedman(long_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for condition in ("control", "treatment"):
        for question in ALL_QUESTIONS:
            groups = []
            for difficulty, _, _ in DIFFICULTY_MAP:
                values = long_df[
                    (long_df["difficulty"] == difficulty)
                    & (long_df["question"] == question)
                ][condition].to_numpy()
                groups.append(values)
            if not groups or len({len(group) for group in groups}) != 1:
                continue
            stacked = np.column_stack(groups)
            stacked = stacked[~np.isnan(stacked).any(axis=1)]
            if len(stacked) < 10:
                continue
            statistic, p_value = stats.friedmanchisquare(*stacked.T)
            kendalls_w = statistic / (len(stacked) * 2)
            results.append(
                {
                    "condition": condition,
                    "question": f"Q{question}",
                    "n": len(stacked),
                    "chi2": statistic,
                    "p_raw": p_value,
                    "kendalls_w": kendalls_w,
                    "magnitude": effect_magnitude(kendalls_w),
                }
            )

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df["p_adjusted"] = result_df.groupby("condition")["p_raw"].transform(
            lambda values: holm_correct(values.tolist())
        )
        result_df["significant"] = result_df["p_adjusted"] < 0.05
    return result_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="Qualtrics survey CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    long_df = build_long_data(load_survey(args.data))
    h1 = run_wilcoxon_family(long_df, H1_QUESTIONS, "H1")
    h2 = run_wilcoxon_family(long_df, H2_QUESTIONS, "H2")
    wilcoxon = pd.concat([h1, h2], ignore_index=True)
    friedman = run_friedman(long_df)

    long_df.to_csv(args.output_dir / "rq3_long_data.csv", index=False)
    wilcoxon.to_csv(args.output_dir / "rq3_wilcoxon_results.csv", index=False)
    friedman.to_csv(args.output_dir / "rq3_friedman_results.csv", index=False)
    print(f"Saved analysis results to {args.output_dir}")


if __name__ == "__main__":
    main()
