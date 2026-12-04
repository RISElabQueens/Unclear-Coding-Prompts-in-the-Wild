"""Two-stage RQ2 statistical analysis.

Usage:
    python rq2_analysis.py /path/to/RQ2_results.xlsx --output-dir results
"""

from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import pandas as pd


CHARACTERISTICS = [
    "claim vague/ambiguous",
    "clarification questions",
    "signal confidence",
    "declare assumption/shared context",
    "multiple interpretations/alternatives",
    "indicate limitations",
    "Indicate Generality/Flexibility ",
    "Self-correction/recovery/feedback",
]
VALID_CODES = {0, 1, 2}
ALPHA = 0.05


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Return the exact two-sided McNemar p-value."""
    n = b + c
    if n == 0:
        return 1.0
    lower_tail = sum(comb(n, i) * 0.5**n for i in range(min(b, c) + 1))
    return min(1.0, 2 * lower_tail)


def mcnemar_counts(gpt: pd.Series, gemini: pd.Series) -> tuple[int, int, int, int]:
    """Return paired 2x2 counts (a, b, c, d)."""
    a = ((gpt == 0) & (gemini == 0)).sum()
    b = ((gpt == 1) & (gemini == 0)).sum()
    c = ((gpt == 0) & (gemini == 1)).sum()
    d = ((gpt == 1) & (gemini == 1)).sum()
    return int(a), int(b), int(c), int(d)


def holm_bonferroni(p_values: list[float]) -> tuple[list[float], list[float], list[int]]:
    """Return adjusted p-values, step-down thresholds, and ranks."""
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    thresholds = [0.0] * len(p_values)
    ranks = [0] * len(p_values)
    running_max = 0.0

    for rank, (original_index, p_value) in enumerate(indexed, start=1):
        multiplier = len(p_values) - rank + 1
        running_max = max(running_max, multiplier * p_value)
        adjusted[original_index] = min(1.0, running_max)
        thresholds[original_index] = ALPHA / multiplier
        ranks[original_index] = rank
    return adjusted, thresholds, ranks


def significance_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def find_gemini_column(df: pd.DataFrame, characteristic: str) -> str:
    """Find the Gemini counterpart without relying only on pandas' .1 suffix."""
    candidates = [
        f"{characteristic}.1",
        f"{characteristic} Gemini",
        f"Gemini {characteristic}",
    ]
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Could not find Gemini column for '{characteristic}'. "
        f"Expected one of: {', '.join(candidates)}"
    )


def clean_pair(df: pd.DataFrame, gpt_column: str, gemini_column: str) -> pd.DataFrame:
    pair = df[[gpt_column, gemini_column]].copy()
    pair[gpt_column] = pd.to_numeric(pair[gpt_column], errors="coerce")
    pair[gemini_column] = pd.to_numeric(pair[gemini_column], errors="coerce")
    pair = pair.dropna()
    invalid_gpt = set(pair[gpt_column].unique()) - VALID_CODES
    invalid_gemini = set(pair[gemini_column].unique()) - VALID_CODES
    if invalid_gpt or invalid_gemini:
        raise ValueError(
            f"Unexpected values in {gpt_column}/{gemini_column}: "
            f"GPT invalid={invalid_gpt}, Gemini invalid={invalid_gemini}"
        )
    return pair


def direction(b: int, c: int, explicit: bool = False) -> str:
    if b == c:
        return "No direction"
    if explicit:
        return "GPT more explicit" if b > c else "Gemini more explicit"
    return "GPT > Gemini" if b > c else "Gemini > GPT"


def build_results(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for characteristic in CHARACTERISTICS:
        if characteristic not in df.columns:
            raise ValueError(f"Missing GPT column: '{characteristic}'")
        gemini_column = find_gemini_column(df, characteristic)
        pair = clean_pair(df, characteristic, gemini_column)

        # Stage 1: characteristic present versus absent.
        gpt_present = pair[characteristic].isin([1, 2]).astype(int)
        gemini_present = pair[gemini_column].isin([1, 2]).astype(int)
        a, b, c, d = mcnemar_counts(gpt_present, gemini_present)
        results.append(
            {
                "test": "presence_absence",
                "characteristic": characteristic.strip(),
                "n": len(pair),
                "both_no_a": a,
                "gpt_yes_gemini_no_b": b,
                "gpt_no_gemini_yes_c": c,
                "both_yes_d": d,
                "gpt_rate": gpt_present.mean(),
                "gemini_rate": gemini_present.mean(),
                "direction": direction(b, c),
                "p_raw": exact_mcnemar_pvalue(b, c),
            }
        )

        # Stage 2: implicit versus explicit, conditional on both being present.
        present = pair[
            pair[characteristic].isin([1, 2])
            & pair[gemini_column].isin([1, 2])
        ]
        gpt_explicit = (present[characteristic] == 2).astype(int)
        gemini_explicit = (present[gemini_column] == 2).astype(int)
        a, b, c, d = mcnemar_counts(gpt_explicit, gemini_explicit)
        results.append(
            {
                "test": "implicit_explicit",
                "characteristic": characteristic.strip(),
                "n": len(present),
                "both_implicit_a": a,
                "gpt_explicit_gemini_implicit_b": b,
                "gpt_implicit_gemini_explicit_c": c,
                "both_explicit_d": d,
                "gpt_rate": gpt_explicit.mean() if len(present) else None,
                "gemini_rate": gemini_explicit.mean() if len(present) else None,
                "direction": direction(b, c, explicit=True),
                "p_raw": exact_mcnemar_pvalue(b, c),
            }
        )

    results_df = pd.DataFrame(results)
    adjusted, thresholds, ranks = holm_bonferroni(results_df["p_raw"].tolist())
    results_df["p_holm"] = adjusted
    results_df["holm_threshold"] = thresholds
    results_df["holm_rank"] = ranks
    results_df["significant_holm"] = results_df["p_holm"] < ALPHA
    results_df["passes_holm_step"] = (
        results_df["p_raw"] <= results_df["holm_threshold"]
    )
    results_df["significance"] = results_df["p_holm"].map(significance_stars)
    results_df["rate_difference"] = (
        results_df["gpt_rate"] - results_df["gemini_rate"]
    )
    results_df["test_order"] = results_df["test"].map(
        {"presence_absence": 1, "implicit_explicit": 2}
    )
    return results_df.sort_values("test_order").drop(columns="test_order").reset_index(
        drop=True
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="RQ2 Excel workbook")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = build_results(pd.read_excel(args.data))
    results.to_csv(args.output_dir / "rq2_mcnemar_results.csv", index=False)
    results.to_excel(args.output_dir / "rq2_mcnemar_results.xlsx", index=False)
    print(f"Saved RQ2 results to {args.output_dir}")


if __name__ == "__main__":
    main()
