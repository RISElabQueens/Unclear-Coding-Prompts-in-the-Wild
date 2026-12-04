"""Clean and summarize the RQ1 annotation workbook.

Usage:
    python rq1_stats.py /path/to/RQ1_summary.xlsx --output-dir results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


RQ1_LABELS = {"vague", "ambiguous", "vague, ambiguous"}
COUNT_COLUMNS = ["smells", "code gen", "turn", "input", "output", "language", "strategy"]


def clean_text(value: object) -> str:
    """Return a stripped string while handling missing spreadsheet values."""
    return "" if pd.isna(value) else str(value).strip()


def clean_rq1_workbook(input_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_types = pd.read_excel(input_path, sheet_name="Sheet2")
    df_summary = pd.read_excel(input_path, sheet_name="Sheet1")

    required_types = {"content", "types"}
    required_summary = {"content", "smells"}
    missing_types = required_types - set(df_types.columns)
    missing_summary = required_summary - set(df_summary.columns)
    if missing_types or missing_summary:
        raise ValueError(
            f"Missing Sheet2 columns: {sorted(missing_types)}; "
            f"missing Sheet1 columns: {sorted(missing_summary)}"
        )

    types_lookup = {
        clean_text(content): clean_text(label)
        for content, label in zip(df_types["content"], df_types["types"])
        if clean_text(content)
    }

    for index, row in df_summary.iterrows():
        content = clean_text(row["content"])
        if content in types_lookup:
            df_summary.at[index, "smells"] = types_lookup[content]

    df_summary.loc[
        df_summary["smells"].map(clean_text) == "good", "smells"
    ] = "no"
    return df_summary, df_types


def write_summaries(df: pd.DataFrame, output_path: Path) -> None:
    rows = []
    for column in COUNT_COLUMNS:
        if column not in df.columns:
            continue
        counts = df[column].map(clean_text).value_counts(dropna=False)
        for value, count in counts.items():
            rows.append({"column": column, "value": value, "count": int(count)})
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="RQ1_summary.xlsx")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cleaned, _ = clean_rq1_workbook(args.data)
    cleaned_path = args.output_dir / "RQ1_summary_clean.xlsx"
    summary_path = args.output_dir / "RQ1_value_counts.csv"
    cleaned.to_excel(cleaned_path, index=False)
    write_summaries(cleaned, summary_path)

    label_counts = cleaned["smells"].map(clean_text).value_counts()
    print(f"Saved cleaned workbook to {cleaned_path}")
    print(f"Saved value counts to {summary_path}")
    print(f"RQ1 label counts:\n{label_counts.to_string()}")


if __name__ == "__main__":
    main()
