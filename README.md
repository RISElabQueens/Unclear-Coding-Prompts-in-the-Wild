# Replication Package

Replication materials for:

**Human–AI Communication Around Unclear Coding Prompts**

This package contains the cleaned data and Python scripts used to prepare and
analyze the RQ1, RQ2, and RQ3 results.

## Package contents

### Data

| File | Description |
| --- | --- |
| `RQ1_summary.xlsx` | RQ1 annotations and prompt metadata. `Sheet1` contains the summary annotations; `Sheet2` contains the prompt-level type labels used to update the `smells` field. |
| `RQ2_data.xlsx` | RQ2 paired GPT/Gemini coding data for the eight communication characteristics. Values use `0` for absent, `1` for implicit, and `2` for explicit. |
| `RQ3_survey_data.csv` | Qualtrics survey export used for the RQ3 analyses. |

### Analysis scripts

| Script | Purpose |
| --- | --- |
| `rq1_stats.py` | Cleans and summarizes the RQ1 annotation workbook. |
| `rq2_analysis.py` | Runs the two-stage exact McNemar analyses and Holm–Bonferroni correction for RQ2. |
| `rq3_analysis.py` | Runs the RQ3 Wilcoxon signed-rank and Friedman tests, with effect sizes and multiple-comparison correction. |
| `rq3_plots.py` | Produces aggregated Likert tables and the six-panel RQ3 Likert figure. |

### Optional data-generation scripts

| Script | Purpose | Requirements |
| --- | --- | --- |
| `data_pipeline.py` | Reconstructs the RQ1 code-generation sample from the LMSYS Chat 1M dataset and generates `rq1_with_conversations.csv`. | GPU, `vllm`, and access to the Hugging Face dataset/model. |
| `rq2_model_responses.py` | Generates optional GPT/Gemini responses for selected RQ2 prompts. | `OPENAI_API_KEY`, `GEMINI_API_KEY`, and the optional prompt workbook configured in the script. |
| `rq3_response_pipeline.py` | Generates GPT-4o-mini responses for the six RQ3 prompts and assigns control/treatment conditions by difficulty. | `OPENAI_API_KEY`. |

## Installation

Use Python 3.10 or newer. Install the packages needed for the analyses:

```bash
pip install pandas numpy scipy matplotlib openpyxl
```

The optional response-generation scripts additionally require:

```bash
pip install openai google-genai polars requests
```

`data_pipeline.py` also requires a compatible CUDA/vLLM installation for the
`TechxGenus/Meta-Llama-3-70B-Instruct-AWQ` model.

## Reproducing the analyses

Run commands from this directory. Results are written to the specified output
directories.

### RQ1

Clean the annotation workbook and generate value-count summaries:

```bash
python rq1_stats.py RQ1_summary.xlsx --output-dir results/rq1
```

Outputs:

- `results/rq1/RQ1_summary_clean.xlsx`
- `results/rq1/RQ1_value_counts.csv`

### RQ2

Run the paired two-stage analysis:

```bash
python rq2_analysis.py RQ2_data.xlsx --output-dir results/rq2
```

The script performs:

1. Presence/absence comparisons between GPT and Gemini.
2. Implicit/explicit comparisons among characteristics identified by both models.
3. Exact two-sided McNemar tests.
4. Holm–Bonferroni correction across all 16 tests.

Outputs:

- `results/rq2/rq2_mcnemar_results.csv`
- `results/rq2/rq2_mcnemar_results.xlsx`

### RQ3

Run the statistical analysis:

```bash
python rq3_analysis.py RQ3_survey_data.csv --output-dir results/rq3
```

Generate the aggregated Likert tables and figure:

```bash
python rq3_plots.py RQ3_survey_data.csv --output-dir results/rq3
```

The scripts apply the package’s documented exclusions, map the Easy/Medium/Hard
control and treatment columns, reverse-code Q5, and exclude Q6 as the attention
check. Outputs include CSV statistical tables, an Excel workbook of aggregated
Likert percentages, and `rq3_likert_grid.png`.

## Optional response generation

The response-generation scripts make live API/model calls and are not required
to reproduce the analyses from the packaged data.

Set credentials through environment variables rather than placing them in code:

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-gemini-key"  # only for rq2_model_responses.py
```

For the RQ1 data pipeline, missing LMSYS parquet shards are downloaded from the
Hugging Face dataset API. A Hugging Face token is optional for the public dataset
but may help with rate limits:

```bash
export HF_TOKEN="your-huggingface-token"  # optional
python data_pipeline.py
```

The RQ1 pipeline uses a fixed shuffle seed (`4`) when selecting the 376-row RQ1
sample. The RQ3 response pipeline follows the original notebook’s unseeded
condition assignment, so its control/treatment ordering can differ between runs.

## Notes on reproducibility

- The analysis scripts operate on the packaged data files and do not require API
  access.
- Statistical and plotting outputs are generated files and may be placed under a
  separate `results/` directory.
- Model-generated responses can vary with model versions, API behavior, and
  sampling implementation. They should therefore be treated as optional data
  preparation steps, not as deterministic analysis steps.
- Do not commit API keys or other credentials to the repository.
