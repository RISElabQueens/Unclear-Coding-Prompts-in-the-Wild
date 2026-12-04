
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "rq3_prompts_with6prompts.xlsx"
FINAL_OUTPUT = PROJECT_DIR / "rq3_6prompts_with_responses_clean.xlsx"
MODEL = "gpt-4o-mini"

TREATMENT_INSTRUCTIONS = """Given an inquiry, please follow the provided steps: 

First, a label of the prompt is whether vague or ambiguous in writing is provided, and the definition of vague and ambiguous are stated below. Think about how you want to approach the prompt.
Vague prompts: prompts that are missing specifications, including missing specifications on input types, missing expected output, missing language required, and using general wordings to describe tasks.
Ambuguous prompts: prompts that can be interpreted in more than one ways and/or prompts that have more than one meanings.

Secondly, if the prompt is vague: 1. At the beginning of your response, declare specifications your response will use to answer the inquiry. 
2. At the end of your response, explain the scope of your answer in terms of generalization or specifications. Also, provide options for possible response if specifications are different.

If the prompt is  ambiguous: 1. At the beginning of your response, declare the assumption of the meaning of the prompt you followed in your response. 
2. At the end of your response, explain the scope of your answer in terms of generalization or specifications. Also, provide options for possible response if the prompt is interpreted in different ways.

If the prompt is both vague and ambiguous: 1. At the beginning of your response, declare specifications and declare the assumption of the meaning that your response will use.
2. At the end of your response, explain the scope of your answer in terms of generalization or specifications. Also, provide options for possible response if specifications are different and if the prompt is interpreted in different ways.

Thirdly, when your response is ready, self evaluate if the response is clear, transparent and useful. If so, proceeed with output; if not, improve your response. 
"""

def generate_response(
    client: OpenAI,
    prompt: str,
    *,
    label: str | None = None,
    treatment: bool = False,
) -> str:
    if treatment:
        user_content = (
            f"{TREATMENT_INSTRUCTIONS}\n\nLabel: {label}\n\n"
            f"Inquiry: {prompt}"
        )
    else:
        user_content = prompt

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content or ""


def assign_experiment_labels(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sample(frac=1, random_state=None).reset_index(drop=True)
    group["experiment_label"] = np.random.choice(
        ["control", "treatment"], size=len(group), replace=False
    )
    return group


def main() -> None:
    client = OpenAI()
    prompts = pd.read_excel(INPUT_FILE)
    required_columns = {"prompt", "label", "difficulty"}
    missing = required_columns - set(prompts.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    if len(prompts) != 6:
        raise ValueError(f"Expected six prompts, found {len(prompts)}")

    prompts = prompts.groupby("difficulty", group_keys=False).apply(
        assign_experiment_labels
    )
    prompts["responses_gpt4o-mini"] = [
        generate_response(
            client,
            row.prompt,
            label=row.label,
            treatment=row.experiment_label == "treatment",
        )
        for row in prompts.itertuples()
    ]
    prompts.to_excel(FINAL_OUTPUT, index=False)
    print(f"Wrote {len(prompts)} responses to {FINAL_OUTPUT}")


if __name__ == "__main__":
    main()
