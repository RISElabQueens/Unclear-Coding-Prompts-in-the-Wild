from pathlib import Path

import pandas as pd
from openai import OpenAI


PROJECT_DIR = Path(__file__).resolve().parent
RQ2_INPUT = PROJECT_DIR / "rq2.xlsx"
SELECTED_PROMPTS_INPUT = PROJECT_DIR / "prompts.xlsx"

SELECTED_OUTPUT = PROJECT_DIR / "LLM_responses_clean.xlsx"

def openai_response(
    client: OpenAI,
    prompt: str,
    model: str,
    *,
    instructions: str | None = None,
    reasoning_model: bool = False,
) -> str:
    user_content = (
        f"{instructions}\n\nInquiry: {prompt}"
        if instructions
        else prompt
    )
    kwargs = {
        "model": model,
        "messages": [{"role": "user", "content": user_content}],
        "max_completion_tokens" if reasoning_model else "max_tokens": 2048,
    }
    if not reasoning_model:
        kwargs["temperature"] = 0.0
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def generate_selected_prompt_responses(client: OpenAI) -> None:
    """Generate GPT-4o-mini and Gemini responses for prompt.xlsx."""
    df = pd.read_excel(SELECTED_PROMPTS_INPUT)
    if "prompt" not in df.columns:
        # The source workbook contains one unnamed prompt column.
        df = df.rename(columns={df.columns[0]: "prompt"})
    prompts = df["prompt"].dropna().astype(str).tolist()

    gpt_responses = [
        openai_response(
            client,
            prompt,
            "gpt-4o-mini",
            instructions="You are a helpful assistant.",
        )
        for prompt in prompts
    ]

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Install google-genai to generate Gemini responses."
        ) from exc

    import os

    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    gemini = genai.Client(api_key=gemini_key)
    gemini_responses = []
    gemini_thoughts = []
    for prompt in prompts:
        response = gemini.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                thinking_config=types.ThinkingConfig(include_thoughts=True),
            ),
        )
        gemini_responses.append(response.text or "No response from the model.")
        thoughts = []
        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts or []:
                if getattr(part, "thought", False) and part.text:
                    thoughts.append(part.text)
        gemini_thoughts.append("\n".join(thoughts) or "No thoughts returned.")

    pd.DataFrame(
        {
            "prompt": prompts,
            "gpt_4o_mini_response": gpt_responses,
            "gemini_25_response": gemini_responses,
            "gemini_25_thoughts": gemini_thoughts,
        }
    ).to_excel(SELECTED_OUTPUT, index=False)


def main() -> None:
    client = OpenAI()
    generate_selected_prompt_responses(client)
    print("RQ2 response generation completed.")


if __name__ == "__main__":
    main()
