from pathlib import Path
import os

import polars as pl
import requests
from vllm import LLM, SamplingParams


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_DIR / "rq1_with_conversations.csv"
RQ1_SIZE = 376
DATASET_API_URL = (
    "https://datasets-server.huggingface.co/parquet?"
    "dataset=lmsys/lmsys-chat-1m"
)


def ensure_source_files(source_files: list[Path]) -> None:
    """Download missing LMSYS parquet shards from Hugging Face."""
    missing_names = {path.name for path in source_files if not path.exists()}
    if not missing_names:
        return

    token = os.getenv("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = requests.get(DATASET_API_URL, headers=headers, timeout=60)
    response.raise_for_status()
    parquet_files = response.json().get("parquet_files", [])
    urls = {
        Path(item["url"]).name: item["url"]
        for item in parquet_files
        if item.get("split") == "train"
    }

    unavailable = sorted(missing_names - urls.keys())
    if unavailable:
        raise FileNotFoundError(
            "Hugging Face did not provide these source files: "
            + ", ".join(unavailable)
        )

    for path in source_files:
        if path.exists():
            continue
        print(f"Downloading {path.name}...")
        with requests.get(urls[path.name], headers=headers, stream=True, timeout=300) as download:
            download.raise_for_status()
            with path.open("wb") as output:
                for chunk in download.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)


def load_and_prepare_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the filtered source data and code-generation candidates."""
    source_files = [PROJECT_DIR / f"{i:04d}.parquet" for i in range(6)]
    ensure_source_files(source_files)

    df = pl.concat([pl.read_parquet(path) for path in source_files])
    df_flat = df.explode("conversation").unnest("conversation")

    # Original preprocessing: user turns, English only, unique prompts, and
    # removal of the text-completion template prompts.
    df_user = df_flat.filter(pl.col("role").str.contains("user"))
    df_user_english = df_user.filter(pl.col("language") == "English")
    df_unique = df_user_english.unique(subset=["content"], keep="first")
    template_text = (
        "You are the text completion model and you must complete the assistant "
        "answer below, only send the completion based on the system instructions."
        "don't repeat your answer sentences, only say what the assistant must say "
        "based on the system instructions. repeating same thing in same answer not allowed."
    )
    df_exclude = df_unique.filter(~pl.col("content").str.contains(template_text))
    df_code = df_exclude.filter(pl.col("content").str.contains(" code "))
    return df_exclude, df_code


def run_inference(df_code: pl.DataFrame) -> pl.DataFrame:
    """Classify each candidate using the original Llama inference settings."""
    prompt = """
You are an assistant. Your task is to determine whether a given user query is inquiring about a code generation task.

**Definition of Code Generation Task:**
A code generation task involves creating, writing or generating code based on natural language instructions, requirements, or specifications provided by the user.

**Examples that you should answer False:**
Refactoring a given code

If the User Query is requesting a code generation task, you should return: True.
If the User Query is not requesting a code generation task, you should return: False.

### User Query:
{pcontent}
"""
    template = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are a helpful assistant.<|eot_id|><|start_header_id|>user"
        "<|end_header_id|>\n\n{prompt}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    prompts = [
        template.format(prompt=prompt.format(pcontent=row["content"]))
        for row in df_code.iter_rows(named=True)
    ]

    llm = LLM(
        model="TechxGenus/Meta-Llama-3-70B-Instruct-AWQ",
        tensor_parallel_size=1,
    )
    sampling_params = SamplingParams(
        max_tokens=1024,
        temperature=0.01,
        stop=["<|eot_id|>"],
    )
    outputs = llm.generate(prompts, sampling_params)
    inference_results = [
        "True" in output.outputs[0].text.strip() for output in outputs
    ]
    return df_code.with_columns(
        pl.Series(name="inference_result", values=inference_results)
    )


def add_conversations(df_exclude: pl.DataFrame, df_classified: pl.DataFrame) -> pl.DataFrame:
    """Keep the original RQ1 selection and reconstruct full conversations."""
    df_code_gen = df_classified.filter(pl.col("inference_result") == True)
    df_shuffled = df_code_gen.sample(
        fraction=1, with_replacement=False, seed=4
    )
    df_rq1 = df_shuffled.head(RQ1_SIZE)

    conversations = []
    for row in df_rq1.iter_rows(named=True):
        if row["turn"] > 1:
            conversation = df_exclude.filter(
                pl.col("conversation_id").str.contains(row["conversation_id"])
            )
            contents = [item["content"] for item in conversation.iter_rows(named=True)]
            conversations.append("////\n ".join(str(content) for content in contents))
        else:
            conversations.append(row["content"])

    return df_rq1.with_columns(
        pl.Series(name="conversation", values=conversations)
    )


def main() -> None:
    df_exclude, df_code = load_and_prepare_data()
    df_classified = run_inference(df_code)
    df_rq1 = add_conversations(df_exclude, df_classified)
    df_rq1[
        [
            "conversation_id",
            "model",
            "content",
            "turn",
            "inference_result",
            "conversation",
        ]
    ].write_csv(OUTPUT_FILE)
    print(f"Wrote {len(df_rq1)} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
