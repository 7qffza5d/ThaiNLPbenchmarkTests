"""
Isan Normalizer Benchmark Pilot
--------------------------------
Loads the test set CSV, sends each Isan sentence to multiple LLMs using a
few-shot prompt, and scores the outputs against the reference Thai
normalization using Character Error Rate (CER) and exact match.

Setup:
    pip install anthropic openai google-generativeai editdistance

Set the API keys you actually need as environment variables before running
(you don't need all of them -- only for the models you pass via --models):

    export ANTHROPIC_API_KEY=...
    export OPENAI_API_KEY=...
    export GOOGLE_API_KEY=...
    export TYPHOON_API_KEY=...   # opentyphoon.ai uses an OpenAI-compatible endpoint
    export QWEN_API_KEY=...      # e.g. via Together.ai / Fireworks / DashScope

Usage:
    python benchmark_normalizer.py --test_set isan_normalizer_test_set.csv --output results.csv
    python benchmark_normalizer.py --models claude typhoon   # run just a subset
"""

import os
import csv
import time
import argparse
from typing import Callable, Dict, List, Optional

import editdistance

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a precise text normalization tool. Output ONLY the converted sentence."

FEW_SHOT_EXAMPLES = [
    ("เฮาบ่อยากไปไหน", "เราไม่อยากไปไหน"),
    ("ข้อยสิไปตลาด", "ฉันจะไปตลาด"),
]


def build_prompt(isan_sentence: str) -> str:
    lines = [
        "You will be given a sentence in Isan (Northeastern Thai dialect spelling).",
        "Convert it to standard Thai spelling. Output ONLY the converted sentence,",
        "nothing else - no explanation, no quotation marks.",
        "",
    ]
    for i, (inp, out) in enumerate(FEW_SHOT_EXAMPLES, 1):
        lines.append(f"Example {i}:")
        lines.append(f"Input: {inp}")
        lines.append(f"Output: {out}")
        lines.append("")
    lines.append("Now convert this:")
    lines.append(f"Input: {isan_sentence}")
    lines.append("Output:")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model callers -- each takes a prompt string, returns the model's raw text.
# Swap model name / base_url strings below as providers update their lineups.
# ---------------------------------------------------------------------------

def call_claude(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def call_gpt(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI()  # reads OPENAI_API_KEY from env
    response = client.chat.completions.create(
        model="gpt-5.5",
        temperature=0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def call_gemini(prompt: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel("gemini-3.1-pro", system_instruction=SYSTEM_PROMPT)
    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(temperature=0, max_output_tokens=200),
    )
    return response.text


def call_typhoon(prompt: str) -> str:
    # opentyphoon.ai exposes an OpenAI-compatible endpoint.
    # Check opentyphoon.ai docs for the current model name before running.
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["TYPHOON_API_KEY"],
        base_url="https://api.opentyphoon.ai/v1",
    )
    response = client.chat.completions.create(
        model="typhoon-v2.5-72b-instruct",
        temperature=0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def call_qwen(prompt: str) -> str:
    # Example via an OpenAI-compatible host (Together.ai / Fireworks / DashScope).
    # Swap base_url and model name for whichever provider you actually use.
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["QWEN_API_KEY"],
        base_url="https://api.together.xyz/v1",
    )
    response = client.chat.completions.create(
        model="Qwen/Qwen3-32B-Instruct",
        temperature=0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


MODELS: Dict[str, Callable[[str], str]] = {
    "claude": call_claude,
    "gpt-5.5": call_gpt,
    "gemini-3.1-pro": call_gemini,
    "typhoon": call_typhoon,
    "qwen3": call_qwen,
}

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def clean_output(text: str) -> str:
    """Strip quotes, whitespace, and stray 'Output:' labels some models echo
    back even when told not to -- formatting noise shouldn't count as error."""
    text = text.strip()
    text = text.strip('"').strip("'")
    if text.lower().startswith("output:"):
        text = text.split(":", 1)[1].strip()
    return text


def cer(prediction: str, reference: str) -> float:
    if len(reference) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return editdistance.eval(prediction, reference) / len(reference)


def exact_match(prediction: str, reference: str) -> bool:
    return prediction == reference


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_benchmark(test_set_path: str, output_path: str, model_names: List[str], delay: float = 0.5) -> None:
    with open(test_set_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for row in rows:
        isan_input = row["isan_input"]
        reference = row["reference_thai"]
        prompt = build_prompt(isan_input)

        for model_name in model_names:
            caller = MODELS[model_name]
            error: Optional[str] = None
            try:
                raw_output = caller(prompt)
                prediction = clean_output(raw_output)
            except Exception as e:
                prediction = ""
                error = str(e)

            results.append({
                "id": row["id"],
                "difficulty": row["difficulty"],
                "model": model_name,
                "isan_input": isan_input,
                "reference_thai": reference,
                "prediction": prediction,
                "cer": cer(prediction, reference) if not error else None,
                "exact_match": exact_match(prediction, reference) if not error else None,
                "error": error,
            })
            time.sleep(delay)  # be polite to rate limits

    fieldnames = ["id", "difficulty", "model", "isan_input", "reference_thai",
                  "prediction", "cer", "exact_match", "error"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print_summary(results, model_names)
    print(f"\nFull results written to {output_path}")


def print_summary(results: List[dict], model_names: List[str]) -> None:
    print("\n=== Summary (average CER, lower is better) ===")
    for model_name in model_names:
        model_rows = [r for r in results if r["model"] == model_name and r["cer"] is not None]
        if not model_rows:
            print(f"{model_name:15s}  no successful calls")
            continue
        avg_cer = sum(r["cer"] for r in model_rows) / len(model_rows)
        exact = sum(1 for r in model_rows if r["exact_match"]) / len(model_rows)
        print(f"{model_name:15s}  avg CER: {avg_cer:.3f}   exact match: {exact:.1%}   (n={len(model_rows)})")

    print("\n=== By difficulty ===")
    for diff in ["easy", "medium", "hard"]:
        print(f"\n  {diff}:")
        for model_name in model_names:
            sub = [r for r in results
                   if r["model"] == model_name and r["difficulty"] == diff and r["cer"] is not None]
            if not sub:
                continue
            avg = sum(r["cer"] for r in sub) / len(sub)
            print(f"    {model_name:15s}  avg CER: {avg:.3f}  (n={len(sub)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark LLMs on the Isan normalizer task.")
    parser.add_argument("--test_set", default="isan_normalizer_test_set.csv")
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()),
                         help="Subset of model keys to run, e.g. --models claude typhoon")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds to sleep between API calls")
    args = parser.parse_args()

    run_benchmark(args.test_set, args.output, args.models, args.delay)