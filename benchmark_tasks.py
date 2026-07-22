"""
benchmark_tasks.py — Thai NLP Benchmark for four tasks
-------------------------------------------------------
Tasks:
  end_of_turn    binary classification  (FINISHED / NOT_FINISHED)
                 Metrics: accuracy, precision, recall, F1
  codeswitching  text normalization     (Thai-English mixed -> standard Thai)
                 Metrics: CER, exact match
  politeness     register transfer      (informal <-> formal)
                 Metrics: style accuracy (heuristic), content similarity (char bigram Jaccard)
  sarcasm        binary classification  (SARCASTIC / NOT_SARCASTIC)
                 Metrics: accuracy, precision, recall, F1
  isan           text normalization     (Thai-Isan mixed -> standard Thai)
                 Metrics: CER, exact match

Setup:
    pip install anthropic openai google-genai editdistance python-dotenv

    Create a .env file in the same directory:
        ANTHROPIC_API_KEY=...
        OPENAI_API_KEY=...
        GOOGLE_API_KEY=...
        TYPHOON_API_KEY=...
        QWEN_API_KEY=...

Usage:
    python benchmark_tasks.py --task end_of_turn   --test_set task1_end_of_turn_test_set.csv   --output results_eot.csv
    python benchmark_tasks.py --task codeswitching --test_set task2_codeswitching_test_set.csv --output results_cs.csv
    python benchmark_tasks.py --task politeness    --test_set task3_politeness_test_set.csv    --output results_pol.csv
    python benchmark_tasks.py --task sarcasm       --test_set task4_sarcasm_test_set.csv       --output results_sar.csv
    python benchmark_tasks.py --task isan          --test_set task5_isan_test.csv              --output results_tts.csv

    # Run only a subset of models:
    python benchmark_tasks.py --task sarcasm --test_set sarcasm_test_set.csv --models claude typhoon --delay 5 (any amount of delay in seconds)
"""

import os
import csv
import time
import argparse
from typing import Callable, Dict, List, Optional

import Levenshtein

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # keys sourced from environment manually

# ── System prompts ────────────────────────────────────────────────────────────

SYS_GENERATION = "You are a precise Thai language tool. Output ONLY the result — nothing else."
SYS_CLASSIFICATION = "You are a precise Thai language classifier. Output ONLY the label."

# ── Model callers ─────────────────────────────────────────────────────────────
# Each function takes (prompt, system) and returns the model's raw text.
# Verify model name strings at each provider's docs before running —
# these update frequently.

def call_claude(prompt: str, system: str = SYS_GENERATION) -> str:
    import anthropic
    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        temperature=0,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def call_gpt(prompt: str, system: str = SYS_GENERATION) -> str:
    from openai import OpenAI
    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-5.5",               # verify at platform.openai.com
        temperature=0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
    )
    return response.choices[0].message.content


def call_gemini(prompt: str, system: str = SYS_GENERATION, max_retries: int = 6) -> str:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.1-flash-lite",   # verify at ai.google.dev/gemini-api/docs/models
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0,
                    max_output_tokens=200,
                ),
            )
            return response.text
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 2 ** attempt * 5  # 5, 10, 20, 40, 80, 160s
                print(f"\n  Gemini rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Gemini: max retries exceeded")


def call_typhoon(prompt: str, system: str = SYS_GENERATION) -> str:
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["TYPHOON_API_KEY"],
        base_url="https://api.opentyphoon.ai/v1",
    )
    response = client.chat.completions.create(
        model="typhoon-v2.5-30b-a3b-instruct",  # verify at opentyphoon.ai/docs
        temperature=0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
    )
    return response.choices[0].message.content


def call_qwen(prompt: str, system: str = SYS_GENERATION) -> str:
    from openai import OpenAI
    client = OpenAI(
        api_key="ollama",              # Ollama ignores the key but the client requires one
        base_url="http://localhost:11434/v1",
    )
    response = client.chat.completions.create(
        model="qwen3:32b",             # must match what you pulled
        temperature=0,
        max_tokens=200,
        extra_body={"think": False},
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
    )
    return response.choices[0].message.content


MODELS: Dict[str, Callable] = {
    "claude":       call_claude,
    "gpt-5.5":      call_gpt,
    "gemini": call_gemini,
    "typhoon":      call_typhoon,
    "qwen3":        call_qwen,
}

# ── Shared utilities ──────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Strip quotes and stray 'Output:' labels some models echo back."""
    text = text.strip().strip('"').strip("'")
    if text.lower().startswith("output:"):
        text = text.split(":", 1)[1].strip()
    return text


def cer(prediction: str, reference: str) -> float:
    """Character Error Rate via Levenshtein edit distance."""
    if len(reference) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return Levenshtein.distance(prediction, reference) / len(reference)


def extract_label(text: str, valid_labels: List[str]) -> str:
    """Extract a classification label from potentially noisy model output."""
    text_upper = text.strip().upper()
    # Try exact match on first word first
    first = text_upper.split()[0].rstrip('.,!?"\'') if text_upper.split() else ""
    if first in valid_labels:
        return first
    # Fall back to searching anywhere in output
    for label in sorted(valid_labels, key=len, reverse=True):
        if label in text_upper:
            return label
    return "UNKNOWN"


def char_bigram_jaccard(a: str, b: str) -> float:
    """
    Character bigram Jaccard similarity — dependency-free proxy for
    content preservation in Thai (no spaces, so character-level is natural).
    Score of 1.0 = identical, 0.0 = no shared bigrams.
    """
    def bigrams(s: str):
        return set(s[i:i+2] for i in range(len(s) - 1))
    ba, bb = bigrams(a), bigrams(b)
    if not ba and not bb:
        return 1.0
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


# Heuristic style markers for the politeness task
_FORMAL_MARKERS   = {"ครับ", "ค่ะ", "คะ", "กรุณา", "ท่าน", "ดิฉัน", "หากท่าน"}
_INFORMAL_SIGNALS = {"ครับ", "ค่ะ", "คะ"}


def style_accuracy(prediction: str, target_register: str) -> float:
    """
    Returns 1.0 if the prediction matches the target register, 0.0 otherwise.
    Formal: must contain at least one formal marker.
    Informal: must NOT contain polite-tier particles (ครับ/ค่ะ/คะ).
    """
    if target_register == "formal":
        return 1.0 if any(m in prediction for m in _FORMAL_MARKERS) else 0.0
    else:
        return 1.0 if not any(m in prediction for m in _INFORMAL_SIGNALS) else 0.0


def compute_f1(predictions: List[str], references: List[str], positive_label: str) -> dict:
    """
    Compute accuracy, precision, recall, and F1 for a binary classification
    task. Rows where prediction == 'UNKNOWN' are excluded from the count.
    """
    valid = [(p, r) for p, r in zip(predictions, references) if p != "UNKNOWN"]
    if not valid:
        return {"accuracy": None, "precision": None, "recall": None, "f1": None, "n": 0}
    preds, refs = zip(*valid)
    tp = sum(p == positive_label and r == positive_label for p, r in zip(preds, refs))
    fp = sum(p == positive_label and r != positive_label for p, r in zip(preds, refs))
    fn = sum(p != positive_label and r == positive_label for p, r in zip(preds, refs))
    tn = sum(p != positive_label and r != positive_label for p, r in zip(preds, refs))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy  = (tp + tn) / len(preds)
    return {"accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "n": len(valid)}

# ── Task: End-of-turn ─────────────────────────────────────────────────────────

_EOT_SHOTS = [
    ("ถ้าหากว่าเราจะ",                 "NOT_FINISHED"),
    ("ขอบคุณมากนะครับ",                "FINISHED"),
    ("เพราะว่าสาเหตุที่ทำให้เกิด",     "NOT_FINISHED"),
]
EOT_LABELS = ["FINISHED", "NOT_FINISHED"]


def build_eot_prompt(thai_input: str) -> str:
    lines = [
        "You will be given a snippet from a Thai conversation transcript.",
        "Decide whether the speaker has finished their turn.",
        "Thai has no sentence-ending punctuation — judge completeness from grammar and particles.",
        "Signals of completion: final particles (ครับ, ค่ะ, นะ, เลย, แล้วกัน), grammatically complete clauses.",
        "Signals of incompleteness: dangling conditionals (ถ้า..., หาก...), incomplete subordinate clauses",
        "(เพราะว่า..., อย่างที่...), cut-off modals (น่าจะ, ควรจะ with no complement).",
        "Respond with exactly one label: FINISHED or NOT_FINISHED. No other text.",
        "",
    ]
    for i, (inp, label) in enumerate(_EOT_SHOTS, 1):
        lines += [f"Example {i}:", f"Input: {inp}", f"Output: {label}", ""]
    lines += ["Now classify this:", f"Input: {thai_input}", "Output:"]
    return "\n".join(lines)


def score_eot(row: dict, raw: str) -> dict:
    label = extract_label(raw, EOT_LABELS)
    return {
        "id": row["id"], "difficulty": row["difficulty"],
        "thai_input": row["thai_input"], "label": row["label"],
        "prediction": label, "raw_output": raw,
        "correct": label == row["label"], "error": None,
    }

# ── Task: Code-switching normalizer ───────────────────────────────────────────

_CS_SHOTS = [
    ("ไป lunch มาแล้ว",    "ไปทานกลางวันมาแล้ว"),
    ("report ส่งเมื่อวาน", "รายงานส่งเมื่อวาน"),
]


def build_cs_prompt(mixed_input: str) -> str:
    lines = [
        "You will be given a Thai sentence that mixes in English words.",
        "Rewrite it in standard Thai only, following these rules:",
        "1. Replace English words with Thai equivalents.",
        "2. If an English word has an established Thai loanword spelling, use that",
        "   (e.g. file→ไฟล์, email→อีเมล, gym→ยิม, wifi→ไวไฟ).",
        "3. If no loanword exists, or it is not well established, use a native Thai equivalent",
        "   (e.g. meeting→ประชุม, feedback→ความคิดเห็น, deadline→กำหนดส่ง).",
        "4. CRITICAL: Do not change any Thai word, particle, or grammar structure",
        "   that was already correct in the input — even if you think a different",
        "   phrasing sounds more natural. Only touch the English word(s).",
        "   Example of what NOT to do: input 'ไป lunch มาแล้วนะ' → do not rewrite",
        "   'มาแล้วนะ' even if you think 'มาแล้วครับ' sounds better.",
        "",
    ]
    for i, (inp, out) in enumerate(_CS_SHOTS, 1):
        lines += [f"Example {i}:", f"Input: {inp}", f"Output: {out}", ""]
    lines += ["Now convert this:", f"Input: {mixed_input}", "Output:"]
    return "\n".join(lines)


def score_cs(row: dict, raw: str) -> dict:
    pred = clean_text(raw)
    ref  = row["reference_thai"]
    return {
        "id": row["id"], "difficulty": row["difficulty"],
        "mixed_input": row["mixed_input"], "reference_thai": ref,
        "prediction": pred, "cer": cer(pred, ref),
        "exact_match": pred == ref, "error": None,
    }

# ── Task: Politeness transfer ─────────────────────────────────────────────────

_POL_SHOTS = [
    ("กินข้าวยัง",                         "formal",   "คุณรับประทานอาหารแล้วหรือยังครับ"),
    ("ขอบคุณสำหรับความช่วยเหลือครับ",       "informal", "ขอบคุณที่ช่วยนะ"),
    ("อยากได้อะไรก็บอกนะ",                  "formal",   "หากต้องการสิ่งใดกรุณาแจ้งให้ทราบด้วยครับ"),
]


def build_pol_prompt(source_text: str, target_register: str) -> str:
    lines = [
        f"Rewrite the Thai sentence below in {target_register} register.",
        "Change ONLY these elements to shift register:",
        "  - Pronouns: formal uses ผม/ดิฉัน/คุณ, informal uses เรา/ฉัน/เธอ/ชื่อ",
        "  - Verb formality: formal uses รับประทาน/ทราบ/ประสงค์, informal uses กิน/รู้/อยากได้",
        "  - Particles: formal ends with ครับ/ค่ะ, informal ends with นะ/เลย/จ้า",
        "  - Sentence structure: formal may expand/clarify, informal may shorten",
        "Do NOT change the core meaning, topic, or information content.",
        "Output ONLY the rewritten sentence, nothing else.",
        "",
    ]
    for i, (src, reg, out) in enumerate(_POL_SHOTS, 1):
        lines += [f"Example {i} (→ {reg}):", f"Input: {src}", f"Output: {out}", ""]
    lines += [f"Now rewrite this in {target_register} register:",
              f"Input: {source_text}", "Output:"]
    return "\n".join(lines)


def score_pol(row: dict, raw: str) -> dict:
    pred = clean_text(raw)
    return {
        "id": row["id"], "difficulty": row["difficulty"],
        "source_text": row["source_text"], "target_register": row["target_register"],
        "reference_output": row["reference_output"], "prediction": pred,
        "style_accuracy": style_accuracy(pred, row["target_register"]),
        "content_similarity": char_bigram_jaccard(pred, row["source_text"]),
        "error": None,
    }

# ── Task: Sarcasm / discourse particle ────────────────────────────────────────

_SAR_SHOTS = [
    ("ขยันมากเลยนะ นอนทั้งวัน",                          "SARCASTIC"),
    ("วันนี้ฟ้าสวยมากเลยนะ",                              "NOT_SARCASTIC"),
    ("โอ้โห วางแผนดีจริงๆ เลยนะ แต่ลืมบอกทุกคน",         "SARCASTIC"),
    ("ช่วยได้มากเลย ขอบคุณมากนะ",                         "NOT_SARCASTIC"),
]
SAR_LABELS = ["SARCASTIC", "NOT_SARCASTIC"]


def build_sar_prompt(thai_input: str) -> str:
    lines = [
        "You will be given a Thai social media message.",
        "Decide whether the message is sarcastic.",
        "In Thai, sarcasm is often signalled by:",
        "  - Exaggerated praise immediately followed by a negative clause",
        "    (e.g. 'เก่งมากเลยนะ แต่ทำพังซะงั้น')",
        "  - Particles used ironically: นะ, เลย, เนอะ, สิ — the same particle can be",
        "    sincere or sarcastic depending on context, so read the full message.",
        "  - Thanking someone for a failure or for doing nothing",
        "    (e.g. 'ขอบคุณที่ไม่บอกอะไรเลยนะ')",
        "NOT_SARCASTIC messages may use the same particles but without ironic inversion.",
        "Respond with exactly one label: SARCASTIC or NOT_SARCASTIC. No other text.",
        "",
    ]
    for i, (inp, label) in enumerate(_SAR_SHOTS, 1):
        lines += [f"Example {i}:", f"Input: {inp}", f"Output: {label}", ""]
    lines += ["Now classify this:", f"Input: {thai_input}", "Output:"]
    return "\n".join(lines)


def score_sar(row: dict, raw: str) -> dict:
    label = extract_label(raw, SAR_LABELS)
    return {
        "id": row["id"], "difficulty": row["difficulty"],
        "thai_input": row["thai_input"], "particle": row["particle"],
        "label": row["label"], "prediction": label,
        "raw_output": raw, "correct": label == row["label"], "error": None,
    }

# ── Task: Isan normalization ────────────────────────────────────────

_ISAN_SHOTS = [
    ("เฮาบ่อยากไปไหน", "เราไม่อยากไปไหน"),
    ("ข้อยสิไปตลาด", "ฉันจะไปตลาด"),
]

_ISAN_MAPPINGS = """Common Isan→Thai correspondences (use as guidance, not rules):
  เฮา→เรา  ข้อย→ฉัน/ผม  เจ้า→คุณ  บ่→ไม่  สิ→จะ  กะ→ก็
  อิหยัง→อะไร  บางเทื่อ→บางครั้ง  แซบ→อร่อย  เด้อ→นะ  แล่น→วิ่ง
  หมู่→พวก or เพื่อน depending on context (หมู่เฮา=พวกเรา, หมู่ข้อย=เพื่อนฉัน)
  มื้อ has several context-dependent meanings, not a single fixed mapping:
    มื้อ alone → "meal" or "day" depending on context
    มื้อนี้ → typically means "today"
    มื้ออื่น → typically means "tomorrow" (not "other day")
    มื้อเซ้า → typically means "morning\""""

def build_isan_prompt(isan_input: str) -> str:
    lines = [
        "You will be given a sentence in Isan (Northeastern Thai dialect).",
        "Convert it to natural standard Thai as a native speaker would say it.",
        "Follow these guidelines:",
        "1. Prioritise natural spoken Thai over word-for-word substitution —",
        "   if a direct swap would sound unnatural, use the idiomatic equivalent.",
        "2. Preserve the original meaning exactly — do not paraphrase or add information.",
        "3. Keep words that are identical in Isan and standard Thai unchanged.",
        "",
        _ISAN_MAPPINGS,
        "",
        "Output ONLY the converted sentence, nothing else.",
        "",
    ]
    for i, (inp, out) in enumerate(_ISAN_SHOTS, 1):
        lines += [f"Example {i}:", f"Input: {inp}", f"Output: {out}", ""]
    lines += ["Now convert this:", f"Input: {isan_input}", "Output:"]
    return "\n".join(lines)


def score_isan(row: dict, raw: str) -> dict:
    pred = clean_text(raw)
    ref  = row["reference_thai"]
    return {
        "id": row["id"], "difficulty": row["difficulty"],
        "isan_input": row["isan_input"], "reference_thai": ref,
        "prediction": pred, "cer": cer(pred, ref),
        "exact_match": pred == ref, "error": None,
    }

# ── Task registry ─────────────────────────────────────────────────────────────

TASKS = {
    "end_of_turn": {
        "prompt_fn":     build_eot_prompt,
        "prompt_args":   ["thai_input"],        # column names to pass as positional args
        "score_fn":      score_eot,
        "system":        SYS_CLASSIFICATION,
        "result_fields": ["id", "difficulty", "model", "thai_input", "label",
                          "prediction", "raw_output", "correct", "error"],
    },
    "codeswitching": {
        "prompt_fn":     build_cs_prompt,
        "prompt_args":   ["mixed_input"],
        "score_fn":      score_cs,
        "system":        SYS_GENERATION,
        "result_fields": ["id", "difficulty", "model", "mixed_input", "reference_thai",
                          "prediction", "cer", "exact_match", "error"],
    },
    "politeness": {
        "prompt_fn":     build_pol_prompt,
        "prompt_args":   ["source_text", "target_register"],
        "score_fn":      score_pol,
        "system":        SYS_GENERATION,
        "result_fields": ["id", "difficulty", "model", "source_text", "target_register",
                          "reference_output", "prediction", "style_accuracy",
                          "content_similarity", "error"],
    },
    "sarcasm": {
        "prompt_fn":     build_sar_prompt,
        "prompt_args":   ["thai_input"],
        "score_fn":      score_sar,
        "system":        SYS_CLASSIFICATION,
        "result_fields": ["id", "difficulty", "model", "thai_input", "particle",
                          "label", "prediction", "raw_output", "correct", "error"],
    },
    "isan": {
        "prompt_fn":      build_isan_prompt,
        "prompt_args":    ["isan_input"],
        "score_fn":       score_isan,
        "system":         SYS_GENERATION,
        "result_fields":  ["id", "difficulty", "model", "isan_input", "reference_thai",
                          "prediction", "cer", "exact_match", "error"],
    }
}

# ── Main benchmark loop ────────────────────────────────────────────────────────

def run_benchmark(task_name: str, test_set_path: str, output_path: str,
                  model_names: List[str], delay: float = 0.5) -> None:
    cfg = TASKS[task_name]
 
    # utf-8-sig strips a BOM if present, and is otherwise identical to utf-8
    with open(test_set_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
 
    total = len(rows) * len(model_names)
    done  = 0
    all_results = []  # kept in memory too, for the end-of-run summary
 
    # Open the output file once, in write mode, and flush after every row.
    # This is what makes the run crash-safe: if it dies partway (e.g. a
    # rate limit that exhausts all retries), everything written so far is
    # already on disk, not lost in memory.
    with open(output_path, "w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=cfg["result_fields"], extrasaction="ignore")
        writer.writeheader()
        outfile.flush()
 
        for row in rows:
            args = [row[col] for col in cfg["prompt_args"]]
            prompt = cfg["prompt_fn"](*args)
 
            for model_name in model_names:
                done += 1
                print(f"[{done}/{total}] {model_name} — row {row['id']}", end="\r")
                try:
                    raw    = MODELS[model_name](prompt, cfg["system"])
                    scored = cfg["score_fn"](row, raw)
                except Exception as e:
                    scored = {k: None for k in cfg["result_fields"]}
                    scored.update({"id": row["id"], "difficulty": row.get("difficulty"), "error": str(e)})
 
                scored["model"] = model_name
 
                # Write and flush immediately — this row is now safe on disk
                writer.writerow(scored)
                outfile.flush()
 
                all_results.append(scored)
                time.sleep(delay)
 
    print()  # newline after progress line
    print_summary(task_name, all_results, model_names)
    print(f"\nFull results written to {output_path}")

# ── Summary printers ───────────────────────────────────────────────────────────

def print_summary(task_name: str, results: List[dict], model_names: List[str]) -> None:
    print(f"\n{'='*60}")
    print(f"  Summary: {task_name}")
    print(f"{'='*60}")

    # ── Classification tasks ──────────────────────────────────────
    if task_name in ("end_of_turn", "sarcasm"):
        positive = {"end_of_turn": "FINISHED", "sarcasm": "SARCASTIC"}[task_name]
        for model in model_names:
            rows = [r for r in results if r["model"] == model and r.get("error") is None]
            if not rows:
                print(f"  {model:20s}  — no successful calls")
                continue
            preds = [r["prediction"] for r in rows]
            refs  = [r["label"] for r in rows]
            m = compute_f1(preds, refs, positive)
            if m["accuracy"] is None:
                print(f"  {model:20s}  — all outputs were UNKNOWN (prompt format issue?)")
                continue
            print(f"  {model:20s}  accuracy={m['accuracy']:.1%}  "
                  f"F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  "
                  f"(n={m['n']})")

    # ── Code-switching (CER) ──────────────────────────────────────
    elif task_name in ("codeswitching", "isan"):
        print("  (avg CER — lower is better)")
        for model in model_names:
            rows = [r for r in results if r["model"] == model and r.get("cer") is not None]
            if not rows:
                print(f"  {model:20s}  — no successful calls")
                continue
            avg_cer = sum(r["cer"] for r in rows) / len(rows)
            exact   = sum(1 for r in rows if r["exact_match"]) / len(rows)
            print(f"  {model:20s}  avg CER={avg_cer:.3f}  exact match={exact:.1%}  "
                  f"(n={len(rows)})")

    # ── Politeness ────────────────────────────────────────────────
    elif task_name == "politeness":
        print("  style accuracy = heuristic formal-marker check")
        print("  content sim    = character bigram Jaccard vs source (higher = less meaning drift)")
        for model in model_names:
            rows = [r for r in results
                    if r["model"] == model and r.get("style_accuracy") is not None]
            if not rows:
                print(f"  {model:20s}  — no successful calls")
                continue
            avg_style = sum(r["style_accuracy"]    for r in rows) / len(rows)
            avg_sim   = sum(r["content_similarity"] for r in rows) / len(rows)
            print(f"  {model:20s}  style accuracy={avg_style:.1%}  "
                  f"content similarity={avg_sim:.3f}  (n={len(rows)})")

    # ── Difficulty breakdown ──────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  By difficulty:")
    for diff in ["easy", "medium", "hard"]:
        sub = [r for r in results if r.get("difficulty") == diff]
        if not sub:
            continue
        print(f"\n    {diff}:")
        for model in model_names:
            m_sub = [r for r in sub if r["model"] == model]
            if not m_sub:
                continue

            if task_name in ("end_of_turn", "sarcasm"):
                correct = sum(1 for r in m_sub if r.get("correct"))
                print(f"      {model:20s}  accuracy={correct/len(m_sub):.1%}  (n={len(m_sub)})")

            elif task_name in ("codeswitching", "isan"):
                valid = [r for r in m_sub if r.get("cer") is not None]
                if valid:
                    print(f"      {model:20s}  avg CER={sum(r['cer'] for r in valid)/len(valid):.3f}  "
                          f"(n={len(valid)})")

            elif task_name == "politeness":
                valid = [r for r in m_sub if r.get("style_accuracy") is not None]
                if valid:
                    avg = sum(r["style_accuracy"] for r in valid) / len(valid)
                    print(f"      {model:20s}  style accuracy={avg:.1%}  (n={len(valid)})")

# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark LLMs on four Thai NLP tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--task",     required=True,  choices=list(TASKS.keys()),
                        help="Which task to benchmark")
    parser.add_argument("--test_set", required=True,
                        help="Path to the task's CSV test set")
    parser.add_argument("--output",   default="results.csv",
                        help="Where to write per-row results (default: results.csv)")
    parser.add_argument("--models",   nargs="+", default=list(MODELS.keys()),
                        help="Subset of models to run, e.g. --models claude typhoon")
    parser.add_argument("--delay",    type=float, default=0.5,
                        help="Seconds between API calls — increase if hitting rate limits")
    args = parser.parse_args()

    run_benchmark(args.task, args.test_set, args.output, args.models, args.delay)