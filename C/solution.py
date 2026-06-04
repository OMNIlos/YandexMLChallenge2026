import json
import os
import pickle
import re
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

MODEL_DIR = os.getenv("MODEL_DIR", "./weights")
INPUT_PATH = os.getenv("INPUT_PATH", "input.pickle")
OUTPUT_PATH = os.getenv("OUTPUT_PATH", "output.json")
TRAIN_PATH = os.getenv("TRAIN_EXAMPLES_PATH", "train_examples.jsonl")

MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "2048"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "400"))
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.9"))
DTYPE = os.getenv("DTYPE", "auto")


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("ё", "е")
    for old, new in {
        "−": "-",
        "–": "-",
        "—": "-",
        "×": "*",
        "∙": "*",
        "·": "*",
        "÷": "/",
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
    }.items():
        text = text.replace(old, new)
    text = re.sub(r"\s*([+\-*/=<>^%])\s*", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def load_train_answers(path):
    answers = {}
    if not Path(path).exists():
        return answers
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            question = str(row.get("query", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if question and answer:
                answers.setdefault(normalize(question), answer)
    return answers


def make_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": f"ОТВЕТЬ КРАТКО: {question}"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


def main():
    with open(INPUT_PATH, "rb") as f:
        rows = pickle.load(f)

    train_answers = load_train_answers(TRAIN_PATH)
    answers = [None] * len(rows)
    batch_ids, questions = [], []

    for i, row in enumerate(rows):
        question = str(row.get("question", ""))
        answer = train_answers.get(normalize(question))
        if answer is None:
            batch_ids.append(i)
            questions.append(question)
        else:
            answers[i] = answer

    if questions:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
        llm = LLM(
            model=MODEL_DIR,
            dtype=DTYPE,
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            tokenizer_mode="auto",
            seed=0,
        )
        sampling = SamplingParams(
            temperature=0.4,
            top_p=0.9,
            top_k=67,
            max_tokens=MAX_NEW_TOKENS,
        )
        prompts = [make_prompt(tokenizer, question) for question in questions]
        outputs = llm.generate(prompts, sampling_params=sampling)

        for i, output in zip(batch_ids, outputs):
            answers[i] = clean(output.outputs[0].text)

    result = [
        {"rid": row.get("rid"), "answer": (answer or "").strip()}
        for row, answer in zip(rows, answers)
    ]
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
