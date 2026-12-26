import json
import random
import sys
import time
from pathlib import Path

import httpx
from datasets import load_dataset

from main import API_KEY, BIG_MODEL, CHEAP_MODEL

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10   # how many questions
OUT = Path("benchmarks/results/gsm8k_v2.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

TIERS = {"T0": CHEAP_MODEL, "T3": BIG_MODEL}
PAUSE = 3.5          # seconds between calls (free limit is 20 per minute)
MAX_TOKENS = 4000    # models "think" first, so give them room to finish

PROMPT = (
    "Solve this math problem. Think step by step, then end your reply "
    "with exactly two lines in this form:\n"
    "Final answer: <number>\n"
    "Confidence: <a number from 0 to 100 showing how likely your answer is correct>\n\n{q}"
)


def load_questions(n):
    """Same random questions every time (fixed seed), so results are repeatable."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    rows = []
    for i in idx[:n]:
        gold = ds[i]["answer"].split("####")[-1].strip().replace(",", "")
        rows.append({"qid": f"gsm8k_{i}", "question": ds[i]["question"], "gold": gold})
    return rows


def retry_truncated():
    """Answers that came back empty under a smaller token limit get asked again."""
    if not OUT.exists():
        return 0
    keep, dropped = [], 0
    for line in OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        old_limit = r.get("max_tokens", 2000)
        if not r["raw_output"].strip() and old_limit < MAX_TOKENS:
            dropped += 1
        else:
            keep.append(line)
    if dropped:
        OUT.write_text("\n".join(keep) + "\n" if keep else "", encoding="utf-8")
    return dropped


def already_done():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["qid"], r["tier"]))
    return done


def call(model, question):
    start = time.perf_counter()
    r = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": PROMPT.format(q=question)}],
        },
        timeout=240,
    )
    latency_ms = round((time.perf_counter() - start) * 1000)
    return r, latency_ms


def main():
    if not API_KEY:
        sys.exit("OPENROUTER_API_KEY is not set")

    questions = load_questions(N)
    dropped = retry_truncated()
    if dropped:
        print(f"Retrying {dropped} answers that came back empty (limit was too small)")
    done = already_done()
    todo = [(q, t) for q in questions for t in TIERS if (q["qid"], t) not in done]
    print(f"{len(todo)} calls to make ({len(done)} already done)")

    for q, tier in todo:
        try:
            r, latency_ms = call(TIERS[tier], q["question"])
        except Exception as e:
            print(f"  {q['qid']} {tier}: failed ({e})")
            continue

        if r.status_code != 200:
            print(f"  {q['qid']} {tier}: HTTP {r.status_code} {r.text[:150]}")
            if r.status_code == 429:
                print("Rate limit reached. Stop here and run again later.")
                break
            continue

        data = r.json()
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
            finish = choice.get("finish_reason")
        except (KeyError, IndexError):
            print(f"  {q['qid']} {tier}: unexpected reply {str(data)[:150]}")
            continue

        usage = data.get("usage") or {}
        row = {
            "qid": q["qid"],
            "tier": tier,
            "model": TIERS[tier],
            "question_chars": len(q["question"]),
            "gold": q["gold"],
            "raw_output": text,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_ms": latency_ms,
            "finish_reason": finish,
            "max_tokens": MAX_TOKENS,
        }
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  {q['qid']} {tier}: ok ({latency_ms} ms, {finish})")
        time.sleep(PAUSE)

    print("Done. Results are in", OUT)


if __name__ == "__main__":
    main()