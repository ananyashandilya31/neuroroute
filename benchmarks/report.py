
import json
import math
import random
import re
from pathlib import Path

from main import LENGTH_LIMIT

RAW = Path("benchmarks/results/gsm8k_raw.jsonl")
OUT = Path("benchmarks/results/RESULTS.md")

# Assumed prices in dollars per 1 million tokens.
# These are estimates, NOT actual charges for the free models.
PRICES = {
    "T0": (0.10, 0.40),
    "T3": (0.60, 2.40)
}


def parse_answer(text):
    """Extract the final numerical answer."""

    found = re.findall(
        r"final answer\s*:\s*[\*\$]*(-?[\d,]*\.?\d+)",
        text,
        flags=re.I
    )

    if not found:
        return None

    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def load():
    by_q = {}

    for line in RAW.read_text(encoding="utf-8").splitlines():

        r = json.loads(line)

        pred = parse_answer(r["raw_output"])

        r["parsed"] = pred is not None

        r["correct"] = (
            pred is not None
            and abs(pred - float(r["gold"])) < 1e-6
        )

        pin, pout = PRICES[r["tier"]]

        pt = r["prompt_tokens"] or 0
        ct = r["completion_tokens"] or 0

        r["tokens"] = pt + ct

        r["cost"] = (pt * pin + ct * pout) / 1_000_000

        by_q.setdefault(r["qid"], {})[r["tier"]] = r

    # Only use questions having both model responses.
    return {
        q: t for q, t in by_q.items()
        if "T0" in t and "T3" in t
    }


def evaluate(data, choose):

    rows = [t[choose(t)] for t in data.values()]

    n = len(rows)

    if n == 0:
        raise ValueError("No complete question pairs found.")

    acc = sum(r["correct"] for r in rows) / n

    ci = 1.96 * math.sqrt(acc * (1 - acc) / n)

    avg_tokens = sum(r["tokens"] for r in rows) / n

    cost_1k = sum(r["cost"] for r in rows) / n * 1000

    lats = sorted(r["latency_ms"] for r in rows)

    # Correct median calculation
    mid = n // 2

    if n % 2 == 0:
        p50 = (lats[mid - 1] + lats[mid]) / 2
    else:
        p50 = lats[mid]

    pct_t3 = (
        100 * sum(r["tier"] == "T3" for r in rows) / n
    )

    return acc, ci, avg_tokens, cost_1k, p50, pct_t3


def main():

    data = load()

    n = len(data)

    if n == 0:
        raise ValueError(
            "No complete T0/T3 pairs. Check your raw results file."
        )

    print(f"Questions with both answers: {n}")

    # Check model accuracy
    for tier in ("T0", "T3"):

        rows = [t[tier] for t in data.values()]

        acc = sum(r["correct"] for r in rows) / n

        unparsed = sum(not r["parsed"] for r in rows)

        print(
            f"{tier}: Accuracy {acc:.0%}, "
            f"No answer found: {unparsed}"
        )

    rng = random.Random(0)

    policies = {

        "Always-T0 (Cheap)": lambda t: "T0",

        "Always-T3 (Big)": lambda t: "T3",

        "Random": lambda t: rng.choice(["T0", "T3"]),

        "Length Rule": lambda t:
            "T3" if t["T0"]["question_chars"] > LENGTH_LIMIT
            else "T0",

        "Oracle (Best Possible)": lambda t:
            "T0" if t["T0"]["correct"] else "T3"
    }

    lines = [

        f"# GSM8K Benchmark Results ({n} Questions)",

        "",

        "| Policy | Accuracy (95% CI) | Avg Tokens | Est. Cost / 1k | Median Latency | % T3 |",

        "|---|---|---|---|---|---|"
    ]

    for name, choose in policies.items():

        acc, ci, tok, cost, p50, pct = evaluate(
            data, choose
        )

        lines.append(

            f"| {name} | {acc:.0%} (±{ci:.0%}) "
            f"| {tok:.0f} | ${cost:.2f} "
            f"| {p50:.0f} ms | {pct:.0f}% |"

        )

    lines += [

        "",

        "## Notes",

        "- Both models are free. Cost is estimated using assumed prices.",

        "- Latency varies with model load.",

        f"- Length Rule sends questions longer than {LENGTH_LIMIT} characters to T3.",

        "- Oracle is a theoretical best-case policy, not a real router.",

        "- Results are based on the collected questions only."
    ]

    report = "\n".join(lines)

    print("\n", report)

    OUT.write_text(report, encoding="utf-8")

    print("\nSaved to:", OUT)


if __name__ == "__main__":
    main()
