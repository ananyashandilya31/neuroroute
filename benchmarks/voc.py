import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.report import PRICES, parse_answer
from main import LENGTH_LIMIT

RAW = Path("benchmarks/results/gsm8k_v2.jsonl")
PNG = Path("benchmarks/results/cost_accuracy.png")
OUT = Path("benchmarks/results/VOC_RESULTS.md")


def parse_conf(text):
    found = re.findall(r"confidence\s*:[\s\*]*(\d+(?:\.\d+)?)", text, flags=re.I)
    if not found:
        return None
    return max(0.0, min(float(found[-1]), 100.0)) / 100


def load():
    by_q = {}
    for line in RAW.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        pred = parse_answer(r["raw_output"])
        r["correct"] = pred is not None and abs(pred - float(r["gold"])) < 1e-6
        pin, pout = PRICES[r["tier"]]
        pt, ct = r["prompt_tokens"] or 0, r["completion_tokens"] or 0
        r["cost"] = (pt * pin + ct * pout) / 1e6
        r["conf"] = parse_conf(r["raw_output"])
        by_q.setdefault(r["qid"], {})[r["tier"]] = r
    return [t for t in by_q.values() if "T0" in t and "T3" in t]


def run(data, policy):
    """policy(t) returns (tier whose answer is used, tiers we had to pay for)."""
    correct = cost = t3_calls = 0
    for t in data:
        answer, paid = policy(t)
        correct += t[answer]["correct"]
        cost += sum(t[p]["cost"] for p in paid)
        t3_calls += "T3" in paid
    n = len(data)
    return correct / n, cost / n * 1000, 100 * t3_calls / n


def voc_policy(p_next, cost_next, lam):
    def policy(t):
        conf = t["T0"]["conf"]
        if conf is None:
            conf = 0.0   # no confidence given: treat as unsure
        if (p_next - conf) - lam * cost_next > 0:
            return "T3", ["T0", "T3"]   # escalate: we pay for both
        return "T0", ["T0"]
    return policy


def main():
    data = load()
    n = len(data)
    print(f"Questions with both answers: {n}")

    confs = [t["T0"]["conf"] for t in data if t["T0"]["conf"] is not None]
    if confs and min(confs) >= 0.95:
        print("WARNING: T0 says 95-100% sure on every question, so its confidence")
        print("cannot separate easy from hard ones. The curve below will be flat.")

    # p_next = how often T3 is right (measured here on the same data;
    # later we should measure it on a separate dev split).
    p_next = sum(t["T3"]["correct"] for t in data) / n
    cost_next = 1.0   # normalized: only one model to escalate to
    print(f"p_next (T3 accuracy) = {p_next:.0%}")

    baselines = {
        "Always-T0": lambda t: ("T0", ["T0"]),
        "Always-T3": lambda t: ("T3", ["T3"]),
        "Length rule": lambda t: ("T3", ["T3"])
        if t["T0"]["question_chars"] > LENGTH_LIMIT
        else ("T0", ["T0"]),
        "Oracle": lambda t: ("T0", ["T0"])
        if t["T0"]["correct"] or not t["T3"]["correct"]
        else ("T3", ["T3"]),
    }
    base = {name: run(data, p) for name, p in baselines.items()}

    lams = [round(-0.2 + 0.05 * i, 2) for i in range(25)]   # -0.2 ... 1.0
    sweep = [(lam, *run(data, voc_policy(p_next, cost_next, lam))) for lam in lams]

    lines = [
        f"# VoC cascade replay (GSM8K, {n} questions)",
        "",
        "| Policy | Accuracy | Est. cost per 1k | % escalated to T3 |",
        "|---|---|---|---|",
    ]
    for name, (acc, cost, pct) in base.items():
        lines.append(f"| {name} | {acc:.0%} | ${cost:.2f} | {pct:.0f}% |")
    for lam, acc, cost, pct in sweep:
        lines.append(f"| VoC, lambda={lam} | {acc:.0%} | ${cost:.2f} | {pct:.0f}% |")
    lines += [
        "",
        "- Escalating pays for T0 and T3, so cost = T0 + T3 on escalated questions.",
        f"- p_next = {p_next:.0%} (T3 accuracy on this same data; a separate dev split is better).",
        "- Costs use assumed prices (both real models are free).",
    ]
    text = "\n".join(lines)
    print()
    print(text)
    OUT.write_text(text, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        [s[2] for s in sweep],
        [s[1] * 100 for s in sweep],
        "-o",
        label="VoC cascade (lambda sweep)",
    )
    for name, (acc, cost, _) in base.items():
        ax.scatter(cost, acc * 100, s=80, zorder=3)
        ax.annotate(name, (cost, acc * 100), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Estimated cost per 1k requests ($, assumed prices)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Cost vs accuracy on GSM8K ({n} questions)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(PNG, dpi=150, bbox_inches="tight")
    print("\nSaved:", OUT, "and", PNG)


if __name__ == "__main__":
    main()
    