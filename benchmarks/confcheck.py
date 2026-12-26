import json
import re
from pathlib import Path

from benchmarks.report import parse_answer

RAW = Path("benchmarks/results/gsm8k_v2.jsonl")


def parse_conf(text):
    found = re.findall(r"confidence\s*:[\s\*]*(\d+(?:\.\d+)?)", text, flags=re.I)
    return float(found[-1]) if found else None


rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines()]

for tier in ("T0", "T3"):
    rs = [r for r in rows if r["tier"] == tier]
    right, wrong, missing = [], [], 0
    for r in rs:
        pred = parse_answer(r["raw_output"])
        conf = parse_conf(r["raw_output"])
        if conf is None:
            missing += 1
            continue
        ok = pred is not None and abs(pred - float(r["gold"])) < 1e-6
        (right if ok else wrong).append(conf)

    def avg(x):
        return f"{sum(x) / len(x):.0f}" if x else "n/a"

    print(f"{tier}: {len(rs)} answers | correct: {len(right)} | wrong: {len(wrong)} | no confidence line: {missing}")
    print(f"   avg confidence when correct: {avg(right)}")
    print(f"   avg confidence when wrong:   {avg(wrong)}")
    print(f"   answers with confidence 100: {sum(c == 100 for c in right + wrong)}")