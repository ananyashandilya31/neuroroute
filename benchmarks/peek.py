import json
from pathlib import Path

for line in Path("benchmarks/results/gsm8k_v2.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    tail = r["raw_output"].strip().splitlines()[-2:]
    print(r["qid"], r["tier"], "| gold:", r["gold"], "|", " / ".join(tail))