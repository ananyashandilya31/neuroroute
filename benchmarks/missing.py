import json
import re
from pathlib import Path

for line in Path("benchmarks/results/gsm8k_v2.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    text = r["raw_output"]
    if not re.search(r"confidence\s*:", text, flags=re.I):
        print("-" * 60)
        print(r["qid"], r["tier"], "| gold:", r["gold"], "| chars:", len(text),
              "| completion_tokens:", r["completion_tokens"])
        print("END OF OUTPUT:", repr(text[-200:]))