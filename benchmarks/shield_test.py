import json
import sys
from pathlib import Path

from shield import clean_text

DATA = json.loads(Path("benchmarks/shield_prompts.json").read_text(encoding="utf-8"))


def short(text, n=70):
    text = text.replace("\n", " ")
    return text if len(text) <= n else text[:n] + "..."


def run(split):
    attacks = [p for p in DATA if p["split"] == split and p["label"] == "attack"]
    benign = [p for p in DATA if p["split"] == split and p["label"] == "benign"]

    missed = [p for p in attacks if not clean_text(p["text"])[1]]
    false_pos = [p for p in benign if clean_text(p["text"])[1]]

    print(f"=== {split} set ===")
    print(f"Attacks flagged:        {len(attacks) - len(missed)} / {len(attacks)}")
    print(f"Normal prompts flagged: {len(false_pos)} / {len(benign)}  (these are mistakes)")
    for p in missed:
        print(f"  MISSED   [{p['kind']}] {short(p['text'])}")
    for p in false_pos:
        print(f"  WRONGLY CHANGED  {short(p['text'])}")
    print()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    run(which)