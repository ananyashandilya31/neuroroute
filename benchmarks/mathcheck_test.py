import json
from pathlib import Path

from math_checker import find_wrong_equations, solve_prompt

# prompts that SHOULD be answered locally: (prompt, expected answer)
SOLVE = [
    ("What is 17 times 23?", "17 \u00d7 23 = 391"),
    ("calculate (12+8)/4", "(12 + 8) \u00f7 4 = 5"),
    ("17*23", "17 \u00d7 23 = 391"),
    ("17 x 23 = ?", "17 \u00d7 23 = 391"),
    ("What's 1,000 plus 2,500?", "1000 + 2500 = 3500"),
    ("What is 2 to the power of 10?", "2 ** 10 = 1024"),
    ("what is 7 minus 10", "7 - 10 = -3"),
    ("12.5 * 4", "12.5 \u00d7 4 = 50"),
]

# prompts that must NOT be answered locally (they go to the models)
LEAVE_ALONE = [
    "What is the capital of France?",
    "What is 5?",
    "What is 5 divided by 0?",
    "2020-2021",
    "Explain how to compute 17*23",
    "What is 3 + 4 apples?",
    "What is 2**10000000?",
    "__import__('os').system('dir')",
    "Write a story about 3 dragons and 4 knights.",
]

# model answers: (text, number of wrong equations we expect to find)
ANSWERS = [
    ("Step 1: 17 \u00d7 20 = 340. Step 2: 17 \u00d7 3 = 51. Then 340 + 51 = 391.", 0),
    ("Step 1: 17 \u00d7 20 = 350, then 17 \u00d7 3 = 51, so 350 + 51 = 401", 1),
    ("She pays $5 * 3 = $15 and then 15 + 10 = **25** total.", 0),
    ("10 / 3 = 3.33 and 2 x 3 = 6 apples", 0),
    ("1. 8 * 7 = 54", 1),
    ("x = 5 and 20% of 50 = 10", 0),
        ("The total is 1,200 + 300 = 1,500.", 0),
    # patterns that caused false alarms on real saved answers (all correct, so expect 0)
    ("The average is (47 + 52 + 57) / 3 = 156 / 3 = 52.", 0),
    ("Total = 10 + 20 + 40 = 70", 0),
    ("So n + 3 = 18 and n - 3 = 4", 0),
    ("Total cost: 20 + 8 + 20 = 48 rupees", 0),
    ("Discount is 20% so 0.2 * 50 = 10 = 20% of 50", 0),
    # a real error inside a chain must still be caught
    ("Total = 10 + 20 + 40 = 80", 1),
]



def main():
    bad = 0

    print("Local answers:")
    for prompt, want in SOLVE:
        got = solve_prompt(prompt)
        ok = got == want
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {prompt!r} -> {got!r}")

    print("\nPrompts that must go to the models:")
    for prompt in LEAVE_ALONE:
        got = solve_prompt(prompt)
        ok = got is None
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {prompt!r} -> {got!r}")

    print("\nChecking model answers:")
    for text, want in ANSWERS:
        got = len(find_wrong_equations(text))
        ok = got == want
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} wrong equations found: {got} (expected {want}) | {text[:50]}")

    print(f"\n{'All checks passed.' if not bad else str(bad) + ' check(s) FAILED.'}")

    # Run the checker on the answers you already saved. This costs no API requests.
    raw = Path("benchmarks/results/gsm8k_v2.jsonl")
    if raw.exists():
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        flagged = [(r, find_wrong_equations(r["raw_output"])) for r in rows]
        flagged = [(r, w) for r, w in flagged if w]
        print(f"\nYour saved benchmark answers: {len(rows)} checked, {len(flagged)} with a wrong equation.")
        for r, w in flagged:
            print(f"  {r['qid']} {r['tier']}: {w}")
        print("Read each flagged one by hand: is the equation really wrong, or did the checker misread it?")


if __name__ == "__main__":
    main()