import os
import time

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")

# ---- settings you can change ----
CHEAP_MODEL = "nvidia/nemotron-3.5-lightning:free"   # tier T0
BIG_MODEL = "nvidia/nemotron-3.5-super-vl:free"      # tier T3
CHEAP_MAX_TOKENS = 4000   # if the cheap model needs more than this, we escalate
LENGTH_LIMIT = 200        # only used by the benchmark's "length rule" baseline
# ---------------------------------

URL = "https://openrouter.ai/api/v1/chat/completions"

app = FastAPI(title="NeuroRoute")


async def ask(client, model, messages, max_tokens=None):
    payload = {"model": model, "messages": messages}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    start = time.perf_counter()
    r = await client.post(
        URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json=payload,
        timeout=240,
    )
    return r, round((time.perf_counter() - start) * 1000)


def safe_json(r):
    try:
        return r.json()
    except Exception:
        return {}


def problem_with(r, data):
    """Why this answer can't be used. Returns None if it looks fine."""
    if r.status_code != 200:
        return f"http_{r.status_code}"
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError):
        return "bad_reply"
    if not (choice["message"].get("content") or "").strip():
        return "empty_answer"
    if choice.get("finish_reason") == "length":
        return "cut_off"
    return None


@app.get("/")
def health():
    return {"status": "ok", "name": "NeuroRoute"}


@app.post("/v1/chat/completions")
async def chat(body: dict):
    if not API_KEY:
        raise HTTPException(500, "OPENROUTER_API_KEY is not set")
    if "messages" not in body:
        raise HTTPException(400, "messages is required")

    messages = body["messages"]
    steps = []
    t_all = time.perf_counter()

    async with httpx.AsyncClient() as client:
        # Step 1: always try the cheap model first
        r, ms = await ask(client, CHEAP_MODEL, messages, CHEAP_MAX_TOKENS)
        data = safe_json(r)
        issue = problem_with(r, data)
        steps.append({"tier": "T0", "model": CHEAP_MODEL, "latency_ms": ms, "problem": issue})
        used = "T0"

        # Step 2: if the cheap answer is unusable, escalate to the big model
        if issue:
            r, ms = await ask(client, BIG_MODEL, messages)
            data = safe_json(r)
            steps.append(
                {"tier": "T3", "model": BIG_MODEL, "latency_ms": ms, "problem": problem_with(r, data)}
            )
            used = "T3"

    if "choices" not in data:
        raise HTTPException(502, f"Both models failed: {steps}")

    data["neuroroute"] = {
        "policy": "validity_cascade",
        "tier_used": used,
        "escalated": used == "T3",
        "escalation_reason": steps[0]["problem"],
        "steps": steps,
        "total_latency_ms": round((time.perf_counter() - t_all) * 1000),
    }
    return data