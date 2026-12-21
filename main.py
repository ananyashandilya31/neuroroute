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
LENGTH_LIMIT = 200   # questions longer than this many characters go to the big model
# ---------------------------------

app = FastAPI(title="NeuroRoute")


def get_text(messages):
    """Join all message contents into one string."""
    return " ".join(str(m.get("content", "")) for m in messages)


def pick_model(messages):
    """The simple rule: short -> cheap model, long -> big model."""
    if len(get_text(messages)) > LENGTH_LIMIT:
        return "T3", BIG_MODEL
    return "T0", CHEAP_MODEL


@app.get("/")
def health():
    return {"status": "ok", "name": "NeuroRoute"}


@app.post("/v1/chat/completions")
async def chat(body: dict):
    if not API_KEY:
        raise HTTPException(500, "OPENROUTER_API_KEY is not set")
    if "messages" not in body:
        raise HTTPException(400, "messages is required")

    tier, model = pick_model(body["messages"])

    start = time.perf_counter()
    async with httpx.AsyncClient() as client:
        r = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model": model, "messages": body["messages"]},
            timeout=60,
        )
    latency_ms = round((time.perf_counter() - start) * 1000)

    data = r.json()
    # add our own info so we can see what the router did
    data["neuroroute"] = {
        "tier": tier,
        "model_used": model,
        "latency_ms": latency_ms,
        "prompt_chars": len(get_text(body["messages"])),
    }
    return data