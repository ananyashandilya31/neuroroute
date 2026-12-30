import hashlib
import json
import os
import sqlite3
import time

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")   # the host's own key, never sent to clients

# ---- settings you can change ----
CHEAP_MODEL = "nvidia/nemotron-3.5-lightning:free"   # tier T0
BIG_MODEL = "nvidia/nemotron-3.5-super-vl:free"      # tier T3
CHEAP_MAX_TOKENS = 4000   # if the cheap model needs more than this, we escalate
LENGTH_LIMIT = 200        # only used by the benchmark's "length rule" baseline
CHUNK_SIZE = 20           # characters per streamed piece
FREE_CALL_CAP = 5         # free model calls per visitor
BYOK_HEADER = "x-byok-openrouter"
DB_PATH = "usage.db"
# ---------------------------------

URL = "https://openrouter.ai/api/v1/chat/completions"

app = FastAPI(title="NeuroRoute")


# ---------- errors, in the same shape OpenAI uses ----------
class GatewayError(Exception):
    def __init__(self, status, message, code):
        self.status = status
        self.message = message
        self.code = code


@app.exception_handler(GatewayError)
async def gateway_error_handler(request, exc):
    return JSONResponse(
        status_code=exc.status,
        content={"error": {"message": exc.message, "type": "neuroroute_error", "code": exc.code}},
    )


# ---------- free-call counter (SQLite) ----------
def _db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS usage (client TEXT PRIMARY KEY, used INTEGER NOT NULL)")
    return con


def take_free_call(client_id):
    """Use one free call if any are left. Returns True if allowed."""
    con = _db()
    try:
        with con:
            con.execute("INSERT OR IGNORE INTO usage (client, used) VALUES (?, 0)", (client_id,))
            cur = con.execute(
                "UPDATE usage SET used = used + 1 WHERE client = ? AND used < ?",
                (client_id, FREE_CALL_CAP),
            )
            return cur.rowcount == 1
    finally:
        con.close()


def free_calls_left(client_id):
    con = _db()
    try:
        row = con.execute("SELECT used FROM usage WHERE client = ?", (client_id,)).fetchone()
    finally:
        con.close()
    return max(0, FREE_CALL_CAP - (row[0] if row else 0))


class Budget:
    """Decides which key to use for this request and counts free calls."""

    def __init__(self, request):
        byok = (request.headers.get(BYOK_HEADER) or "").strip()
        self.byok = bool(byok)
        self.key = byok or API_KEY
        ip = request.client.host if request.client else "unknown"
        # we only keep a scrambled version of the IP, never the IP itself
        self.client_id = hashlib.sha256(ip.encode()).hexdigest()[:16]

    def allow_call(self):
        """Call this before every model call."""
        if self.byok:
            return
        if not take_free_call(self.client_id):
            raise GatewayError(
                429,
                f"Free limit reached ({FREE_CALL_CAP} calls). "
                "Send your own OpenRouter key in the X-BYOK-OpenRouter header to continue.",
                "free_limit_reached",
            )


# ---------- talking to the models ----------
async def ask(client, model, messages, key, max_tokens=None):
    payload = {"model": model, "messages": messages}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    start = time.perf_counter()
    try:
        r = await client.post(
            URL,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=240,
        )
    except httpx.HTTPError:
        raise GatewayError(502, "Could not reach the model provider.", "provider_unreachable")
    return r, round((time.perf_counter() - start) * 1000)


def safe_json(r):
    try:
        return r.json()
    except Exception:
        return {}


def check_auth(r, budget):
    if r.status_code in (401, 403):
        if budget.byok:
            raise GatewayError(401, "OpenRouter rejected your X-BYOK-OpenRouter key.", "invalid_byok_key")
        raise GatewayError(500, "The gateway's own provider key was rejected.", "server_key_problem")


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


async def run_cascade(messages, budget):
    """Cheap model first. If its answer is unusable, ask the big model."""
    steps = []
    t_all = time.perf_counter()

    async with httpx.AsyncClient() as client:
        budget.allow_call()
        r, ms = await ask(client, CHEAP_MODEL, messages, budget.key, CHEAP_MAX_TOKENS)
        check_auth(r, budget)
        data = safe_json(r)
        issue = problem_with(r, data)
        steps.append({"tier": "T0", "model": CHEAP_MODEL, "latency_ms": ms, "problem": issue})
        used = "T0"

        if issue:
            budget.allow_call()
            r, ms = await ask(client, BIG_MODEL, messages, budget.key)
            check_auth(r, budget)
            data = safe_json(r)
            steps.append(
                {"tier": "T3", "model": BIG_MODEL, "latency_ms": ms, "problem": problem_with(r, data)}
            )
            used = "T3"

    if "choices" not in data:
        raise GatewayError(502, f"Both models failed: {steps}", "models_failed")

    data["neuroroute"] = {
        "policy": "validity_cascade",
        "tier_used": used,
        "escalated": used == "T3",
        "escalation_reason": steps[0]["problem"],
        "steps": steps,
        "total_latency_ms": round((time.perf_counter() - t_all) * 1000),
        "byok": budget.byok,
        "free_calls_left": None if budget.byok else free_calls_left(budget.client_id),
    }
    return data


# ---------- streaming ----------
def sse_chunk(base, delta, finish=None, extra=None):
    """One streaming piece, in the same format OpenAI uses."""
    piece = {
        "id": base["id"],
        "object": "chat.completion.chunk",
        "created": base["created"],
        "model": base["model"],
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if extra:
        piece["neuroroute"] = extra
    return "data: " + json.dumps(piece) + "\n\n"


def stream_answer(data):
    base = {
        "id": data.get("id", "chatcmpl-neuroroute"),
        "created": data.get("created", int(time.time())),
        "model": data.get("model", "neuroroute"),
    }
    text = data["choices"][0]["message"].get("content") or ""

    yield sse_chunk(base, {"role": "assistant", "content": ""})
    for i in range(0, len(text), CHUNK_SIZE):
        yield sse_chunk(base, {"content": text[i:i + CHUNK_SIZE]})
    yield sse_chunk(base, {}, finish="stop", extra=data["neuroroute"])
    yield "data: [DONE]\n\n"


# ---------- routes ----------
@app.get("/")
def health():
    return {"status": "ok", "name": "NeuroRoute"}


@app.post("/v1/chat/completions")
async def chat(body: dict, request: Request):
    budget = Budget(request)
    if not budget.key:
        raise GatewayError(500, "The server has no OpenRouter key set.", "server_not_configured")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise GatewayError(400, "messages is required and must be a non-empty list.", "invalid_request")

    data = await run_cascade(messages, budget)

    if body.get("stream"):
        return StreamingResponse(stream_answer(data), media_type="text/event-stream")
    return data