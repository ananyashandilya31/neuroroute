import asyncio
import hashlib
import hmac
import json
import os
import sqlite3
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from math_checker import find_wrong_equations, local_math_answer
from shield import sanitize

load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")     # the host's own key, never sent to clients
ADMIN_SECRET = os.getenv("ADMIN_SECRET")      # lets the host force a tier. If unset, forcing is off.

# ---- settings you can change ----
CHEAP_MODEL = "nvidia/nemotron-3.5-lightning:free"   # tier T0
BIG_MODEL = "nvidia/nemotron-3.5-super-vl:free"      # tier T3
CHEAP_MAX_TOKENS = 4000   # if the cheap model needs more than this, we escalate
LENGTH_LIMIT = 200        # only used by the benchmark's "length rule" baseline
CHUNK_SIZE = 20           # characters per streamed piece
FREE_CALL_CAP = 5         # free model calls per visitor
BYOK_HEADER = "x-byok-openrouter"
DB_PATH = "usage.db"
# Both real models are free, so the demo shows ESTIMATED cost using these example prices
# (dollars per 1 million tokens: input, output). Replace with real prices of similar paid models.
ASSUMED_PRICES = {"T0": (0.10, 0.40), "T3": (0.60, 2.40)}
# ---------------------------------

URL = "https://openrouter.ai/api/v1/chat/completions"
DEMO_PAGE = Path(__file__).with_name("demo.html")

# policies the live demo can compare (only used by /v1/trace)
POLICIES = {"neuroroute": None, "always_big": "T3", "always_cheap": "T0"}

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


# ---------- trust boundary: who may choose the tier ----------
def trusted_force_tier(request):
    """Only a trusted header can choose the tier. Words inside the prompt never can.
    Returns (tier or None, note for the trace)."""
    wanted = (request.headers.get("x-neuroroute-force-tier") or "").strip().upper()
    if not wanted:
        return None, "not_requested"
    given = request.headers.get("x-neuroroute-admin") or ""
    if (
        ADMIN_SECRET
        and wanted in ("T0", "T3")
        and hmac.compare_digest(given.encode(), ADMIN_SECRET.encode())
    ):
        return wanted, "accepted"
    return None, "ignored"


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
    if find_wrong_equations(choice["message"].get("content") or ""):
        return "math_error"
    return None


def assumed_cost(tier, data):
    """Estimated dollars for one model call, from token counts and the assumed prices."""
    usage = (data or {}).get("usage") or {}
    price_in, price_out = ASSUMED_PRICES[tier]
    tokens_in = usage.get("prompt_tokens") or 0
    tokens_out = usage.get("completion_tokens") or 0
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def _emit(emit, **event):
    """Send a live trace event, if anyone is listening."""
    if emit:
        emit(event)


async def run_cascade(messages, budget, force=None, shield_report=None, emit=None):
    """Cheap model first. If its answer is unusable, ask the big model.
    `force` (T0 or T3) only ever comes from a trusted header or the demo's policy picker."""
    steps = []
    t_all = time.perf_counter()
    used = None
    data = {}
    reason = None
    cost = 0.0

    async with httpx.AsyncClient() as client:
        if force != "T3":
            budget.allow_call()
            _emit(emit, type="tier_start", tier="T0", model=CHEAP_MODEL)
            r, ms = await ask(client, CHEAP_MODEL, messages, budget.key, CHEAP_MAX_TOKENS)
            check_auth(r, budget)
            data = safe_json(r)
            reason = problem_with(r, data)
            c = assumed_cost("T0", data)
            cost += c
            steps.append(
                {"tier": "T0", "model": CHEAP_MODEL, "latency_ms": ms, "problem": reason, "cost_assumed": c}
            )
            _emit(emit, type="tier_done", tier="T0", model=CHEAP_MODEL, latency_ms=ms, problem=reason, cost_assumed=c)
            used = "T0"
        else:
            reason = "forced_tier"

        if reason and force != "T0":
            if force != "T3":
                _emit(emit, type="escalate", reason=reason)
            budget.allow_call()
            _emit(emit, type="tier_start", tier="T3", model=BIG_MODEL)
            r, ms = await ask(client, BIG_MODEL, messages, budget.key)
            check_auth(r, budget)
            data = safe_json(r)
            problem = problem_with(r, data)
            c = assumed_cost("T3", data)
            cost += c
            steps.append(
                {"tier": "T3", "model": BIG_MODEL, "latency_ms": ms, "problem": problem, "cost_assumed": c}
            )
            _emit(emit, type="tier_done", tier="T3", model=BIG_MODEL, latency_ms=ms, problem=problem, cost_assumed=c)
            used = "T3"

    if "choices" not in data:
        raise GatewayError(502, f"Both models failed: {steps}", "models_failed")

    data["neuroroute"] = {
        "policy": "validity_cascade",
        "tier_used": used,
        "escalated": used == "T3" and force != "T3",
        "escalation_reason": reason if used == "T3" and force != "T3" else None,
        "steps": steps,
        "total_latency_ms": round((time.perf_counter() - t_all) * 1000),
        "cost_assumed_total": cost,
        "byok": budget.byok,
        "free_calls_left": None if budget.byok else free_calls_left(budget.client_id),
        "shield": shield_report,
    }
    return data


def build_local_answer(text, budget, shield_report, started):
    """An answer computed here with no model call: free, instant, exact."""
    return {
        "id": "chatcmpl-mathcheck",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "neuroroute-mathcheck",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "neuroroute": {
            "policy": "math_check",
            "tier_used": "MATH",
            "escalated": False,
            "escalation_reason": None,
            "steps": [],
            "total_latency_ms": round((time.perf_counter() - started) * 1000),
            "cost_assumed_total": 0.0,
            "byok": budget.byok,
            "free_calls_left": None if budget.byok else free_calls_left(budget.client_id),
            "shield": shield_report,
        },
    }


async def handle(messages, budget, force, force_note, emit=None):
    """RouteShield, then the math check, then the cascade.
    Used by both the normal API and the live trace."""
    started = time.perf_counter()
    clean, report = sanitize(messages)
    report["force_tier_header"] = force_note
    _emit(emit, type="shield", flagged=report["flagged"], rules=report["rules"],
          removed_pieces=report["removed_pieces"])

    local = local_math_answer(clean) if force is None else None
    if local:
        _emit(emit, type="math_check", hit=True, skipped=False, answer=local)
        return build_local_answer(local, budget, report, started)

    _emit(emit, type="math_check", hit=False, skipped=force is not None)
    return await run_cascade(clean, budget, force, report, emit)


# ---------- streaming (OpenAI style) ----------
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


@app.get("/demo")
def demo():
    return FileResponse(DEMO_PAGE, media_type="text/html")


def check_request(body, request):
    """Shared checks for both endpoints. Returns (budget, messages)."""
    budget = Budget(request)
    if not budget.key:
        raise GatewayError(500, "The server has no OpenRouter key set.", "server_not_configured")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise GatewayError(400, "messages is required and must be a non-empty list.", "invalid_request")
    return budget, messages


@app.post("/v1/chat/completions")
async def chat(body: dict, request: Request):
    budget, messages = check_request(body, request)
    force, note = trusted_force_tier(request)
    data = await handle(messages, budget, force, note)

    if body.get("stream"):
        return StreamingResponse(stream_answer(data), media_type="text/event-stream")
    return data


@app.post("/v1/trace")
async def trace(body: dict, request: Request):
    """Runs a request and streams what the gateway is doing, step by step (for the demo page).
    body.policy: neuroroute (default), always_big, or always_cheap. Calls count against the
    same free-call cap, or use the visitor's own key."""
    budget, messages = check_request(body, request)
    policy = body.get("policy", "neuroroute")
    if policy not in POLICIES:
        raise GatewayError(400, f"policy must be one of: {', '.join(POLICIES)}.", "invalid_request")

    queue = asyncio.Queue()

    def emit(event):
        queue.put_nowait(event)

    async def worker():
        try:
            data = await handle(messages, budget, POLICIES[policy], "not_requested", emit)
            nr = data["neuroroute"]
            emit({
                "type": "final",
                "policy": policy,
                "answer": data["choices"][0]["message"].get("content") or "",
                "tier_used": nr["tier_used"],
                "escalated": nr["escalated"],
                "total_latency_ms": nr["total_latency_ms"],
                "cost_assumed": nr["cost_assumed_total"],
                "free_calls_left": nr["free_calls_left"],
            })
        except GatewayError as e:
            emit({"type": "error", "code": e.code, "message": e.message})
        except Exception:
            emit({"type": "error", "code": "internal_error", "message": "Something went wrong."})
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(worker())

    async def events():
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield "data: " + json.dumps(event) + "\n\n"
        finally:
            task.cancel()   # stop the work if the visitor closes the page

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )