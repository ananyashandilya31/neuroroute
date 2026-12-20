import os
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")

app = FastAPI(title="NeuroRoute")

@app.get("/")
def health():
    return {"status": "ok", "name": "NeuroRoute"}

@app.post("/v1/chat/completions")
async def chat(body: dict):
    if not API_KEY:
        raise HTTPException(500, "OPENROUTER_API_KEY is not set")
    if "messages" not in body:
        raise HTTPException(400, "messages is required")

    async with httpx.AsyncClient() as client:
        r = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model": "openrouter/free", "messages": body["messages"]},
            timeout=60,
        )
    return r.json()