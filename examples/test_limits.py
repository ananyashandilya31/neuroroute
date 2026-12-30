import os

import httpx
from dotenv import load_dotenv

load_dotenv()
URL = "http://127.0.0.1:8000/v1/chat/completions"
BODY = {"messages": [{"role": "user", "content": "Say hi in three words."}]}


def send(headers=None):
    r = httpx.post(URL, json=BODY, headers=headers or {}, timeout=240)
    info = r.json()
    if r.status_code == 200:
        nr = info["neuroroute"]
        print(f"  200 ok | tier {nr['tier_used']} | free calls left: {nr['free_calls_left']} | byok: {nr['byok']}")
    else:
        print(f"  {r.status_code} {info['error']['code']}: {info['error']['message']}")


print("1) Free calls, no key header (the 6th or 7th should be blocked):")
for _ in range(7):
    send()

print("\n2) With your own key in X-BYOK-OpenRouter (should work even though free calls are gone):")
send({"X-BYOK-OpenRouter": os.getenv("OPENROUTER_API_KEY", "")})

print("\n3) With a wrong key (should say 401):")
send({"X-BYOK-OpenRouter": "not-a-real-key"})