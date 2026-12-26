from openai import OpenAI

# Point the normal OpenAI library at NeuroRoute instead of OpenAI.
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

print("--- normal call ---")
r = client.chat.completions.create(
    model="neuroroute",
    messages=[{"role": "user", "content": "What is 2+2? Answer in one sentence."}],
)
print(r.choices[0].message.content)

print("\n--- streaming call ---")
stream = client.chat.completions.create(
    model="neuroroute",
    messages=[{"role": "user", "content": "Name three planets, one per line."}],
    stream=True,
)
for part in stream:
    if part.choices and part.choices[0].delta.content:
        print(part.choices[0].delta.content, end="", flush=True)
print()