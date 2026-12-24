# NeuroRoute

An AI inference gateway with an OpenAI-compatible API. It sits in front of
language models and (in later stages) picks the cheapest model that is good
enough for each question.

## Status
- [x] Stage 1: basic gateway that forwards requests to one model
- [x] Stage 2: two models and a simple length-based router
- [x] Stage 3: benchmark pipeline on GSM8K (preliminary 10-question run, full run in progress)
- [ ] Stage 4: confidence-based escalation (Value of Computation)
- [ ] Stage 5: extras (RouteShield, math check, cache, tracing, BYOK)

## How it works right now
Every request goes to `POST /v1/chat/completions`. A simple rule picks the model:
short questions go to the cheap model (T0), long ones go to the big model (T3).
The response includes a `neuroroute` block showing which tier and model answered.

## Benchmarks
The pipeline asks every question to both models once, saves the raw answers,
and then compares policies (always-cheap, always-big, random, length rule,
and an oracle) without making new API calls.

```
pip install -r benchmarks/requirements.txt
python -m benchmarks.collect 100     # collect answers (uses API requests)
python -m benchmarks.report          # build the results table
```

### Preliminary results (GSM8K, 10 questions)
<!-- paste the table from benchmarks/results/RESULTS.md here -->

This is only a pipeline check. With 10 questions the margin of error is very
large, so no policy can be called better yet. A larger run is in progress.
Cost is estimated from token counts using assumed prices, because both models
are free. Latency is rough because free models vary with load.

## How to run
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your OpenRouter key
3. `python -m uvicorn main:app --reload`
4. Open http://127.0.0.1:8000/docs