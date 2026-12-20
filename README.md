# NeuroRoute

An AI inference gateway with an OpenAI-compatible API. It sits in front of
language models and (in later stages) picks the cheapest model that is good
enough for each question.

## Status
- [x] Stage 1: basic gateway that forwards requests to one model
- [ ] Stage 2: multiple models and a simple router
- [ ] Stage 3: benchmarks and baselines
- [ ] Stage 4: confidence-based escalation (Value of Computation)

## How to run
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your OpenRouter key
3. `python -m uvicorn main:app --reload`
4. Open http://127.0.0.1:8000/docs
