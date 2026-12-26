# VoC cascade replay (GSM8K, 20 questions)

| Policy | Accuracy | Est. cost per 1k | % escalated to T3 |
|---|---|---|---|
| Always-T0 | 90% | $0.27 | 0% |
| Always-T3 | 95% | $1.37 | 100% |
| Length rule | 95% | $0.96 | 45% |
| Oracle | 95% | $0.30 | 5% |
| VoC, lambda=-0.2 | 95% | $1.64 | 100% |
| VoC, lambda=-0.15 | 95% | $1.64 | 100% |
| VoC, lambda=-0.1 | 95% | $1.64 | 100% |
| VoC, lambda=-0.05 | 95% | $0.85 | 20% |
| VoC, lambda=0.0 | 95% | $0.59 | 10% |
| VoC, lambda=0.05 | 95% | $0.59 | 10% |
| VoC, lambda=0.1 | 95% | $0.59 | 10% |
| VoC, lambda=0.15 | 95% | $0.59 | 10% |
| VoC, lambda=0.2 | 95% | $0.59 | 10% |
| VoC, lambda=0.25 | 95% | $0.59 | 10% |
| VoC, lambda=0.3 | 95% | $0.59 | 10% |
| VoC, lambda=0.35 | 95% | $0.59 | 10% |
| VoC, lambda=0.4 | 95% | $0.59 | 10% |
| VoC, lambda=0.45 | 95% | $0.59 | 10% |
| VoC, lambda=0.5 | 95% | $0.59 | 10% |
| VoC, lambda=0.55 | 95% | $0.59 | 10% |
| VoC, lambda=0.6 | 95% | $0.59 | 10% |
| VoC, lambda=0.65 | 95% | $0.59 | 10% |
| VoC, lambda=0.7 | 95% | $0.59 | 10% |
| VoC, lambda=0.75 | 95% | $0.59 | 10% |
| VoC, lambda=0.8 | 95% | $0.59 | 10% |
| VoC, lambda=0.85 | 95% | $0.59 | 10% |
| VoC, lambda=0.9 | 95% | $0.59 | 10% |
| VoC, lambda=0.95 | 90% | $0.27 | 0% |
| VoC, lambda=1.0 | 90% | $0.27 | 0% |

- Escalating pays for T0 and T3, so cost = T0 + T3 on escalated questions.
- p_next = 95% (T3 accuracy on this same data; a separate dev split is better).
- Costs use assumed prices (both real models are free).