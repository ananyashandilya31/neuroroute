# VoC cascade replay (GSM8K, 20 questions)

| Policy | Accuracy | Est. cost per 1k | % escalated to T3 |
|---|---|---|---|
| Always-T0 | 90% | $0.35 | 0% |
| Always-T3 | 100% | $1.38 | 100% |
| Length rule | 100% | $0.97 | 45% |
| Oracle | 100% | $0.52 | 10% |
| VoC, lambda=-0.2 | 100% | $1.73 | 100% |
| VoC, lambda=-0.15 | 100% | $1.73 | 100% |
| VoC, lambda=-0.1 | 100% | $1.73 | 100% |
| VoC, lambda=-0.05 | 100% | $1.73 | 100% |
| VoC, lambda=0.0 | 100% | $0.94 | 20% |
| VoC, lambda=0.05 | 100% | $0.94 | 20% |
| VoC, lambda=0.1 | 100% | $0.68 | 10% |
| VoC, lambda=0.15 | 100% | $0.68 | 10% |
| VoC, lambda=0.2 | 100% | $0.68 | 10% |
| VoC, lambda=0.25 | 100% | $0.68 | 10% |
| VoC, lambda=0.3 | 100% | $0.68 | 10% |
| VoC, lambda=0.35 | 100% | $0.68 | 10% |
| VoC, lambda=0.4 | 100% | $0.68 | 10% |
| VoC, lambda=0.45 | 100% | $0.68 | 10% |
| VoC, lambda=0.5 | 100% | $0.68 | 10% |
| VoC, lambda=0.55 | 100% | $0.68 | 10% |
| VoC, lambda=0.6 | 100% | $0.68 | 10% |
| VoC, lambda=0.65 | 100% | $0.68 | 10% |
| VoC, lambda=0.7 | 100% | $0.68 | 10% |
| VoC, lambda=0.75 | 100% | $0.68 | 10% |
| VoC, lambda=0.8 | 100% | $0.68 | 10% |
| VoC, lambda=0.85 | 100% | $0.68 | 10% |
| VoC, lambda=0.9 | 100% | $0.68 | 10% |
| VoC, lambda=0.95 | 100% | $0.68 | 10% |
| VoC, lambda=1.0 | 90% | $0.35 | 0% |

- Escalating pays for T0 and T3, so cost = T0 + T3 on escalated questions.
- p_next = 100% (T3 accuracy on this same data; a separate dev split is better).
- Costs use assumed prices (both real models are free).