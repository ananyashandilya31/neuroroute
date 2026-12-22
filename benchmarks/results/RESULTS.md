# GSM8K Benchmark Results (10 Questions)

| Policy | Accuracy (95% CI) | Avg Tokens | Est. Cost / 1k | Median Latency | % T3 |
|---|---|---|---|---|---|
| Always-T0 (Cheap) | 90% (±19%) | 705 | $0.25 | 5456 ms | 0% |
| Always-T3 (Big) | 100% (±0%) | 521 | $1.07 | 7599 ms | 100% |
| Random | 100% (±0%) | 557 | $0.95 | 6384 ms | 80% |
| Length Rule | 100% (±0%) | 538 | $0.69 | 7110 ms | 60% |
| Oracle (Best Possible) | 100% (±0%) | 553 | $0.29 | 5456 ms | 10% |

## Notes
- Both models are free. Cost is estimated using assumed prices.
- Latency varies with model load.
- Length Rule sends questions longer than 200 characters to T3.
- Oracle is a theoretical best-case policy, not a real router.
- Results are based on the collected questions only.