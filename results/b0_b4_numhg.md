# numhg B0–B4 comparison

Requests from `requests_numhg.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1000/1000 | 7.0% | 17.6% | 21.3% | 14.4% | 332/1000 (33.2%) | 92/1000 (9.2%) |
| B1 | 1000/1000 | 25.2% | 67.8% | 72.1% | 49.4% | 527/1000 (52.7%) | 228/1000 (22.8%) |
| B2 | 1000/1000 | 25.8% | 67.6% | 71.3% | 49.3% | 510/1000 (51.0%) | 240/1000 (24.0%) |
| B3 | 481/1000 | 39.3% | 39.3% | 56.4% | 48.1% | 0/481 (0.0%) | 481/1000 (48.1%) |
| B4 | 723/1000 | 63.0% | 63.0% | 81.0% | 72.3% | 0/723 (0.0%) | 723/1000 (72.3%) |
