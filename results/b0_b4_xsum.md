# xsum B0–B4 comparison (updated checker)

Requests from `requests_xsum.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 500/500 | 5.5% | 19.1% | 36.4% | 21.8% | 284/500 (56.8%) | 50/500 (10.0%) |
| B1 | 500/500 | 29.7% | 69.9% | 72.0% | 52.0% | 229/500 (45.8%) | 144/500 (28.8%) |
| B2 | 500/500 | 24.6% | 70.3% | 76.1% | 51.8% | 213/500 (42.6%) | 152/500 (30.4%) |
| B3 | 263/500 | 37.7% | 37.7% | 65.9% | 52.6% | 0/263 (0.0%) | 263/500 (52.6%) |
| B4 | 363/500 | 60.2% | 60.2% | 83.7% | 72.6% | 0/363 (0.0%) | 363/500 (72.6%) |
