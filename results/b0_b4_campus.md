# campus B0–B4 comparison (updated checker)

Requests from `requests_campus.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 68/68 | 7.4% | 14.8% | 22.0% | 16.2% | 16/68 (23.5%) | 6/68 (8.8%) |
| B1 | 68/68 | 33.3% | 59.3% | 48.8% | 42.6% | 24/68 (35.3%) | 21/68 (30.9%) |
| B2 | 68/68 | 25.9% | 55.6% | 61.0% | 47.1% | 26/68 (38.2%) | 23/68 (33.8%) |
| B3 | 38/68 | 37.0% | 37.0% | 68.3% | 55.9% | 0/38 (0.0%) | 38/68 (55.9%) |
| B4 | 55/68 | 59.3% | 59.3% | 95.1% | 80.9% | 0/55 (0.0%) | 55/68 (80.9%) |
