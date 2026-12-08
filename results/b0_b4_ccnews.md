# ccnews B0–B4 comparison (updated checker)

Requests from `requests_ccnews.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 499/500 | 9.3% | 20.8% | 28.4% | 19.4% | 170/499 (34.1%) | 66/500 (13.2%) |
| B1 | 500/500 | 22.5% | 64.8% | 65.9% | 45.4% | 202/500 (40.4%) | 134/500 (26.8%) |
| B2 | 500/500 | 20.8% | 64.4% | 64.0% | 43.6% | 194/500 (38.8%) | 132/500 (26.4%) |
| B3 | 270/500 | 40.3% | 40.3% | 66.3% | 54.0% | 0/270 (0.0%) | 270/500 (54.0%) |
| B4 | 397/500 | 70.3% | 70.3% | 87.5% | 79.4% | 0/397 (0.0%) | 397/500 (79.4%) |
