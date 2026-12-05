# ccnews B0–B4 comparison

Requests from `requests_ccnews.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 499/500 | 9.3% | 20.8% | 28.4% | 19.4% | 171/499 (34.3%) | 64/500 (12.8%) |
| B1 | 500/500 | 22.5% | 64.8% | 65.9% | 45.4% | 204/500 (40.8%) | 134/500 (26.8%) |
| B2 | 500/500 | 20.8% | 64.4% | 64.0% | 43.6% | 193/500 (38.6%) | 136/500 (27.2%) |
| B3 | 271/500 | 40.3% | 40.3% | 66.7% | 54.2% | 0/271 (0.0%) | 271/500 (54.2%) |
| B4 | 399/500 | 69.9% | 69.9% | 88.6% | 79.8% | 0/399 (0.0%) | 399/500 (79.8%) |
