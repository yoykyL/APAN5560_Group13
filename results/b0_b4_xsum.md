# xsum B0–B4 comparison

Requests from `requests_xsum.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 500/500 | 5.5% | 19.1% | 36.4% | 21.8% | 276/500 (55.2%) | 52/500 (10.4%) |
| B1 | 500/500 | 29.7% | 69.9% | 72.0% | 52.0% | 222/500 (44.4%) | 151/500 (30.2%) |
| B2 | 500/500 | 24.6% | 70.3% | 76.1% | 51.8% | 205/500 (41.0%) | 153/500 (30.6%) |
| B3 | 265/500 | 37.7% | 37.7% | 66.7% | 53.0% | 0/265 (0.0%) | 265/500 (53.0%) |
| B4 | 370/500 | 61.4% | 61.4% | 85.2% | 74.0% | 0/370 (0.0%) | 370/500 (74.0%) |
