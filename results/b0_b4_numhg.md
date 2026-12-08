# numhg B0–B4 comparison (updated checker)

Requests from `requests_numhg.jsonl`. Checker `fact_check`.
Overall length and joint pass use all requests. Word and character rates use their respective request groups. Unverified rate uses returned headlines.

| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1000/1000 | 7.0% | 17.6% | 21.3% | 14.4% | 342/1000 (34.2%) | 88/1000 (8.8%) |
| B1 | 1000/1000 | 25.2% | 67.8% | 72.1% | 49.4% | 538/1000 (53.8%) | 220/1000 (22.0%) |
| B2 | 1000/1000 | 25.8% | 67.6% | 71.3% | 49.3% | 537/1000 (53.7%) | 226/1000 (22.6%) |
| B3 | 473/1000 | 39.0% | 39.0% | 55.0% | 47.3% | 0/473 (0.0%) | 473/1000 (47.3%) |
| B4 | 710/1000 | 60.5% | 60.5% | 80.8% | 71.0% | 0/710 (0.0%) | 710/1000 (71.0%) |
