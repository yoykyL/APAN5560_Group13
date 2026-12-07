import unittest
from pathlib import Path

from compare_systems import align_requests, joint_table
from regenerate_b4 import decoding_plan, run
from rerank import ABSTAINED, SELECTED


def candidate(headline, supported=True):
    return {"headline": headline, "fact_check": {
        "supported": supported,
        "status": "supported" if supported else "unsupported",
        "claims": [],
    }}


class Decoder:
    batch_size = 2

    def __init__(self):
        self.calls = []

    def batches(self, jobs, beams, banned):
        self.calls.append((jobs, beams, banned))
        title = "City approves budget" if len(self.calls) == 2 else "City budgets"
        yield [(request["id"], [title, title]) for request, _ in jobs]


class Checker:
    def check_candidates(self, article, headlines):
        return [candidate(headline)["fact_check"] for headline in headlines]

    def check_many(self, pairs):
        return [candidate(headline, "incorrect" not in headline)["fact_check"] for _, headline in pairs]


class Reranker:
    def rerank(self, article, row):
        return row


class RegenerationTest(unittest.TestCase):
    def test_two_rounds_apply_only_to_abstentions(self):
        request = {"id": "a", "unit": "words", "target": 3, "article": "City approves budget."}
        prior = {**request, "headline": "", "candidates": [candidate("City budgets")],
                 "selection": {"status": ABSTAINED, "source_rank": None}}
        chosen = {**prior, "id": "b", "headline": "City approves budget",
                  "candidates": [candidate("City approves budget")], "selection": {"status": SELECTED}}
        decoder = Decoder()
        results, stats = run([request, {**request, "id": "b"}], [prior, chosen],
                             decoder, Checker(), Reranker())
        self.assertEqual(results[1]["candidates"], chosen["candidates"])
        self.assertEqual(results[1]["regeneration"]["attempts"], [])
        self.assertEqual(results[0]["headline"], "City approves budget")
        self.assertEqual(results[0]["regeneration"]["attempts"][0]["novel"], 0)
        self.assertEqual([x[1] for x in decoder.calls], [10, 16])
        self.assertEqual(stats["recovered_by_attempt"], {"1": 0, "2": 1})
        self.assertEqual(stats["b4_passes_both"], 2)

    def test_shorter_prefix_and_only_explicit_conflict_bans(self):
        rejected = candidate("City approves 150 cases", False)
        rejected["fact_check"]["claims"] = [
            {"kind": "name", "status": "insufficient_evidence", "text": "City"},
            {"kind": "number", "status": "unsupported", "text": "150"},
            {"kind": "date", "status": "unsupported", "text": "Nov. 18"},
        ]
        request = {"unit": "chars", "target": 70}
        self.assertEqual(decoding_plan(request, {"candidates": [rejected]}, 1), (70, 10, ()))
        self.assertEqual(decoding_plan(request, {"candidates": [rejected]}, 2),
                         (60, 10, ("150", "Nov. 18")))

    def test_joint_uses_all_requests_and_canonical_lengths(self):
        requests = {key: {"id": key, "article": "City approves budget.", "unit": "words", "target": 3}
                    for key in ("a", "b", "c")}
        rows = [{**requests["a"], "headline": "City approves budget",
                 "candidates": [{**candidate("City approves budget"), "meets_length": False}]},
                {**requests["b"], "headline": "", "candidates": [candidate("City approves budget")],
                 "selection": {"status": ABSTAINED}},
                {**requests["c"], "headline": "City approves incorrect",
                 "candidates": [candidate("City approves incorrect")]}]
        report = joint_table("Test", Path("requests.jsonl"), {"b4": align_requests(rows, requests, "b4")},
                             {k: r["article"] for k, r in requests.items()}, Checker(), "fact_check")
        self.assertIn("1/2 (50.0%) | 1/3 (33.3%)", report)
        with self.assertRaisesRegex(SystemExit, "one headline row"):
            align_requests(rows[:-1], requests, "b4")


if __name__ == "__main__":
    unittest.main()
