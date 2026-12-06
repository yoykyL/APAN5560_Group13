import copy
import unittest

from compare_systems import length_stats
from rerank import ABSTAINED, SELECTED, Reranker, run


def candidate(headline, *, status="supported", evidence=None):
    return {
        "headline": headline,
        "fact_check": {
            "status": status,
            "supported": status == "supported",
            "claims": [{"status": "supported", "evidence": [evidence]}] if evidence else [],
        },
    }


def request_row(*candidates, unit="words", target=4):
    return {"id": "test1", "unit": unit, "target": target,
            "system": "b2_n5", "headline": candidates[0]["headline"] if candidates else "",
            "candidates": list(candidates)}


class RerankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reranker = Reranker()

    def test_hard_constraints_override_quality_and_cached_length(self):
        article = "City Council approves budget. City Council discusses a funding plan."
        unsupported = candidate("City Council approves budget", status="insufficient_evidence")
        too_long = {**candidate("City Council approves annual budget"), "meets_length": True}
        eligible = candidate("City Council discusses funding")
        row = request_row(unsupported, too_long, eligible)
        original = copy.deepcopy(row)
        ranked = self.reranker.rerank(article, row)
        self.assertEqual(ranked["selection"], {"status": SELECTED, "source_rank": 3})
        self.assertEqual(ranked["headline"], eligible["headline"])
        self.assertEqual(ranked["candidates"][1]["rerank"]["blocked_by"], ["length"])
        self.assertEqual(row, original)

    def test_relevance_then_original_position(self):
        article = "City Council approves budget."
        row = request_row(candidate("City Council approves festival"), candidate(article),
                          candidate(article))
        result = self.reranker.rerank(article, row)
        self.assertEqual([c["rerank"]["source_rank"] for c in result["candidates"]], [2, 3, 1])

    def test_readability_can_break_a_relevance_tie(self):
        row = request_row(candidate("City Council Council approves"), candidate("City Council approves budget"))
        result = self.reranker.rerank("City Council approves budget.", row)
        self.assertEqual(result["selection"]["source_rank"], 2)
        self.assertIn("repeated_words_or_phrase", result["candidates"][1]["rerank"]["readability_issues"])

    def test_supporting_evidence_breaks_article_coverage_tie(self):
        article = "The festival starts tomorrow. The park opens today."
        evidence = {"start": 0, "end": 29, "text": article[:29]}
        row = request_row(candidate("The park opens today", evidence=evidence),
                          candidate("The festival starts tomorrow", evidence=evidence))
        result = self.reranker.rerank(article, row)
        self.assertEqual(result["selection"]["source_rank"], 2)

    def test_abstention_preserves_candidates_and_counts_as_length_failure(self):
        row = request_row(candidate("Short", status="insufficient_evidence"),
                          candidate("Long title"), unit="chars", target=5)
        result = self.reranker.rerank("A long title and a short title.", row)
        self.assertEqual(result["selection"], {"status": ABSTAINED, "source_rank": None})
        self.assertEqual(result["headline"], "")
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(length_stats([result])["chars_ok"], "0.0%")
        self.assertEqual(length_stats([result])["all_ok"], "0.0%")

    def test_empty_headline_and_empty_pool_abstain(self):
        for row in (request_row(candidate(" "), unit="chars"), request_row()):
            with self.subTest(row=row):
                result = self.reranker.rerank("The article.", row)
                self.assertEqual(result["selection"]["status"], ABSTAINED)

    def test_stale_supporting_evidence_is_rejected(self):
        evidence = {"start": 0, "end": 7, "text": "outdated"}
        row = request_row(candidate("City Council approves budget", evidence=evidence))
        with self.assertRaisesRegex(ValueError, "evidence offsets"):
            self.reranker.rerank("City Council approves budget.", row)

    def test_paired_report_keeps_original_first_candidate_denominator(self):
        row = request_row(candidate("City Council approves budget", status="unsupported"),
                          candidate("City Council discusses budget"))
        request = {"id": row["id"], "unit": row["unit"], "target": row["target"],
                   "article": "City Council discusses budget."}
        (_,), report = run([request], [row], self.reranker)
        self.assertEqual(report["requests"], 1)
        self.assertEqual(report["b2_first_passes_both"], 0)
        self.assertEqual(report["b3_passes_both"], 1)
        self.assertEqual(report["gained_passes"], 1)
        with self.assertRaisesRegex(ValueError, "mismatched length target"):
            run([{**request, "target": 8}], [row], self.reranker)


if __name__ == "__main__":
    unittest.main()
