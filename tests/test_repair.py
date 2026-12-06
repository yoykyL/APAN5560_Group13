import unittest
from unittest.mock import patch

from fact_check import FactChecker
from repair import (ABSTAINED, SELECTED, MAX_ATTEMPTS, Proposal, Repairer, article_sentence,
                    length_variants, quantity_correction, run)


class RepairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = FactChecker()
        cls.repairer = Repairer(cls.checker)

    def row(self, article, headline, target, status=ABSTAINED):
        checked, = self.checker.check_candidates(article, [headline])
        return {"id": "repair01", "system": "b3", "unit": "words", "target": target,
                "headline": headline if status == SELECTED else "",
                "candidates": [{"headline": headline, "fact_check": checked, "rerank": {"source_rank": 1}}],
                "selection": {"status": status, "source_rank": 1 if status == SELECTED else None}}

    def test_preserves_selected_b3_headline_and_evidence(self):
        article = "City College awarded 12 scholarships."
        row = self.row(article, "City College awards 12 scholarships", 5, SELECTED)
        result = self.repairer.repair(article, row)
        self.assertEqual(result["headline"], row["headline"])
        self.assertEqual(result["candidates"], row["candidates"])
        self.assertEqual(result["selection"], row["selection"])
        self.assertEqual(result["repair"], {"status": "unchanged", "attempts": []})

    def test_repairs_unique_quantity_in_the_same_context(self):
        article = ("City College awarded Alice Chen 12 scholarships, while "
                   "State University awarded Bob Li 30 scholarships.")
        row = self.row(article, "City College awards 30 scholarships", 5)
        result = self.repairer.repair(article, row)
        self.assertEqual(result["headline"], "City College awards 12 scholarships")
        candidate = result["candidates"][0]
        self.assertEqual(candidate["repair"]["method"], "quantity_correction")
        self.assertTrue(candidate["fact_check"]["supported"])
        passage = candidate["repair"]["source_evidence"]
        self.assertEqual(article[passage["start"]:passage["end"]], passage["text"])
        self.assertEqual(result["candidates"][1:], row["candidates"])

    def test_quantity_correction_refuses_ambiguous_values(self):
        article = "City College awarded 12 scholarships. City College awarded 15 scholarships."
        draft = "City College awards 30 scholarships"
        row = self.row(article, draft, 5)
        source = self.checker.prepare_article(article)
        self.assertIsNone(quantity_correction(
            self.checker.nlp(draft), source, row["candidates"][0]["fact_check"]))

    def test_length_edit_preserves_negation(self):
        article = "The college did not enroll 25 students."
        row = self.row(article, "The college did not enroll 25 students", 6)
        result = self.repairer.repair(article, row)
        self.assertEqual(result["headline"], "College did not enroll 25 students")
        self.assertEqual(result["candidates"][0]["repair"]["method"], "length_edit")

    def test_length_edit_preserves_quotes_and_predicate_articles(self):
        for text in ("NASA says 'We have a product'", "Columbia is a university"):
            with self.subTest(text=text):
                doc = self.checker.nlp(text)
                self.assertEqual(list(length_variants(doc[:], "words", len(text.split()) - 1)), [])

    def test_skips_widget_text_and_questions_as_evidence_headlines(self):
        for text in ("Image Carousel with 6 slides A carousel is a rotating set of images.",
                     "Where is Deadman's Island and who owns it?"):
            with self.subTest(text=text):
                self.assertFalse(article_sentence(self.checker.nlp(text)[:]))

    def test_rewrites_from_a_complete_relevant_evidence_sentence(self):
        article = "Dmitry Medvedev opened the museum."
        row = self.row(article, "Vladimir Medvedev opened the museum", 5)
        result = self.repairer.repair(article, row)
        self.assertEqual(result["headline"], "Dmitry Medvedev opened the museum")
        self.assertEqual(result["candidates"][0]["repair"]["method"], "evidence_rewrite")
        self.assertTrue(result["candidates"][0]["fact_check"]["supported"])

    def test_refuses_stale_evidence_on_unchanged_selection(self):
        article = "City College awarded 12 scholarships."
        row = self.row(article, "City College awards 12 scholarships", 5, SELECTED)
        with self.assertRaisesRegex(ValueError, "evidence offsets"):
            self.repairer.repair("State University awarded 12 scholarships.", row)

    def test_stops_at_attempt_limit_and_keeps_abstention(self):
        article = "The university is based in Boston."
        row = self.row(article, "Columbia University opens new center", 5)
        rejected = row["candidates"][0]["fact_check"]
        proposals = [Proposal(f"University campus opens building {i}", "evidence_rewrite", 1)
                     for i in range(4)]
        with patch.object(self.repairer, "proposals", return_value=iter(proposals)), patch.object(
            self.checker, "check_prepared", return_value=[rejected]
        ) as recheck:
            result = self.repairer.repair(article, row)
        self.assertEqual(recheck.call_count, MAX_ATTEMPTS)
        self.assertEqual(result["selection"], row["selection"])
        self.assertEqual(result["headline"], "")
        self.assertEqual(result["repair"]["status"], "no_valid_repair")

    def test_reports_b3_and_b4_on_same_requests(self):
        article = "Dmitry Medvedev opened the museum."
        row = self.row(article, "Vladimir Medvedev opened the museum", 5)
        request = {"id": row["id"], "unit": row["unit"], "target": row["target"], "article": article}
        _, metrics = run([request], [row], self.repairer)
        self.assertEqual(metrics["b3_passes_both"], 0)
        self.assertEqual(metrics["b4_passes_both"], 1)
        self.assertEqual(metrics["gained_passes"], 1)


if __name__ == "__main__":
    unittest.main()
