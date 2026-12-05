import unittest

from fact_check import FactChecker, INSUFFICIENT, SUPPORTED, UNSUPPORTED, check


class FactCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = FactChecker()

    def test_quantity_is_bound_to_the_actor_even_within_one_sentence(self):
        article = ("City College awarded Alice Chen 12 scholarships, while "
                   "State University awarded Bob Li 30 scholarships.")
        wrong, right = self.checker.check_candidates(
            article, ["City College awards 30 scholarships", "City College awards twelve scholarships"])
        self.assertEqual(wrong["status"], UNSUPPORTED)
        self.assertIn("number:30", wrong["unsupported"])
        self.assertEqual(right["status"], SUPPORTED)

    def test_number_formats_and_currency(self):
        result = check("NASA awarded $3.5 million to Acme.", "NASA awards $3.5m to Acme")
        self.assertTrue(result["supported"])
        self.assertFalse(check("NASA awarded £3.5 million to Acme.",
                               "NASA awards $3.5m to Acme")["supported"])
        self.assertTrue(check("The school enrolled twenty-five students.",
                              "School enrolls 25 students")["supported"])

    def test_compound_subject_and_payment_period(self):
        article = "Apple revenue rose 30%, while Meta revenue rose 20%."
        self.assertFalse(check(article, "Meta revenue rises 30%")["supported"])
        self.assertFalse(check("A room costs $85 per night.", "Room costs $85 per week")["supported"])
        self.assertTrue(check("A room costs $85 per night.", "Room costs $85 a night")["supported"])

    def test_same_actor_and_verb_can_have_different_recipients(self):
        article = "NASA awarded $30 to Acme, while NASA awarded $20 to Globex."
        self.assertFalse(check(article, "NASA awards $30 to Globex")["supported"])
        self.assertTrue(check(article, "NASA awards $20 to Globex")["supported"])

    def test_units_bounds_and_ranges_are_distinct(self):
        examples = [
            ("The pilot enrolled 30 people.", "30% enrolled in pilot"),
            ("Rates rose 3 percentage points.", "Rates rise 3%"),
            ("The CDC reported at least 20 cases.", "CDC reports 20 cases"),
            ("The CDC reported 20 to 30 cases.", "CDC reports 30 cases"),
            ("The CDC reported between twenty and thirty cases.", "CDC reports 30 cases"),
            ("Revenue rose to 10%.", "Revenue rises by 10%"),
        ]
        for article, headline in examples:
            with self.subTest(headline=headline):
                self.assertFalse(check(article, headline)["supported"])
        self.assertTrue(check("The CDC reported 24 cases.", "CDC reports at least 20 cases")["supported"])

    def test_names_and_aliases(self):
        result = check("John Smith presented the report on Friday.",
                       "Jane Smith presents report on Friday")
        self.assertIn("name:Jane Smith", result["unsupported"])
        self.assertTrue(check("John Smith presented the report on Friday.",
                              "Smith presents report on Friday")["supported"])
        self.assertFalse(check("John Smith presented the report on Friday. Jane Smith listened.",
                               "Smith presents report on Friday")["supported"])
        self.assertTrue(check("The Massachusetts Institute of Technology enrolled 50 students.",
                              "MIT enrolls 50 students")["supported"])

    def test_future_and_negation(self):
        examples = [
            ("The university plans to open the center next May.", "University opens center in May"),
            ("The university plans to open the center next May. The university opened a store.",
             "University opens center in May"),
            ("The council did not approve Acme’s application.", "Council approves Acme application"),
        ]
        for article, headline in examples:
            with self.subTest(headline=headline):
                result = check(article, headline)
                self.assertEqual(result["status"], UNSUPPORTED)
                self.assertTrue(any(claim["kind"] == "event" for claim in result["claims"]))

    def test_evidence_offsets_refer_to_original_text(self):
        article = "  Café opens downtown.\n\nNASA awarded $3.5 million to Acme.  "
        result = check(article, "NASA awards $3.5m to Acme")
        self.assertTrue(result["supported"])
        for evidence in [result["evidence"], *(c["evidence"] for c in result["claims"])]:
            self.assertEqual(evidence[0]["text"], "NASA awarded $3.5 million to Acme.")
            self.assertEqual(evidence[0]["text"], article[evidence[0]["start"]:evidence[0]["end"]])

    def test_unextracted_claims_remain_unverified(self):
        result = check("Rain continued through the evening.", "")
        self.assertEqual(result["status"], INSUFFICIENT)
        self.assertFalse(result["supported"])
        self.assertEqual(result["claims"], [])
