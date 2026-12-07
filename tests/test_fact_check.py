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

    def test_ordinals_and_title_case_entity_boundary(self):
        article = "The Harlem Holiday Lights Parade marked its 33rd year on Nov. 18, 2024."
        supported, wrong, spelled = self.checker.check_candidates(article, [
            "Harlem Holiday Lights Parade Marks Its 33rd Year on November 18",
            "Harlem Holiday Lights Parade Marks Its 40th Year on November 18",
            "Harlem Holiday Lights Parade marks its thirty-third year",
        ])
        self.assertEqual(supported["status"], SUPPORTED)
        self.assertEqual([claim["text"] for claim in supported["claims"] if claim["kind"] == "name"],
                         ["Harlem Holiday Lights Parade"])
        self.assertEqual(wrong["status"], UNSUPPORTED)
        self.assertEqual(wrong["unsupported"], ["number:40th"])
        self.assertEqual(spelled["status"], SUPPORTED)

    def test_ordinal_in_named_parade_referenced_as_procession(self):
        article = ("The Harlem Holiday Lights Parade began after sunset. "
                   "The procession marked the celebration's 33rd year.")
        right, wrong = self.checker.check_candidates(article, [
            "Harlem Holiday Lights Parade marks its 33rd year",
            "Harlem Holiday Lights Parade marks its 40th year",
        ])
        self.assertEqual(right["status"], SUPPORTED)
        self.assertEqual(wrong["status"], UNSUPPORTED)

    def test_dates_are_verified_against_the_matching_event(self):
        article = "Acme opened the museum on June 12, 2025. Acme opened a library on June 15, 2025."
        right, wrong_day, wrong_year, same_date = self.checker.check_candidates(article, [
            "Acme Opens Museum on Jun. 12", "Acme Opens Museum on June 15",
            "Acme Opens Museum on June 12, 2026", "Acme Opens Museum on 2025-06-12",
        ])
        self.assertEqual(right["status"], SUPPORTED)
        self.assertEqual(same_date["status"], SUPPORTED)
        for result in (wrong_day, wrong_year):
            self.assertEqual(result["status"], UNSUPPORTED)
            claim = next(claim for claim in result["claims"] if claim["kind"] == "date")
            self.assertEqual(claim["reason"], "date_value_conflict")
            self.assertTrue(claim["evidence"])
            for span in claim["evidence"]:
                self.assertIn("museum", span["text"])
                self.assertEqual(span["text"], article[span["start"]:span["end"]])
        self.assertEqual(check("Acme opened the museum in June.",
                               "Acme Opened the Museum on June 12")["status"], INSUFFICIENT)

    def test_date_in_opening_phrase_can_date_the_main_event(self):
        article = "To kick off the evening on Nov. 17, Columbia lit the trees on its Manhattanville campus."
        right, wrong = self.checker.check_candidates(article, [
            "Columbia lit the trees on its Manhattanville campus on Nov. 17",
            "Columbia lit the trees on its Manhattanville campus on Nov. 18",
        ])
        self.assertEqual(right["status"], SUPPORTED)
        self.assertEqual(wrong["unsupported"], ["date:Nov. 18"])

    def test_qualified_numbers_distinguish_contradiction_from_uncertainty(self):
        article = "The parade drew 2,000 people."
        right, wrong, strictly_wrong = self.checker.check_candidates(article, [
            "Parade Draws More Than 1,000 People",
            "Parade Draws More Than 3,000 People",
            "Parade draws more than 2,000 people",
        ])
        self.assertEqual(right["status"], SUPPORTED)
        self.assertEqual(wrong["unsupported"], ["number:More Than 3,000"])
        self.assertEqual(wrong["status"], UNSUPPORTED)
        self.assertEqual(strictly_wrong["status"], UNSUPPORTED)
        self.assertEqual(check("The parade drew at least 2,000 people.",
                               "Parade draws more than 3,000 people")["status"], INSUFFICIENT)
