import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app

ARTICLE = "  Café staff celebrated.\n\nCity College awarded 12 scholarships."
GOOD = "City College awards 12 scholarships"
ALTERNATIVE = "City College awarded 12 scholarships"
WRONG = "City College awards 30 scholarships"


class Decoder:
    device = "cpu"
    batch_size = 1

    def __init__(self, by_call):
        self.by_call = by_call
        self.calls = []

    def batches(self, jobs, beams, banned):
        index = len(self.calls)
        self.calls.append(beams)
        yield [(request["id"], self.by_call[index]) for request, _ in jobs]


class ApiTest(unittest.TestCase):
    def generate(self, decoder, **fields):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "model.safetensors").touch()
            with patch.dict(os.environ, HEADLINE_MODEL_DIR=directory), patch("api.B2Decoder", return_value=decoder) as load:
                with TestClient(app) as client:
                    self.assertTrue(client.get("/health").json()["generation_ready"])
                    payload = {"article": ARTICLE, "unit": "words", "target": 5, **fields}
                    response = client.post("/generate", json=payload)
                load.assert_called_once()
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_check_only_mode_preserves_evidence_offsets_and_handles_model_availability(self):
        with patch.dict(os.environ, HEADLINE_MODEL_DIR=""), TestClient(app) as client:
            self.assertEqual(client.get("/health").json(), {
                "status": "ok", "generation_ready": False, "device": None,
            })
            response = client.post("/check", json={
                "article": ARTICLE, "headline": GOOD, "length": {"unit": "words", "target": 5},
            })
            self.assertEqual(response.status_code, 200)
            checked = response.json()
            self.assertTrue(checked["supported"] and checked["meets_length"])
            self.assertEqual(checked["words"], 5)
            for evidence in [*checked["evidence"], *(e for c in checked["claims"] for e in c["evidence"])]:
                self.assertEqual(ARTICLE[evidence["start"]:evidence["end"]], evidence["text"])
            conflict = client.post("/check", json={"article": ARTICLE, "headline": WRONG}).json()
            self.assertFalse(conflict["supported"])
            self.assertIsNone(conflict["meets_length"])
            self.assertEqual(client.post("/generate", json={
                "article": ARTICLE, "unit": "words", "target": 5,
            }).status_code, 503)
            self.assertEqual(client.get("/docs").status_code, 200)

    def test_b3_returns_only_qualifying_unique_candidates(self):
        decoder = Decoder([[WRONG, GOOD, GOOD]])
        result = self.generate(decoder, k=2)
        self.assertEqual(decoder.calls, [5])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["headline"], GOOD)
        self.assertEqual(result["unmet_constraints"], ["candidate_count"])
        self.assertEqual([c["source"] for c in result["candidates"]], ["b3"])
        self.assertEqual(result["repair_attempts"], [])

    def test_b4_can_return_multiple_qualifying_alternatives(self):
        decoder = Decoder([[WRONG], [GOOD, ALTERNATIVE]])
        result = self.generate(decoder, k=2)
        self.assertEqual(decoder.calls, [5, 10])
        self.assertEqual(result["status"], "complete")
        self.assertEqual({c["headline"] for c in result["candidates"]}, {GOOD, ALTERNATIVE})
        self.assertTrue(all(c["source"] == "b4" and c["regeneration_attempt"] == 1
                            for c in result["candidates"]))
        self.assertEqual(result["repair_attempts"][0]["fact_supported"], 2)

    def test_failed_repairs_return_explicit_abstention_and_preview(self):
        decoder = Decoder([[WRONG], [WRONG], [WRONG]])
        result = self.generate(decoder)
        self.assertEqual(decoder.calls, [5, 10, 16])
        self.assertEqual(result["status"], "no_eligible_candidate")
        self.assertIsNone(result["headline"])
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["best_unqualified"]["headline"], WRONG)
        self.assertIn("fact_check", result["unmet_constraints"])
        self.assertEqual(len(result["repair_attempts"]), 2)

    def test_char_limit_and_disable_repair(self):
        decoder = Decoder([[GOOD]])
        result = self.generate(decoder, unit="chars", target=len(GOOD), k=1, repair=False)
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["candidates"][0]["meets_length"])
        self.assertEqual(decoder.calls, [5])
        decoder = Decoder([[GOOD]])
        result = self.generate(decoder, unit="chars", target=len(GOOD) - 1, k=1, repair=False)
        self.assertEqual(result["status"], "no_eligible_candidate")
        self.assertIn("length", result["unmet_constraints"])
        self.assertEqual(decoder.calls, [5])

    def test_validation_rejects_blank_text_and_invalid_targets(self):
        with patch.dict(os.environ, HEADLINE_MODEL_DIR=""), TestClient(app) as client:
            self.assertEqual(client.post("/check", json={"article": "   ", "headline": GOOD}).status_code, 422)
            for target in (True, "5", 33, 0):
                response = client.post("/generate", json={"article": ARTICLE, "unit": "words", "target": target})
                self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
