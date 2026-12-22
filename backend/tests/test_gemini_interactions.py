import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from backend.app.main import (
    choose_thinking_level,
    make_gemini_request,
    parse_gemini_response,
    should_enable_code_execution,
)


class GeminiInteractionsRuntimeTests(unittest.TestCase):
    def test_request_uses_stateless_interactions_api(self):
        request = make_gemini_request(
            "gemini-3.8-flash",
            "Research current finance data",
            use_search=True,
            thinking_level="high",
        )
        self.assertEqual(
            request.full_url,
            "https://generativelanguage.googleapis.com/v1beta/interactions",
        )
        payload = json.loads(request.data.decode("utf-8"))
        self.assertFalse(payload["store"])
        self.assertEqual(payload["model"], "gemini-3.8-flash")
        self.assertEqual(payload["generation_config"]["thinking_level"], "high")
        self.assertEqual(payload["tools"], [{"type": "google_search"}])

    def test_code_execution_is_opt_in_for_computational_tasks(self):
        request = make_gemini_request(
            "gemini-3.8-flash",
            "Calculate the regression and forecast",
            use_code_execution=True,
        )
        payload = json.loads(request.data.decode("utf-8"))
        self.assertIn({"type": "code_execution"}, payload["tools"])
        self.assertFalse(should_enable_code_execution("Write a friendly greeting"))
        self.assertTrue(should_enable_code_execution("Calculate a regression"))

    def test_reasoning_level_adapts_to_task(self):
        self.assertEqual(choose_thinking_level("Write a short greeting"), "medium")
        self.assertEqual(choose_thinking_level("Review this accounting audit"), "high")
        self.assertEqual(choose_thinking_level("Summarize a topic", use_search=True), "high")

    def test_interactions_output_and_citations_are_parsed(self):
        response = {
            "output_text": "The report is ready.",
            "steps": [{
                "type": "model_output",
                "content": [{
                    "type": "text",
                    "text": "The report is ready.",
                    "annotations": [{
                        "type": "url_citation",
                        "title": "Official source",
                        "url": "https://example.org/report",
                    }],
                }],
            }],
        }
        parsed = parse_gemini_response(json.dumps(response))
        self.assertEqual(parsed["answer"], "The report is ready.")
        self.assertEqual(parsed["sources"], [{
            "title": "Official source",
            "url": "https://example.org/report",
        }])

    def test_empty_provider_response_fails_closed(self):
        with self.assertRaises(HTTPException):
            parse_gemini_response(json.dumps({"steps": [], "output_text": ""}))

    def test_legacy_generate_content_response_remains_parseable(self):
        response = {
            "candidates": [{
                "content": {"parts": [{"text": "Legacy response"}]},
                "groundingMetadata": {
                    "groundingChunks": [{
                        "web": {"title": "Reference", "uri": "https://example.org"}
                    }]
                },
            }]
        }
        parsed = parse_gemini_response(json.dumps(response))
        self.assertEqual(parsed["answer"], "Legacy response")
        self.assertEqual(parsed["sources"][0]["url"], "https://example.org")


if __name__ == "__main__":
    unittest.main()
