import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gemini_chat import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    GeminiChatError,
    generate_project_answer,
    load_project_context,
)


class GeminiChatTests(unittest.TestCase):
    def test_generates_answer_with_context_and_stateless_request(self) -> None:
        api_response = {
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "This project estimates costs."}],
                }
            ]
        }
        with patch(
            "gemini_chat.urlopen",
            return_value=io.BytesIO(json.dumps(api_response).encode("utf-8")),
        ) as mocked_urlopen:
            answer = generate_project_answer(
                "Can you tell me about the project?",
                [{"role": "user", "content": "What data did you use?"}],
                "Project data and methods.",
                api_key="test-key",
            )

        self.assertEqual(answer, "This project estimates costs.")
        request = mocked_urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["model"], DEFAULT_GEMINI_MODEL)
        self.assertFalse(body["store"])
        self.assertEqual(body["generation_config"]["max_output_tokens"], 2048)
        self.assertIn("Project data and methods.", body["input"])
        self.assertIn("What data did you use?", body["input"])
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")

    def test_missing_api_key_fails_before_network_request(self) -> None:
        with patch("gemini_chat.urlopen") as mocked_urlopen:
            with self.assertRaisesRegex(GeminiChatError, "GEMINI_API_KEY"):
                generate_project_answer(
                    "Tell me about the project.",
                    [],
                    "Project context.",
                    api_key=" ",
                )
        mocked_urlopen.assert_not_called()

    def test_quota_error_is_reported_without_hiding_failure(self) -> None:
        error = HTTPError(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            429,
            "Too Many Requests",
            {},
            io.BytesIO(b'{"error":{"message":"quota exceeded"}}'),
        )
        with patch("gemini_chat.urlopen", side_effect=error):
            with self.assertRaisesRegex(GeminiChatError, "quota or rate limit"):
                generate_project_answer(
                    "Tell me about the project.",
                    [],
                    "Project context.",
                    api_key="test-key",
                )

    def test_loads_context_from_project_documents(self) -> None:
        with unittest.mock.patch("gemini_chat.PROJECT_CONTEXT_FILES", ("README.md",)):
            with unittest.mock.patch(
                "gemini_chat.Path.is_file", return_value=True
            ), unittest.mock.patch(
                "gemini_chat.Path.read_text", return_value="# Project\nChicago taxi data."
            ):
                context = load_project_context(Path("project"))
        self.assertIn("Chicago taxi data.", context)


if __name__ == "__main__":
    unittest.main()
