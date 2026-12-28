"""Run with python -m unittest discover -s tests; no API calls."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.langgraphagenticai.LLMS import groqllm
from src.langgraphagenticai.nodes import ai_news_node
from src.langgraphagenticai.ui.uiconfigfile import Config

class TestProject(unittest.TestCase):
    def test_config(self):
        with patch.dict(os.environ, {"GROQ_MODEL_OPTIONS": ""}):
            self.assertIn("openai/gpt-oss-20b", Config().get_groq_model_options())
        with patch.dict(os.environ, {"GROQ_MODEL_OPTIONS": " model-a,model-b "}):
            self.assertEqual(Config().get_groq_model_options(), ["model-a", "model-b"])

    def test_qwen_token_cap(self):
        with patch.object(groqllm, "ChatGroq") as constructor:
            with patch.dict(os.environ, {"GROQ_MAX_TOKENS": "2048"}):
                groqllm.GroqLLM({"GROQ_API_KEY": "test", "selected_groq_model": "qwen/qwen3.8-27b"}).get_llm_model()
            self.assertEqual(constructor.call_args.kwargs["max_tokens"], 512)
            with patch.dict(os.environ, {"GROQ_MAX_TOKENS": "256"}):
                groqllm.GroqLLM({"GROQ_API_KEY": "test", "selected_groq_model": "qwen/qwen3.8-27b"}).get_llm_model()
            self.assertEqual(constructor.call_args.kwargs["max_tokens"], 256)

    def test_news(self):
        records = [{"title": "Test", "url": "https://example.com/news", "content": "AI news", "published_date": "2026-12-28"}]
        with patch.object(ai_news_node, "TavilyClient") as client:
            client.return_value.search.return_value = {"results": records}
            model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="- [News](https://example.com/news)"))
            node = ai_news_node.AINewsNode(model, "test")
            state = node.fetch_news({"frequency": "Daily"})
            self.assertEqual(state["frequency"], "daily")
            self.assertEqual(len(state["news_data"]), 1)
            state.update(node.summarize_news(state))
            with tempfile.TemporaryDirectory() as tmp, patch.object(ai_news_node, "NEWS_DIR", Path(tmp)):
                result = node.save_result(state)
                self.assertIn("Daily AI News Summary", Path(result["filename"]).read_text(encoding="utf-8"))
            self.assertIn("No relevant news", node.summarize_news({"news_data":[]})["summary"])

if __name__ == "__main__":
    unittest.main()
