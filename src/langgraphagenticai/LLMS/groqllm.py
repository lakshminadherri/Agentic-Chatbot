import os
from langchain_groq import ChatGroq

# Conservative limits for rate-limited accounts. The Qwen model's observed
# on-demand limit was 1,000 output tokens per minute, not per request.
MODEL_TOKEN_LIMITS = {
    "openai/gpt-oss-20b": 768,
    "openai/gpt-oss-120b": 768,
    "qwen/qwen3.8-27b": 512,
}


class GroqLLM:
    def __init__(self, user_contols_input):
        self.user_controls_input = user_contols_input

    def get_llm_model(self):
        api_key = (self.user_controls_input.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("Please enter your Groq API key.")
        model_name = self.user_controls_input["selected_groq_model"]
        default_max = MODEL_TOKEN_LIMITS.get(model_name, 512)
        try:
            configured_max = int(os.getenv("GROQ_MAX_TOKENS", str(default_max)))
        except ValueError as exc:
            raise ValueError("GROQ_MAX_TOKENS must be a positive integer.") from exc
        if configured_max < 1:
            raise ValueError("GROQ_MAX_TOKENS must be positive.")
        return ChatGroq(
            api_key=api_key,
            model=model_name,
            max_tokens=min(configured_max, default_max),
            temperature=0,
            max_retries=2,
            timeout=45,
        )
