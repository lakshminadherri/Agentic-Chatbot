import os
from pathlib import Path
from configparser import ConfigParser

class Config:
    def __init__(self, config_file=None):
        self.config = ConfigParser()
        self.config.read(config_file or Path(__file__).with_suffix(".ini"), encoding="utf-8")

    def _options(self, key):
        return [item.strip() for item in self.config["DEFAULT"][key].split(",") if item.strip()]

    def get_llm_options(self):
        return self._options("LLM_OPTIONS")

    def get_usecase_options(self):
        return self._options("USECASE_OPTIONS")

    def get_groq_model_options(self):
        override = os.getenv("GROQ_MODEL_OPTIONS", "").strip()
        return [item.strip() for item in override.split(",") if item.strip()] or self._options("GROQ_MODEL_OPTIONS")

    def get_page_title(self):
        return self.config["DEFAULT"]["PAGE_TITLE"]
