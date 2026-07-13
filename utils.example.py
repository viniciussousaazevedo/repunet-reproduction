"""Example local configuration for RepuNet reproduction runs.

Copy this file to ``utils.py`` and fill the environment variables locally.
Never commit ``utils.py`` with real API keys.
"""

import json
import os


openai_api_key = os.getenv("OPENAI_API_KEY", "")
key_owner = os.getenv("OPENAI_KEY_OWNER", "local-repunet-runner")
llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
llm_api_base = os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
fs_storage = os.getenv("REPUNET_FS_STORAGE", "./sim_storage")

# Optional: configure provider rotation through REPUNET_PROVIDER_CONFIGS as a
# JSON array of OpenAI-compatible provider objects. Example:
# [
#   {
#     "name": "groq-gpt-oss-20b",
#     "provider": "groq",
#     "api_key": "...",
#     "api_base": "https://api.groq.com/openai/v1",
#     "model": "openai/gpt-oss-20b"
#   }
# ]
llm_provider_configs = json.loads(os.getenv("REPUNET_PROVIDER_CONFIGS", "[]"))

gpt_default_params = {
    "engine": llm_model,
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "4096")),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
    "top_p": float(os.getenv("LLM_TOP_P", "1")),
    "stream": False,
    "frequency_penalty": float(os.getenv("LLM_FREQUENCY_PENALTY", "0")),
    "presence_penalty": float(os.getenv("LLM_PRESENCE_PENALTY", "0")),
    "stop": None,
}


def default_gpt_params():
    return gpt_default_params.copy()
