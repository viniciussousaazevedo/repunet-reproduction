import argparse
import os
import ssl
import sys
from pathlib import Path

import httpx
from openai import OpenAI

try:
    import truststore
except Exception:
    truststore = None


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_http_client(timeout: float):
    cert_file = os.getenv("LLM_SSL_CERT_FILE", "").strip()
    verify_mode = os.getenv("LLM_SSL_VERIFY_MODE", "system").strip().lower()

    if cert_file:
        return httpx.Client(timeout=timeout, verify=cert_file)

    if verify_mode in {"system", "truststore"} and truststore is not None:
        return httpx.Client(timeout=timeout, verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))

    if verify_mode == "insecure":
        print("WARNING: TLS certificate verification is disabled by LLM_SSL_VERIFY_MODE=insecure.")
        return httpx.Client(timeout=timeout, verify=False)

    return httpx.Client(timeout=timeout)


def find_groq_config():
    env_key = os.getenv("GROQ_API_KEY")
    if env_key:
        return {
            "name": "env:GROQ_API_KEY",
            "api_key": env_key,
            "api_base": os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1"),
            "model": os.getenv("GROQ_LLM_MODEL", "qwen/qwen3-32b"),
        }

    try:
        from utils import llm_provider_configs
    except Exception:
        llm_provider_configs = []

    for config in llm_provider_configs:
        provider = str(config.get("provider", "")).lower()
        api_base = str(config.get("api_base", "")).lower()
        if provider == "groq" or "api.groq.com" in api_base:
            api_key = config.get("api_key")
            if not api_key and config.get("api_key_env"):
                api_key = os.getenv(str(config["api_key_env"]))
            if api_key:
                return {
                    "name": str(config.get("name", "utils.py groq provider")),
                    "api_key": str(api_key),
                    "api_base": str(config.get("api_base", "https://api.groq.com/openai/v1")),
                    "model": str(config.get("model") or config.get("api_name") or "qwen/qwen3-32b"),
                }

    raise RuntimeError("No Groq key found. Set GROQ_API_KEY or configure a Groq provider in utils.py.")


def main():
    parser = argparse.ArgumentParser(description="Minimal Groq connectivity test.")
    parser.add_argument("--model", help="Override Groq model, e.g. qwen/qwen3-32b")
    parser.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")
    args = parser.parse_args()

    config = find_groq_config()
    model = args.model or config["model"]

    print(f"Provider: {config['name']}")
    print(f"Base URL: {config['api_base']}")
    print(f"Model: {model}")
    print("Sending one short Groq request...")

    client = OpenAI(api_key=config["api_key"], base_url=config["api_base"], timeout=args.timeout, http_client=build_http_client(args.timeout))
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly: Hello world"}],
        max_completion_tokens=64,
        temperature=0,
    )

    print("Response:")
    print(repr(completion.choices[0].message.content))
    print(f"Finish reason: {completion.choices[0].finish_reason}")


if __name__ == "__main__":
    main()
