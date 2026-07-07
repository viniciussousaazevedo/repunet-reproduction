import json
import os
import re
import ssl
import time
import threading
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

try:
    import truststore
except Exception:
    truststore = None

try:
    # User-provided configuration lives in utils.py
    from utils import openai_api_key, llm_model, llm_api_base, gpt_default_params, default_gpt_params  # type: ignore
except Exception:
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_api_base = os.getenv("LLM_API_BASE", "https://api.claudeshop.top/v1")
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

    def default_gpt_params():  # type: ignore
        return gpt_default_params.copy()

try:
    from utils import llm_provider_configs  # type: ignore
except Exception:
    llm_provider_configs = None


DEFAULT_GROQ_API_BASE = "https://api.groq.com/openai/v1"
DEFAULT_GOOGLE_AI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GROQ_MODEL = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
DEFAULT_GOOGLE_AI_MODEL = os.getenv("GOOGLE_AI_LLM_MODEL", os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash"))
LLM_QUOTA_RETRY_WAIT_SECONDS = int(os.getenv("LLM_QUOTA_RETRY_WAIT_SECONDS", "60"))
LLM_REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "30"))
LLM_TRANSIENT_DISABLE_THRESHOLD = int(os.getenv("LLM_TRANSIENT_DISABLE_THRESHOLD", "2"))
LLM_SSL_VERIFY_MODE = os.getenv("LLM_SSL_VERIFY_MODE", "system").strip().lower()
LLM_SSL_CERT_FILE = os.getenv("LLM_SSL_CERT_FILE", "").strip()


def temp_sleep(seconds: float = 0.1) -> None:
    time.sleep(seconds)


def _build_http_client(timeout: float) -> httpx.Client:
    if LLM_SSL_CERT_FILE:
        return httpx.Client(timeout=timeout, verify=LLM_SSL_CERT_FILE)

    if LLM_SSL_VERIFY_MODE in {"system", "truststore"} and truststore is not None:
        return httpx.Client(timeout=timeout, verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))

    if LLM_SSL_VERIFY_MODE == "insecure":
        print("[llm] WARNING: TLS certificate verification is disabled by LLM_SSL_VERIFY_MODE=insecure.")
        return httpx.Client(timeout=timeout, verify=False)

    return httpx.Client(timeout=timeout)


def _split_env_list(value: Optional[str]) -> List[str]:
    if not value:
        return []
    normalized = value.replace("\n", ",").replace(";", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _load_explicit_provider_configs() -> List[Dict[str, Any]]:
    if llm_provider_configs:
        if isinstance(llm_provider_configs, str):
            return json.loads(llm_provider_configs)
        return list(llm_provider_configs)

    raw_configs = os.getenv("LLM_PROVIDER_CONFIGS", "").strip()
    if raw_configs:
        return json.loads(raw_configs)
    return []


def _provider_configs_from_env() -> List[Dict[str, Any]]:
    configs: List[Dict[str, Any]] = []

    for index, key in enumerate(_split_env_list(os.getenv("GROQ_API_KEYS")), start=1):
        configs.append(
            {
                "name": f"groq-{index}",
                "provider": "groq",
                "api_key": key,
                "api_base": os.getenv("GROQ_API_BASE", DEFAULT_GROQ_API_BASE),
                "model": os.getenv("GROQ_LLM_MODEL", DEFAULT_GROQ_MODEL),
            }
        )

    google_keys = _split_env_list(os.getenv("GOOGLE_AI_API_KEYS")) or _split_env_list(os.getenv("GEMINI_API_KEYS"))
    for index, key in enumerate(google_keys, start=1):
        configs.append(
            {
                "name": f"google-ai-{index}",
                "provider": "google-ai",
                "api_key": key,
                "api_base": os.getenv("GOOGLE_AI_API_BASE", os.getenv("GEMINI_API_BASE", DEFAULT_GOOGLE_AI_API_BASE)),
                "model": os.getenv("GOOGLE_AI_LLM_MODEL", os.getenv("GEMINI_LLM_MODEL", DEFAULT_GOOGLE_AI_MODEL)),
            }
        )

    return configs


def _resolve_api_key(config: Dict[str, Any]) -> str:
    if config.get("api_key"):
        return str(config["api_key"])
    if config.get("api_key_env"):
        return os.getenv(str(config["api_key_env"]), "")
    return ""


def _normalize_provider_configs(configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for index, config in enumerate(configs, start=1):
        provider = str(config.get("provider") or config.get("name") or f"provider-{index}")
        model = config.get("model") or config.get("api_name") or config.get("engine") or llm_model
        api_base = config.get("api_base") or config.get("base_url") or config.get("url") or llm_api_base
        api_key = _resolve_api_key(config)
        if not api_key:
            print(f"[llm] ignoring provider without api key: {provider}")
            continue
        normalized.append(
            {
                "name": str(config.get("name") or f"{provider}-{index}"),
                "provider": provider,
                "api_key": api_key,
                "api_base": str(api_base),
                "api_name": str(model),
                "request_options": dict(config.get("request_options") or {}),
            }
        )
    return normalized


class LLMProviderPool:
    def __init__(self, configs: List[Dict[str, Any]]) -> None:
        self.configs = configs
        self.cursor = 0
        self.lock = threading.Lock()
        self.disabled_provider_names = set()
        self.transient_failure_counts: Dict[str, int] = {}

    def has_rotation(self) -> bool:
        return self.active_count() > 0

    def active_count(self) -> int:
        with self.lock:
            return sum(1 for provider in self.configs if provider["name"] not in self.disabled_provider_names)

    def next_provider(self) -> Dict[str, Any]:
        with self.lock:
            if not self.configs:
                raise RuntimeError("No LLM providers configured.")
            for _ in range(len(self.configs)):
                provider = self.configs[self.cursor]
                self.cursor = (self.cursor + 1) % len(self.configs)
                if provider["name"] not in self.disabled_provider_names:
                    return provider
            raise RuntimeError("No active LLM providers available.")

    def disable_provider(self, provider: Dict[str, Any], reason: str) -> None:
        with self.lock:
            provider_name = provider["name"]
            if provider_name in self.disabled_provider_names:
                return
            self.disabled_provider_names.add(provider_name)
            print(f"[llm] disabling provider for this run: {provider_name} ({provider['api_name']}) - {reason}")

    def record_transient_failure(self, provider: Dict[str, Any], error: Exception) -> None:
        with self.lock:
            provider_name = provider["name"]
            count = self.transient_failure_counts.get(provider_name, 0) + 1
            self.transient_failure_counts[provider_name] = count

        if count >= LLM_TRANSIENT_DISABLE_THRESHOLD:
            self.disable_provider(provider, f"{count} transient errors; last error: {error}")


def _build_provider_pool() -> LLMProviderPool:
    configs = _load_explicit_provider_configs() or _provider_configs_from_env()
    return LLMProviderPool(_normalize_provider_configs(configs))


LLM_PROVIDER_POOL = _build_provider_pool()


def _error_status_code(error: Exception) -> Optional[int]:
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    text = str(error).lower()
    for code in (400, 401, 403, 404, 408, 429, 500, 502, 503, 504):
        if f"error code: {code}" in text or f"'code': {code}" in text or f'"code": {code}' in text:
            return code
    return None


def _retry_after_seconds(error: Exception) -> Optional[float]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after is None:
        return None

    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        return None


def _is_quota_error(error: Exception) -> bool:
    status_code = _error_status_code(error)
    if status_code == 429:
        return True

    text = str(error).lower()
    quota_markers = [
        "429",
        "quota",
        "rate limit",
        "rate_limit",
        "rate-limit",
        "resource_exhausted",
        "too many requests",
        "tokens per minute",
        "requests per minute",
        "limit exceeded",
        "insufficient_quota",
    ]
    return any(marker in text for marker in quota_markers)


def _is_permission_error(error: Exception) -> bool:
    status_code = _error_status_code(error)
    if status_code in {401, 403}:
        return True

    text = str(error).lower()
    permission_markers = [
        "permission_denied",
        "denied access",
        "invalid api key",
        "incorrect api key",
        "unauthorized",
        "forbidden",
        "api_key_invalid",
        "api key not valid",
    ]
    return any(marker in text for marker in permission_markers)


def _is_transient_provider_error(error: Exception) -> bool:
    status_code = _error_status_code(error)
    if status_code in {408, 500, 502, 503, 504}:
        return True

    text = str(error).lower()
    transient_markers = [
        "connection error",
        "connection reset",
        "connection refused",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "service unavailable",
    ]
    return any(marker in text for marker in transient_markers)


def resolve_llm(engine: Optional[str] = None, llm_config: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """
    Choose which LLM to call:
    - Prefer an explicit override from llm_config
    - Otherwise fall back to llm_model / llm_api_base from utils.py
    (Ignore any hardcoded engine in gpt_param to keep a single source of truth)
    """
    resolved = {"api_name": llm_model, "api_base": llm_api_base}

    if llm_config:
        resolved["api_name"] = llm_config.get("api_name") or resolved["api_name"]
        resolved["api_base"] = llm_config.get("api_base") or llm_config.get("url") or resolved["api_base"]
    return resolved


def _build_messages(prompt: Any) -> List[Dict[str, str]]:
    if isinstance(prompt, dict):
        messages = []
        if prompt.get("system"):
            messages.append({"role": "system", "content": prompt["system"]})
        if prompt.get("user"):
            messages.append({"role": "user", "content": prompt["user"] + "\nDONOT OUPUT OUT OF ANY Desired format words!"})
        return messages
    return [{"role": "user", "content": prompt}]


def _is_google_ai_provider(provider: Dict[str, Any]) -> bool:
    provider_name = provider.get("provider", "").lower()
    api_base = provider.get("api_base", "").lower()
    api_name = provider.get("api_name", "").lower()
    return "google" in provider_name or "gemini" in provider_name or "generativelanguage.googleapis.com" in api_base or api_name.startswith("gemini")


def _is_groq_provider(provider: Dict[str, Any]) -> bool:
    provider_name = provider.get("provider", "").lower()
    api_base = provider.get("api_base", "").lower()
    return "groq" in provider_name or "api.groq.com" in api_base


def _provider_request_options(provider: Dict[str, Any]) -> Dict[str, Any]:
    return dict(provider.get("request_options") or {})


def _provider_default_temperature(provider: Dict[str, Any], gpt_parameter: Dict[str, Any]) -> float:
    request_options = _provider_request_options(provider)
    if "temperature" in request_options:
        return request_options["temperature"]
    if _is_google_ai_provider(provider):
        return float(os.getenv("GOOGLE_AI_LLM_TEMPERATURE", os.getenv("GEMINI_LLM_TEMPERATURE", "1")))
    if _is_groq_provider(provider):
        return float(os.getenv("GROQ_LLM_TEMPERATURE", "0.1"))
    return gpt_parameter.get("temperature", 0)


def _build_chat_completion_kwargs(prompt: Any, gpt_parameter: Dict[str, Any], provider: Dict[str, Any]) -> Dict[str, Any]:
    request_options = _provider_request_options(provider)
    max_tokens = request_options.get("max_tokens") or request_options.get("max_completion_tokens") or gpt_parameter.get("max_tokens", 4096)
    kwargs = {
        "model": provider["api_name"],
        "messages": _build_messages(prompt),
        "top_p": request_options.get("top_p", gpt_parameter.get("top_p", 1)),
        "temperature": _provider_default_temperature(provider, gpt_parameter),
    }

    if _is_groq_provider(provider):
        kwargs["max_completion_tokens"] = max_tokens
    else:
        kwargs["max_tokens"] = max_tokens

    if not _is_google_ai_provider(provider) and not _is_groq_provider(provider):
        kwargs["frequency_penalty"] = gpt_parameter.get("frequency_penalty", 0)
        kwargs["presence_penalty"] = gpt_parameter.get("presence_penalty", 0)

    if request_options.get("response_format"):
        kwargs["response_format"] = request_options["response_format"]

    return kwargs


def _strip_reasoning_traces(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    return text.strip()


def _request_once(prompt: Any, gpt_parameter: Dict[str, Any], provider: Dict[str, Any]) -> str:
    timeout = _provider_request_options(provider).get("timeout", LLM_REQUEST_TIMEOUT_SECONDS)
    client = OpenAI(api_key=provider["api_key"], base_url=provider["api_base"], timeout=timeout, http_client=_build_http_client(timeout))
    completion = client.chat.completions.create(**_build_chat_completion_kwargs(prompt, gpt_parameter, provider))
    return _strip_reasoning_traces(completion.choices[0].message.content or "")


def _legacy_provider(llm_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    resolved = resolve_llm(llm_config=llm_config)
    return {
        "name": "legacy",
        "provider": "legacy",
        "api_key": openai_api_key,
        "api_base": resolved["api_base"],
        "api_name": resolved["api_name"],
        "request_options": {},
    }


def _llm_request_with_rotation(prompt: Any, gpt_parameter: Dict[str, Any]) -> str:
    last_retryable_error: Optional[Exception] = None
    retry_wait_seconds = float(LLM_QUOTA_RETRY_WAIT_SECONDS)

    for attempt_round in range(2):
        saw_quota_error = False
        saw_retryable_error = False
        attempts_this_round = LLM_PROVIDER_POOL.active_count()
        if attempts_this_round == 0:
            raise SystemExit("No active LLM providers available after disabling invalid providers.")

        for _ in range(attempts_this_round):
            try:
                provider = LLM_PROVIDER_POOL.next_provider()
            except RuntimeError as e:
                raise SystemExit(str(e)) from e

            try:
                gpt_parameter["engine"] = provider["api_name"]
                return _request_once(prompt, gpt_parameter, provider)
            except Exception as e:
                if _is_permission_error(e):
                    LLM_PROVIDER_POOL.disable_provider(provider, "permission/authentication error")
                    continue
                if _is_quota_error(e):
                    last_retryable_error = e
                    saw_quota_error = True
                    saw_retryable_error = True
                    print(f"[llm] quota/rate limit for {provider['name']} ({provider['api_name']}); rotating provider.")
                    continue
                if _is_transient_provider_error(e):
                    last_retryable_error = e
                    saw_retryable_error = True
                    print(f"[llm] transient provider error for {provider['name']} ({provider['api_name']}): {e}; rotating provider.")
                    LLM_PROVIDER_POOL.record_transient_failure(provider, e)
                    continue
                print(f"Exception in LLM GENERATION using {provider['name']} ({provider['api_name']}): ", e)
                return "Error"

        if LLM_PROVIDER_POOL.active_count() == 0:
            raise SystemExit("No active LLM providers available after disabling invalid providers.")

        if attempt_round == 0:
            reason = "quota/rate limit" if saw_quota_error else "transient provider errors"
            if not saw_retryable_error:
                continue
            print(f"[llm] all active providers reported {reason}. Waiting {retry_wait_seconds:g} seconds before retrying once.")
            time.sleep(retry_wait_seconds)

    raise SystemExit(f"LLM provider failures persisted after retrying all providers. Last error: {last_retryable_error}")


def llm_request(prompt: Any, gpt_parameter: Dict[str, Any], llm_config: Optional[Dict[str, Any]] = None) -> str:
    """
    Shared LLM caller. When provider configs are available, calls rotate across
    Groq/Gemini/OpenAI-compatible providers and stop the run after persistent quota exhaustion.
    """
    temp_sleep()
    base_params = default_gpt_params()
    if gpt_parameter is None:
        gpt_parameter = base_params
    else:
        for key, value in base_params.items():
            gpt_parameter.setdefault(key, value)

    if llm_config is None and LLM_PROVIDER_POOL.configs:
        return _llm_request_with_rotation(prompt, gpt_parameter)

    provider = _legacy_provider(llm_config)
    gpt_parameter["engine"] = provider["api_name"]
    try:
        return _request_once(prompt, gpt_parameter, provider)
    except Exception as e:
        print("Exception in LLM GENERATION: ", e)
        return "Error"


def safe_generate_response(
    prompt: Any,
    gpt_parameter: Dict[str, Any],
    repeat: int = 5,
    fail_safe_response: Any = "error",
    func_validate=None,
    func_clean_up=None,
    verbose: bool = False,
    llm_config: Optional[Dict[str, Any]] = None,
):
    if verbose:
        print(prompt)

    for i in range(repeat):
        curr_gpt_response = llm_request(prompt, gpt_parameter, llm_config)
        if func_validate is None or func_validate(curr_gpt_response, prompt=prompt):
            return func_clean_up(curr_gpt_response, prompt=prompt) if func_clean_up else curr_gpt_response
        if verbose:
            print("---- repeat count: ", i, curr_gpt_response)
            print(curr_gpt_response)
            print("~~~~")
    return fail_safe_response


def _resolve_prompt_path(prompt_lib_file: str) -> Path:
    prompt_path = Path(prompt_lib_file)
    if prompt_path.is_absolute():
        return prompt_path

    for frame in inspect.stack()[2:]:
        frame_path = Path(frame.filename).resolve()
        if frame_path != Path(__file__).resolve():
            return frame_path.parent / prompt_lib_file
    return Path.cwd() / prompt_lib_file


def generate_prompt_role_play(curr_input, prompt_lib_file, role_play: bool = True):
    """
    Reads a prompt template and fills !<INPUT i>! placeholders.
    When role_play is True, returns a {"system":..., "user":...} dict.
    """
    if isinstance(curr_input, str):
        curr_input = [curr_input]
    curr_input = [str(i) for i in curr_input]
    prompt_lib_file = _resolve_prompt_path(prompt_lib_file)

    with open(prompt_lib_file, "r", encoding="utf-8") as f:
        prompt = f.read()
    for count, i in enumerate(curr_input):
        prompt = prompt.replace(f"!<INPUT {count}>!", i)
    if "<commentblockmarker>###</commentblockmarker>" in prompt:
        prompt = prompt.split("<commentblockmarker>###</commentblockmarker>")[1]
    if role_play:
        return {"system": curr_input[0], "user": prompt.strip()}
    return {"user": prompt.strip()}


def generate_prompt(curr_input, prompt_lib_file):
    """
    Same as generate_prompt_role_play but returns a plain string prompt.
    """
    if isinstance(curr_input, str):
        curr_input = [curr_input]
    curr_input = [str(i) for i in curr_input]
    prompt_lib_file = _resolve_prompt_path(prompt_lib_file)

    with open(prompt_lib_file, "r", encoding="utf-8") as f:
        prompt = f.read()
    for count, i in enumerate(curr_input):
        prompt = prompt.replace(f"!<INPUT {count}>!", i)
    if "<commentblockmarker>###</commentblockmarker>" in prompt:
        prompt = prompt.split("<commentblockmarker>###</commentblockmarker>")[1]
    return prompt.strip()


def print_run_prompts(
    prompt_template=None,
    persona=None,
    gpt_param=None,
    prompt_input=None,
    prompt=None,
    output=None,
):
    print(f"=== {prompt_template}")
    if persona:
        print("~~~ persona    ---------------------------------------------------")
        print(getattr(persona, "name", persona), "\n")
    print("~~~ gpt_param ----------------------------------------------------")
    print(gpt_param, "\n")
    print("~~~ prompt_input    ----------------------------------------------")
    print(prompt_input, "\n")
    print("~~~ prompt    ----------------------------------------------------")
    print(prompt, "\n")
    print("~~~ output    ----------------------------------------------------")
    print(output, "\n")
    print("=== END ==========================================================")
    print("\n\n\n")
