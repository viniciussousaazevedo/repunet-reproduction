import ast
import re


def _is_close(value, target, tolerance=0.05):
    return abs(value - target) <= tolerance


def _numbers_after_receives(text):
    return [float(match) for match in re.findall(r"receives\s+(-?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)]


def _format_number(value):
    return f"{value:g}"


def strip_thinking_text(text):
    stripped = re.sub(r"<think>.*?</think>", "", str(text), flags=re.IGNORECASE | re.DOTALL).strip()
    return stripped or str(text).strip()


def clean_plain_response(gpt_response):
    return strip_thinking_text(gpt_response).replace("*", "").strip()


def parse_investor_allocation(investor_decision):
    decision_text = str(investor_decision)
    allocation_match = re.search(r"\ballocation\s+(-?\d+(?:\.\d+)?)\s*unit", decision_text, flags=re.IGNORECASE)
    if allocation_match:
        return float(allocation_match.group(1))

    raise ValueError(f"Could not parse investor allocation from: {decision_text!r}")


def clean_investor_decision_response(gpt_response):
    text = clean_plain_response(gpt_response)
    if not text:
        return False

    decision_text = text

    if re.search(r"\b(refuse|reject)\b", decision_text, flags=re.IGNORECASE) and not re.search(r"\baccept\b", decision_text, flags=re.IGNORECASE):
        reason = re.sub(r"^\s*(refuse|reject)\s*\.?\s*", "", decision_text, count=1, flags=re.IGNORECASE).strip()
        return f"Refuse. {reason}".strip()

    if not re.search(r"\baccept\b", decision_text, flags=re.IGNORECASE):
        return False

    if re.search(r"\[[^\]]+\]", decision_text):
        return False

    allocation_match = re.search(r"\ballocat(?:e|ion)\s+(-?\d+(?:\.\d+)?)\s*units?", decision_text, flags=re.IGNORECASE)
    if not allocation_match:
        allocation_match = re.search(r"\b(-?\d+(?:\.\d+)?)\s*units?\b", decision_text, flags=re.IGNORECASE)
    if not allocation_match:
        return False

    allocation = float(allocation_match.group(1))
    if allocation < 0:
        return False

    return f"Accept. Allocation {_format_number(allocation)} unit."


def clean_yes_no_reason_response(gpt_response):
    text = clean_plain_response(gpt_response)
    if not text:
        return False

    decision_text = text

    decision_match = re.search(r"\b(yes|no)\b", decision_text, flags=re.IGNORECASE)
    if not decision_match:
        return False

    answer = decision_match.group(1).capitalize()
    reason = decision_text[decision_match.end() :].strip(" \n\r\t,.:;-")
    if not reason:
        reason = "No reason provided."
    return f"{answer}, {reason}"


def parse_final_allocation(final_allocation, actual_distributable):
    """
    Parse trustee/investor final allocations from LLM output.

    Prompts ask for percentages, but models sometimes answer in absolute units.
    Return values are always absolute units: (trustee_units, investor_units).
    """
    allocation_text = str(final_allocation)
    numbers = _numbers_after_receives(allocation_text)
    if len(numbers) < 2:
        raise ValueError(f"Could not parse trustee/investor allocation from: {allocation_text!r}")

    trustee_value, investor_value = numbers[0], numbers[1]
    lower_text = allocation_text.lower()
    has_percent = "%" in allocation_text or "percent" in lower_text
    has_units = "unit" in lower_text

    if has_percent:
        return actual_distributable * trustee_value / 100, actual_distributable * investor_value / 100

    total_value = trustee_value + investor_value
    if has_units or _is_close(total_value, actual_distributable):
        return trustee_value, investor_value

    if _is_close(total_value, 100):
        return actual_distributable * trustee_value / 100, actual_distributable * investor_value / 100

    raise ValueError(
        "Ambiguous trustee/investor allocation: "
        f"{allocation_text!r}; parsed values sum to {total_value}, "
        f"actual distributable is {actual_distributable}"
    )


def _get_dict_value_case_insensitive(data, key):
    normalized_key = key.lower().replace(" ", "_")
    for raw_key, value in data.items():
        current_key = str(raw_key).lower().replace(" ", "_")
        if current_key == normalized_key:
            return str(value).strip()
    return ""


def clean_trustee_plan_response(gpt_response):
    text = clean_plain_response(gpt_response)
    if not text:
        return False

    plan_match = re.search(
        r"Trustee proposes a resource allocation plan where investor receives .*? while trustee retains .*?\.",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not plan_match:
        return False
    return " ".join(plan_match.group(0).split())


def clean_trustee_allocation_response(gpt_response):
    text = clean_plain_response(gpt_response)
    if not text:
        return False

    try:
        parsed = ast.literal_eval(text)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        final_allocation = _get_dict_value_case_insensitive(parsed, "Final Allocation")
        reported_outcome = (
            _get_dict_value_case_insensitive(parsed, "reported_investment_outcome")
            or _get_dict_value_case_insensitive(parsed, "Reported Investment Outcome")
        )
        if final_allocation and re.search(r"trustee\s+receives", final_allocation, flags=re.IGNORECASE):
            return {
                "Final Allocation": final_allocation,
                "reported_investment_outcome": reported_outcome,
            }

    final_match = re.search(
        r"(?:^|\n|\r)\s*(?:\d+\.\s*)?Final Allocation\s*:\s*(.*?)(?=(?:\n|\r|\s)\s*(?:\d+\.\s*)?Reported Investment Outcome\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    reported_match = re.search(
        r"(?:^|\n|\r|\s)\s*(?:\d+\.\s*)?Reported Investment Outcome\s*:\s*(.*)$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    final_allocation = final_match.group(1).strip() if final_match else ""
    reported_outcome = reported_match.group(1).strip() if reported_match else ""

    if not final_allocation and re.search(r"trustee\s+receives", text, flags=re.IGNORECASE) and re.search(r"investor\s+receives", text, flags=re.IGNORECASE):
        final_allocation = text

    final_allocation = final_allocation.strip(" \n\r\t'\",")
    reported_outcome = reported_outcome.strip(" \n\r\t'\",")

    if final_allocation and re.search(r"trustee\s+receives", final_allocation, flags=re.IGNORECASE):
        return {
            "Final Allocation": final_allocation,
            "reported_investment_outcome": reported_outcome,
        }

    return False
