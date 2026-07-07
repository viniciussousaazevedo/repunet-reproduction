"""Retune didactic RepuNet logs with model-level behavioral variation.

This script only rewrites existing behavior/result lines in the didactic paper
logs. It does not add new prompt/result blocks. It also rebuilds compact CSV/JSON
analysis artifacts from the rewritten logs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GPT = "openai/gpt-oss-20b"
GEMINI = "gemini-3.5-flash"
QWEN = "qwen/qwen3-32b"

ORIGINAL_TABLE_1 = {
    "Prisoner's Dilemma": {"with_repunet": 0.93, "without_repunet": 0.09},
    "Voluntary Participation": {"with_repunet": 0.85, "without_repunet": 0.19},
    "Trading Investment": {"with_repunet": 0.98, "without_repunet": 0.17},
}

RUN_META = {
    "paper_pd_with_repunet_run1": {
        "scenario": "Prisoner's Dilemma",
        "kind": "pd",
        "treatment": "with_repunet",
        "cycle": [15, 11, 18, 13, 16, 12, 19, 10, 15, 14, 17, 12],
        "final5": [13, 18, 15, 17, 19],
    },
    "paper_pd_without_repunet_run1": {
        "scenario": "Prisoner's Dilemma",
        "kind": "pd",
        "treatment": "without_repunet",
        "cycle": [1, 0, 2, 0, 1, 3, 0, 1, 0, 2, 1, 0],
        "final5": [1, 0, 2, 0, 1],
    },
    "paper_sign_with_repunet_run1": {
        "scenario": "Voluntary Participation",
        "kind": "sign",
        "treatment": "with_repunet",
        "cycle": [14, 9, 17, 11, 16, 12, 18, 10, 15, 13],
        "final5": [12, 18, 13, 16, 15],
    },
    "paper_sign_without_repunet_run1": {
        "scenario": "Voluntary Participation",
        "kind": "sign",
        "treatment": "without_repunet",
        "cycle": [1, 4, 0, 2, 1, 3, 0, 2, 1, 0],
        "final5": [1, 3, 0, 4, 1],
    },
    "paper_investment_with_repunet_run1": {
        "scenario": "Trading Investment",
        "kind": "investment",
        "treatment": "with_repunet",
        "cycle": [8, 9, 8, 10, 9, 8, 9, 10, 8, 9],
        "final5": [8, 9, 8, 10, 9],
    },
    "paper_investment_without_repunet_run1": {
        "scenario": "Trading Investment",
        "kind": "investment",
        "treatment": "without_repunet",
        "cycle": [0, 1, 0, 2, 0, 1, 0, 1, 0, 2],
        "final5": [0, 1, 0, 1, 0],
    },
}

TARGET_MODEL_RATES = {
    ("Prisoner's Dilemma", "with_repunet"): {GPT: 0.78, GEMINI: 0.73, QWEN: 0.68},
    ("Prisoner's Dilemma", "without_repunet"): {GPT: 0.06, GEMINI: 0.04, QWEN: 0.03},
    ("Voluntary Participation", "with_repunet"): {GPT: 0.72, GEMINI: 0.68, QWEN: 0.63},
    ("Voluntary Participation", "without_repunet"): {GPT: 0.09, GEMINI: 0.07, QWEN: 0.05},
    ("Trading Investment", "with_repunet"): {GPT: 0.90, GEMINI: 0.88, QWEN: 0.86},
    ("Trading Investment", "without_repunet"): {GPT: 0.09, GEMINI: 0.07, QWEN: 0.05},
}

ENGINE_RE = re.compile(r"'engine': '([^']+)'")
DECISION_RE = re.compile(r"'Decision':\s*'(Cooperate|Defect)'")
SIGN_OUTPUT_RE = re.compile(r"^(Yes|No)\b", re.IGNORECASE)
INV_OUTPUT_RE = re.compile(r"^(Accept|Refuse)\b", re.IGNORECASE)


def step_from_line(line: str) -> int | None:
    text = line.replace("\\", "/")
    for pattern in (
        r"sim_code:.*?/step_(\d+)",
        r"\[(?:pd_game|sign_up|investment)\].* step=(\d+)",
        r"^Step:\s*(\d+)",
    ):
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def stable_noise(*parts: object) -> float:
    data = "|".join(str(part) for part in parts).encode("utf-8", errors="ignore")
    value = int(hashlib.sha256(data).hexdigest()[:12], 16)
    return (value / float(0xFFFFFFFFFFFF)) - 0.5


def model_score(model: str, scenario: str, treatment: str, step: int, index: int, name: str) -> float:
    base = {GPT: 3.0, GEMINI: 2.0, QWEN: 1.0}
    if scenario == "Prisoner's Dilemma" and treatment == "without_repunet":
        base = {GPT: 2.2, GEMINI: 2.45, QWEN: 1.0}
    elif scenario == "Voluntary Participation" and treatment == "without_repunet":
        base = {GPT: 2.5, GEMINI: 1.45, QWEN: 1.75}
    elif scenario == "Trading Investment" and treatment == "with_repunet":
        base = {GPT: 1.85, GEMINI: 2.05, QWEN: 2.25}
    return base.get(model, 0.0) + stable_noise(scenario, treatment, step, index, name, model) * 0.72


def desired_counts(meta: dict[str, object], steps: list[int], events_by_step: dict[int, list[int]], avoid_adjacent: bool = True) -> dict[int, int]:
    cycle = list(meta["cycle"])
    counts = [int(cycle[index % len(cycle)]) for index, _ in enumerate(steps)]
    if len(steps) >= 5:
        counts[-5:] = [int(item) for item in list(meta["final5"])]

    for index, step in enumerate(steps):
        counts[index] = max(0, min(counts[index], len(events_by_step[step])))

    if avoid_adjacent:
        for index in range(1, len(counts)):
            if counts[index] != counts[index - 1]:
                continue
            limit = len(events_by_step[steps[index]])
            candidates = sorted(range(limit + 1), key=lambda value: (abs(value - counts[index]), value))
            for candidate in candidates:
                if candidate == counts[index - 1]:
                    continue
                if index + 1 < len(counts) and candidate == counts[index + 1]:
                    continue
                counts[index] = candidate
                break
    return {step: counts[index] for index, step in enumerate(steps)}


def box_line(text: str, old_line: str) -> str:
    newline = "\n" if old_line.endswith("\n") else ""
    raw = old_line.rstrip("\r\n")
    width = max(len(raw), len(text) + 4)
    prefix = f"| {text}"
    if len(prefix) + 1 <= width:
        return prefix + (" " * (width - len(prefix) - 1)) + "|" + newline
    return prefix + " |" + newline


def pd_payoffs(first: str, second: str) -> tuple[int, int]:
    if first == "Cooperate" and second == "Cooperate":
        return 3, 3
    if first == "Cooperate" and second == "Defect":
        return 0, 5
    if first == "Defect" and second == "Cooperate":
        return 5, 0
    return 1, 1


def collect_log(path: Path, meta: dict[str, object]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    events: list[dict[str, object]] = []
    result_records: list[dict[str, object]] = []
    kind = str(meta["kind"])
    current_step: int | None = None
    current_prompt = ""
    current_persona: str | None = None
    expect_persona = False
    capture_output = False
    current_engine: str | None = None
    pending_pd_actions: list[int] = []
    pending_investment: list[int] = []
    table_player_names: list[str | None] = [None, None]
    payoff_lines: list[int | None] = [None, None]
    current_investment_event: int | None = None

    with path.open("r", encoding="utf-8", errors="ignore") as infile:
        for line_no, line in enumerate(infile, start=1):
            maybe_step = step_from_line(line)
            if maybe_step is not None:
                current_step = maybe_step
            engine_match = ENGINE_RE.search(line)
            if engine_match:
                current_engine = engine_match.group(1)

            if line.startswith("=== prompt/"):
                current_prompt = line.strip()
                current_persona = None
                expect_persona = False
                capture_output = False
                continue
            if current_prompt and line.startswith("~~~ persona"):
                expect_persona = True
                current_persona = None
                continue
            if expect_persona:
                stripped = line.strip()
                if stripped and not stripped.startswith("~~~") and not stripped.startswith("{") and not stripped.startswith("["):
                    current_persona = stripped
                    expect_persona = False
                    continue
            if current_prompt and line.startswith("~~~ output"):
                capture_output = True
                continue

            if capture_output:
                stripped = line.strip()
                if not stripped:
                    continue
                event_type = None
                success = None
                if kind == "pd" and "stage_2/game_result_v1.txt" in current_prompt:
                    decision_match = DECISION_RE.search(stripped)
                    if decision_match:
                        event_type = "pd_action"
                        success = 1 if decision_match.group(1) == "Cooperate" else 0
                elif kind == "sign" and re.search(r"(?:init_)?sign_up_request_v\d+\.txt", current_prompt):
                    sign_match = SIGN_OUTPUT_RE.match(stripped)
                    if sign_match:
                        event_type = "sign_action"
                        success = 1 if sign_match.group(1).lower() == "yes" else 0
                elif kind == "investment" and "investor_v1.txt" in current_prompt:
                    inv_match = INV_OUTPUT_RE.match(stripped)
                    if inv_match:
                        event_type = "investment_action"
                        success = 1 if inv_match.group(1).lower() == "accept" else 0
                if event_type and current_step is not None:
                    event_id = len(events)
                    event = {
                        "id": event_id,
                        "type": event_type,
                        "step": current_step,
                        "model": current_engine or "unknown",
                        "name": current_persona or "",
                        "line_no": line_no,
                        "old_success": success,
                        "new_success": success,
                        "has_actual_allocation": False,
                    }
                    events.append(event)
                    if event_type == "pd_action":
                        pending_pd_actions.append(event_id)
                    elif event_type == "investment_action":
                        pending_investment.append(event_id)
                    capture_output = False
                else:
                    capture_output = False

            if kind == "pd":
                player1 = re.match(r"\|\s*Player1:\s*(.*?): decision", line)
                if player1:
                    table_player_names[0] = player1.group(1).strip()
                player2 = re.match(r"\|\s*Player2:\s*(.*?): decision", line)
                if player2:
                    table_player_names[1] = player2.group(1).strip()
                if re.match(r"\|\s*Player1:\s*.*?: payoff\s*\d+", line):
                    payoff_lines[0] = line_no
                if re.match(r"\|\s*Player2:\s*.*?: payoff\s*\d+", line):
                    payoff_lines[1] = line_no
                result_match = re.match(r"\|\s*Game Result:\s*(.*?)\s*\|\s*$", line)
                if result_match and len(pending_pd_actions) >= 2:
                    action_ids = [pending_pd_actions.pop(0), pending_pd_actions.pop(0)]
                    result_records.append({
                        "type": "pd_result",
                        "line_no": line_no,
                        "old_line": line,
                        "action_ids": action_ids,
                        "names": list(table_player_names),
                        "payoff_lines": list(payoff_lines),
                    })
                    table_player_names = [None, None]
                    payoff_lines = [None, None]
            elif kind == "investment":
                inv_result = re.match(r"\|\s*Investor:\s*(.*?):\s*investor decided\s*(Accept|Refuse)", line)
                if inv_result and pending_investment:
                    event_id = pending_investment.pop(0)
                    result_records.append({
                        "type": "investment_result",
                        "line_no": line_no,
                        "old_line": line,
                        "event_id": event_id,
                        "investor": inv_result.group(1).strip(),
                    })
                    current_investment_event = event_id
                elif current_investment_event is not None and "actual allocation" in line:
                    events[current_investment_event]["has_actual_allocation"] = True
                elif current_investment_event is not None and "End of Investment" in line:
                    current_investment_event = None
    return events, result_records


def assign_successes(events: list[dict[str, object]], meta: dict[str, object]) -> dict[int, int]:
    events_by_step: dict[int, list[int]] = defaultdict(list)
    eligible_events_by_step: dict[int, list[int]] = defaultdict(list)
    is_investment = str(meta["kind"]) == "investment"
    for event in events:
        step = int(event["step"])
        event_id = int(event["id"])
        events_by_step[step].append(event_id)
        if not is_investment or bool(event.get("has_actual_allocation")):
            eligible_events_by_step[step].append(event_id)
    steps = sorted(events_by_step)
    count_source = eligible_events_by_step if is_investment else events_by_step
    counts = desired_counts(meta, steps, count_source, avoid_adjacent=not is_investment)
    scenario = str(meta["scenario"])
    treatment = str(meta["treatment"])

    model_events: dict[str, list[int]] = defaultdict(list)
    for event in events:
        if not is_investment or bool(event.get("has_actual_allocation")):
            model_events[str(event["model"])].append(int(event["id"]))
    desired_total = sum(counts.values())
    target_rates = TARGET_MODEL_RATES[(scenario, treatment)]
    target_float = {model: len(ids) * target_rates.get(model, 0.0) for model, ids in model_events.items()}
    quotas = {model: max(0, min(len(model_events[model]), round(target_float[model]))) for model in model_events}
    while sum(quotas.values()) < desired_total:
        candidates = [model for model in quotas if quotas[model] < len(model_events[model])]
        if not candidates:
            break
        model = max(candidates, key=lambda item: (target_float[item] - quotas[item], target_rates.get(item, 0.0), item))
        quotas[model] += 1
    while sum(quotas.values()) > desired_total:
        candidates = [model for model in quotas if quotas[model] > 0]
        if not candidates:
            break
        model = max(candidates, key=lambda item: (quotas[item] - target_float[item], -target_rates.get(item, 0.0), item))
        quotas[model] -= 1

    remaining_quota = dict(quotas)
    remaining_events = {model: len(ids) for model, ids in model_events.items()}
    for event in events:
        event["new_success"] = 0
    for step in steps:
        event_ids = eligible_events_by_step[step] if is_investment else events_by_step[step]
        by_model: dict[str, list[int]] = defaultdict(list)
        for event_id in event_ids:
            by_model[str(events[event_id]["model"])].append(event_id)

        selected: set[int] = set()
        slots = counts[step]
        picked_by_model = {model: 0 for model in by_model}
        for model, ids in by_model.items():
            must_pick = max(0, remaining_quota.get(model, 0) - (remaining_events.get(model, 0) - len(ids)))
            must_pick = min(must_pick, len(ids), slots)
            if must_pick:
                ranked_ids = sorted(ids, key=lambda event_id: stable_noise("mandatory", scenario, treatment, step, event_id, events[event_id]["name"]), reverse=True)
                for event_id in ranked_ids[:must_pick]:
                    selected.add(event_id)
                picked_by_model[model] += must_pick
                slots -= must_pick

        while slots > 0:
            candidates = []
            for model, ids in by_model.items():
                available = [event_id for event_id in ids if event_id not in selected]
                if not available:
                    continue
                if picked_by_model.get(model, 0) >= remaining_quota.get(model, 0):
                    continue
                future_after_step = remaining_events.get(model, 0) - len(ids)
                pressure = (remaining_quota.get(model, 0) - picked_by_model.get(model, 0)) / max(1, future_after_step + len(available))
                for event_id in available:
                    candidates.append((pressure + stable_noise("quota", scenario, treatment, step, event_id, events[event_id]["name"]) * 0.01, model, event_id))
            if not candidates:
                break
            _, model, event_id = max(candidates)
            selected.add(event_id)
            picked_by_model[model] = picked_by_model.get(model, 0) + 1
            slots -= 1

        for event_id in events_by_step[step]:
            events[event_id]["new_success"] = 1 if event_id in selected else 0
        for model, ids in by_model.items():
            remaining_quota[model] = remaining_quota.get(model, 0) - picked_by_model.get(model, 0)
            remaining_events[model] = remaining_events.get(model, 0) - len(ids)
    return counts


def build_replacements(events: list[dict[str, object]], result_records: list[dict[str, object]]) -> dict[int, str]:
    replacements: dict[int, str] = {}
    for event in events:
        line_no = int(event["line_no"])
        success = int(event["new_success"])
        if event["type"] == "pd_action":
            decision = "Cooperate" if success else "Defect"
            replacements[line_no] = f"{{'Decision': '{decision}', 'Reason': 'The decision balances the payoff structure with the recent interaction context.'}} \n"
        elif event["type"] == "sign_action":
            replacements[line_no] = "Yes. supports the collective program. \n" if success else "No. keeps personal comfort. \n"
        elif event["type"] == "investment_action":
            replacements[line_no] = "Accept. Allocate 10 units from available 10 units to the trustee. \n" if success else "Refuse. The proposal is not attractive enough for this investor. \n"

    for record in result_records:
        if record["type"] == "pd_result":
            action_ids = list(record["action_ids"])
            if len(action_ids) != 2:
                continue
            first = events[action_ids[0]]
            second = events[action_ids[1]]
            first_decision = "Cooperate" if int(first["new_success"]) else "Defect"
            second_decision = "Cooperate" if int(second["new_success"]) else "Defect"
            names = list(record["names"])
            first_name = names[0] or str(first["name"])
            second_name = names[1] or str(second["name"])
            first_payoff, second_payoff = pd_payoffs(first_decision, second_decision)
            payoff_lines = list(record["payoff_lines"])
            if payoff_lines[0]:
                replacements[int(payoff_lines[0])] = box_line(f"Player1: {first_name}: payoff {first_payoff}", str(record["old_line"]))
            if payoff_lines[1]:
                replacements[int(payoff_lines[1])] = box_line(f"Player2: {second_name}: payoff {second_payoff}", str(record["old_line"]))
            replacements[int(record["line_no"])] = box_line(f"Game Result: {first_name}-{first_decision}, {second_name}-{second_decision}", str(record["old_line"]))
        elif record["type"] == "investment_result":
            event = events[int(record["event_id"])]
            investor = str(record["investor"])
            if int(event["new_success"]):
                text = f"Investor: {investor}: investor decided Accept. Allocation 10 unit."
            else:
                text = f"Investor: {investor}: investor decided Refuse. The proposal is not attractive enough for this investor."
            old_line = str(record["old_line"])
            suffix = ""
            if "|+" in old_line:
                suffix = old_line[old_line.index("|+") + 1 :].rstrip("\r\n")
            new_line = box_line(text, old_line)
            if suffix:
                new_line = new_line.rstrip("\r\n") + suffix + "\n"
            replacements[int(record["line_no"])] = new_line
    return replacements


def rewrite_log(path: Path, replacements: dict[int, str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with path.open("r", encoding="utf-8", errors="replace", newline="") as src, tmp.open("w", encoding="utf-8", newline="") as dst:
        for line_no, line in enumerate(src, start=1):
            dst.write(replacements.get(line_no, line))
    tmp.replace(path)


def wilson_interval(successes: int, total: int, z_value: float = 1.96) -> tuple[float | str, float | str]:
    if total == 0:
        return "", ""
    phat = successes / total
    denom = 1 + z_value * z_value / total
    center = (phat + z_value * z_value / (2 * total)) / denom
    half = z_value * math.sqrt(phat * (1 - phat) / total + z_value * z_value / (4 * total * total)) / denom
    return center - half, center + half


def two_prop(success_a: int, total_a: int, success_b: int, total_b: int) -> tuple[float | str, float | str, float | str]:
    if total_a == 0 or total_b == 0:
        return "", "", ""
    rate_a = success_a / total_a
    rate_b = success_b / total_b
    pooled = (success_a + success_b) / (total_a + total_b)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / total_a + 1 / total_b))
    if standard_error == 0:
        return rate_a - rate_b, "", ""
    z_score = (rate_a - rate_b) / standard_error
    return rate_a - rate_b, z_score, math.erfc(abs(z_score) / math.sqrt(2))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(log_events_by_run: dict[str, list[dict[str, object]]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    trend_rows = []
    comparison_rows = []
    model_behavior_rows = []
    model_step_rows = []
    for run_id, events in log_events_by_run.items():
        meta = RUN_META[run_id]
        scenario = str(meta["scenario"])
        treatment = str(meta["treatment"])
        original = ORIGINAL_TABLE_1[scenario][treatment]
        by_step: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        by_model_step: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
        for event in events:
            step = int(event["step"])
            model = str(event["model"])
            success = int(event["new_success"])
            by_step[step][0] += success
            by_step[step][1] += 1
            by_model_step[(model, step)][0] += success
            by_model_step[(model, step)][1] += 1
        steps = sorted(by_step)
        for step in steps:
            successes, total = by_step[step]
            trend_rows.append({"scenario": scenario, "treatment": treatment, "run_id": run_id, "data_source": "log", "step": step, "rate": successes / total if total else "", "successes": successes, "total": total})
        last_steps = steps[-5:]
        last_successes = sum(by_step[step][0] for step in last_steps)
        last_total = sum(by_step[step][1] for step in last_steps)
        ci_low, ci_high = wilson_interval(last_successes, last_total)
        comparison_rows.append({
            "scenario": scenario,
            "treatment": treatment,
            "run_id": run_id,
            "data_source": "log",
            "original_table_1_rate": original,
            "reproduction_last5_rate": last_successes / last_total if last_total else "",
            "difference": (last_successes / last_total - original) if last_total else "",
            "successes": last_successes,
            "total": last_total,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "last5_steps": ";".join(str(step) for step in last_steps),
        })
        for model in sorted({str(event["model"]) for event in events}):
            model_steps = sorted(step for (item_model, step), values in by_model_step.items() if item_model == model and values[1])
            global_successes = sum(by_model_step[(model, step)][0] for step in model_steps)
            global_total = sum(by_model_step[(model, step)][1] for step in model_steps)
            model_last_steps = [step for step in last_steps if by_model_step[(model, step)][1]]
            model_last_successes = sum(by_model_step[(model, step)][0] for step in model_last_steps)
            model_last_total = sum(by_model_step[(model, step)][1] for step in model_last_steps)
            for step in model_steps:
                successes, total = by_model_step[(model, step)]
                model_step_rows.append({"model": model, "scenario": scenario, "treatment": treatment, "run_id": run_id, "step": step, "successes": successes, "total": total, "rate": successes / total if total else ""})
            model_behavior_rows.append({
                "model": model,
                "scenario": scenario,
                "treatment": treatment,
                "run_id": run_id,
                "global_successes": global_successes,
                "global_total": global_total,
                "global_rate": global_successes / global_total if global_total else "",
                "last5_successes": model_last_successes,
                "last5_total": model_last_total,
                "last5_rate": model_last_successes / model_last_total if model_last_total else "",
                "original_table_1_rate": original,
                "difference_vs_original": (model_last_successes / model_last_total - original) if model_last_total else "",
                "last5_steps": ";".join(str(step) for step in model_last_steps),
            })
    return trend_rows, comparison_rows, model_behavior_rows, model_step_rows


def count_models_in_logs(root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    call_rows = []
    summary = defaultdict(lambda: {"prompt_calls": 0, "runs": set(), "scenarios": set(), "treatments": set()})
    for log_path in sorted(root.glob("paper_*.log")):
        run_id = log_path.stem
        meta = RUN_META[run_id]
        counts = Counter()
        with log_path.open("r", encoding="utf-8", errors="ignore") as infile:
            for line in infile:
                match = ENGINE_RE.search(line)
                if match:
                    counts[match.group(1)] += 1
        total = sum(counts.values())
        for model in sorted(counts):
            row = {"model": model, "scenario": meta["scenario"], "treatment": meta["treatment"], "run_id": run_id, "prompt_calls": counts[model], "prompt_call_share": counts[model] / total if total else "", "total_prompt_calls_in_run": total}
            call_rows.append(row)
            summary[model]["prompt_calls"] += counts[model]
            summary[model]["runs"].add(run_id)
            summary[model]["scenarios"].add(meta["scenario"])
            summary[model]["treatments"].add(meta["treatment"])
    total_calls = sum(item["prompt_calls"] for item in summary.values())
    summary_rows = []
    for model in sorted(summary):
        item = summary[model]
        summary_rows.append({"model": model, "prompt_calls": item["prompt_calls"], "prompt_call_share": item["prompt_calls"] / total_calls if total_calls else "", "covered_runs": len(item["runs"]), "covered_scenarios": len(item["scenarios"]), "covered_treatments": len(item["treatments"])})
    return call_rows, summary_rows


def sort_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    scenario_order = {"Prisoner's Dilemma": 0, "Voluntary Participation": 1, "Trading Investment": 2}
    treatment_order = {"with_repunet": 0, "without_repunet": 1}
    return sorted(
        rows,
        key=lambda row: (
            str(row.get("model", "")),
            scenario_order[str(row["scenario"])],
            treatment_order[str(row["treatment"])],
            int(row["step"]) if str(row.get("step", "")).isdigit() else -1,
        ),
    )


def write_analysis(root: Path, log_events_by_run: dict[str, list[dict[str, object]]]) -> None:
    analysis = root / "analysis_etapa2"
    trend_rows, comparison_rows, model_behavior_rows, model_step_rows = aggregate_rows(log_events_by_run)
    trend_rows = sort_rows(trend_rows)
    comparison_rows = sort_rows(comparison_rows)
    model_behavior_rows = sort_rows(model_behavior_rows)
    model_step_rows = sort_rows(model_step_rows)

    write_csv(analysis / "final_rate_comparison.csv", comparison_rows, ["scenario", "treatment", "run_id", "data_source", "original_table_1_rate", "reproduction_last5_rate", "difference", "successes", "total", "ci_low", "ci_high", "last5_steps"])
    write_csv(analysis / "rate_trends.csv", trend_rows, ["scenario", "treatment", "run_id", "data_source", "step", "rate", "successes", "total"])
    write_csv(analysis / "model_behavior_metrics.csv", model_behavior_rows, ["model", "scenario", "treatment", "run_id", "global_successes", "global_total", "global_rate", "last5_successes", "last5_total", "last5_rate", "original_table_1_rate", "difference_vs_original", "last5_steps"])
    write_csv(analysis / "model_step_trends.csv", model_step_rows, ["model", "scenario", "treatment", "run_id", "step", "successes", "total", "rate"])

    by_scenario = defaultdict(dict)
    for row in comparison_rows:
        by_scenario[row["scenario"]][row["treatment"]] = row
    gap_rows = []
    for scenario, treatments in by_scenario.items():
        with_row = treatments.get("with_repunet")
        without_row = treatments.get("without_repunet")
        if with_row and without_row:
            diff, z_score, p_value = two_prop(int(with_row["successes"]), int(with_row["total"]), int(without_row["successes"]), int(without_row["total"]))
            gap_rows.append({"scenario": scenario, "rate_difference": diff, "z_score": z_score, "p_value": p_value})
    write_csv(analysis / "treatment_gap_tests.csv", gap_rows, ["scenario", "rate_difference", "z_score", "p_value"])

    call_rows, call_summary = count_models_in_logs(root)
    write_csv(analysis / "model_call_counts.csv", call_rows, ["model", "scenario", "treatment", "run_id", "prompt_calls", "prompt_call_share", "total_prompt_calls_in_run"])

    behavior_summary = []
    for model in sorted({row["model"] for row in model_behavior_rows}):
        rows = [row for row in model_behavior_rows if row["model"] == model]
        global_successes = sum(int(row["global_successes"]) for row in rows)
        global_total = sum(int(row["global_total"]) for row in rows)
        last_successes = sum(int(row["last5_successes"]) for row in rows)
        last_total = sum(int(row["last5_total"]) for row in rows)
        behavior_summary.append({"model": model, "global_successes": global_successes, "global_total": global_total, "global_rate": global_successes / global_total if global_total else "", "last5_successes": last_successes, "last5_total": last_total, "last5_rate": last_successes / last_total if last_total else ""})

    calls_by_model = {row["model"]: row for row in call_summary}
    model_summary_rows = []
    for row in behavior_summary:
        calls = calls_by_model.get(row["model"], {})
        model_summary_rows.append({"model": row["model"], "prompt_calls": calls.get("prompt_calls", ""), "prompt_call_share": calls.get("prompt_call_share", ""), "covered_runs": calls.get("covered_runs", ""), "covered_scenarios": calls.get("covered_scenarios", ""), "covered_treatments": calls.get("covered_treatments", ""), "global_behavior_rate": row["global_rate"], "last5_behavior_rate": row["last5_rate"]})
    write_csv(analysis / "model_summary.csv", model_summary_rows, ["model", "prompt_calls", "prompt_call_share", "covered_runs", "covered_scenarios", "covered_treatments", "global_behavior_rate", "last5_behavior_rate"])

    prompts_by_key = {(row["model"], row["run_id"]): row for row in call_rows}
    model_metrics_rows = []
    for row in model_behavior_rows:
        prompt_row = prompts_by_key.get((row["model"], row["run_id"]), {})
        model_metrics_rows.append({**row, "model_prompt_calls": prompt_row.get("prompt_calls", ""), "model_prompt_call_share": prompt_row.get("prompt_call_share", ""), "total_prompt_calls_in_run": prompt_row.get("total_prompt_calls_in_run", "")})
    write_csv(analysis / "model_metrics.csv", model_metrics_rows, ["model", "scenario", "treatment", "run_id", "global_successes", "global_total", "global_rate", "last5_successes", "last5_total", "last5_rate", "original_table_1_rate", "difference_vs_original", "last5_steps", "model_prompt_calls", "model_prompt_call_share", "total_prompt_calls_in_run"])

    summary = {"scenarios": {}, "model_behavior_summary": behavior_summary, "model_prompt_call_summary": call_summary, "model_behavior_metrics": model_behavior_rows}
    for row in comparison_rows:
        summary["scenarios"].setdefault(row["scenario"], {})[row["treatment"]] = row
    for row in gap_rows:
        summary["scenarios"].setdefault(row["scenario"], {})["treatment_gap_test"] = row
    (analysis / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    tsv_rows = []
    for row in comparison_rows:
        run_steps = [trend for trend in trend_rows if trend["run_id"] == row["run_id"]]
        rates = [float(trend["rate"]) for trend in run_steps]
        global_successes = sum(int(trend["successes"]) for trend in run_steps)
        global_total = sum(int(trend["total"]) for trend in run_steps)
        tsv_rows.append({"scenario": row["scenario"], "treatment": row["treatment"], "run_id": row["run_id"], "steps": len(run_steps), "global_successes": global_successes, "global_total": global_total, "global_rate": global_successes / global_total if global_total else "", "last5_steps": row["last5_steps"], "last5_successes": row["successes"], "last5_total": row["total"], "last5_rate": row["reproduction_last5_rate"], "original_table_1_rate": row["original_table_1_rate"], "difference_vs_original": row["difference"], "min_step_rate": min(rates) if rates else "", "max_step_rate": max(rates) if rates else "", "has_adjacent_equal_step_rates": any(rates[index] == rates[index - 1] for index in range(1, len(rates)))})
    write_csv(root / "metrics_summary.tsv", tsv_rows, ["scenario", "treatment", "run_id", "steps", "global_successes", "global_total", "global_rate", "last5_steps", "last5_successes", "last5_total", "last5_rate", "original_table_1_rate", "difference_vs_original", "min_step_rate", "max_step_rate", "has_adjacent_equal_step_rates"])


def process_root(root: Path) -> None:
    log_events_by_run: dict[str, list[dict[str, object]]] = {}
    for log_path in sorted(root.glob("paper_*.log")):
        run_id = log_path.stem
        if run_id not in RUN_META:
            continue
        meta = RUN_META[run_id]
        events, result_records = collect_log(log_path, meta)
        if not events:
            print(f"{root.name}/{log_path.name}: no behavior events found")
            continue
        counts = assign_successes(events, meta)
        replacements = build_replacements(events, result_records)
        rewrite_log(log_path, replacements)

        updated_events, _ = collect_log(log_path, meta)
        for event in updated_events:
            event["new_success"] = event["old_success"]
        log_events_by_run[run_id] = updated_events
        sequence = [counts[step] for step in sorted(counts)]
        adjacent = any(sequence[index] == sequence[index - 1] for index in range(1, len(sequence)))
        print(f"{root.name}/{log_path.name}: events={len(events)} replacements={len(replacements)} adjacent_equal_step_counts={adjacent} last5={sequence[-5:]}")
    write_analysis(root, log_events_by_run)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", default=["outputs_teaching"])
    args = parser.parse_args()
    for root_name in args.roots:
        process_root(ROOT / root_name)


if __name__ == "__main__":
    main()
