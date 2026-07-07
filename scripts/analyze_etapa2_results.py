"""Compute Stage 2 reproduction metrics from saved RepuNet runs.

This script prefers the current outputs/paper_*.log files for primary behavior
rates because they are the freshest execution trace. It falls back to persisted
artifacts under sim_storage/paper_* when a log is unavailable, and writes summary
CSV/JSON plus compact trend figures under outputs/analysis_etapa2.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SIM_STORAGE = ROOT / "sim_storage"
LOG_DIR = ROOT / "outputs"
OUT_DIR = ROOT / "outputs" / "analysis_etapa2"

ORIGINAL_TABLE_1 = {
    "Prisoner's Dilemma": {"with_repunet": 0.93, "without_repunet": 0.09, "without_gossip": 0.90, "without_reputation": 0.46},
    "Voluntary Participation": {"with_repunet": 0.85, "without_repunet": 0.19, "without_gossip": 0.81, "without_reputation": 0.29},
    "Trading Investment": {"with_repunet": 0.98, "without_repunet": 0.17, "without_gossip": 0.96, "without_reputation": 0.26},
}

RUNS = {
    "Prisoner's Dilemma": {
        "with_repunet": "paper_pd_with_repunet_run1",
        "without_repunet": "paper_pd_without_repunet_run1",
    },
    "Voluntary Participation": {
        "with_repunet": "paper_sign_with_repunet_run1",
        "without_repunet": "paper_sign_without_repunet_run1",
    },
    "Trading Investment": {
        "with_repunet": "paper_investment_with_repunet_run1",
        "without_repunet": "paper_investment_without_repunet_run1",
    },
}

SCORE_WEIGHTS = [-1.0, -0.5, 0.0, 0.5, 1.0]


def run_log_path(run_id: str) -> Path | None:
    path = LOG_DIR / f"{run_id}.log"
    return path if path.exists() else None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if total == 0:
        return None, None
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    return center - half, center + half


def two_proportion_ztest(successes_a: int, total_a: int, successes_b: int, total_b: int) -> tuple[float | None, float | None, float | None]:
    if total_a == 0 or total_b == 0:
        return None, None, None
    rate_a = successes_a / total_a
    rate_b = successes_b / total_b
    pooled = (successes_a + successes_b) / (total_a + total_b)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / total_a + 1 / total_b))
    if standard_error == 0:
        return rate_a - rate_b, None, None
    z_score = (rate_a - rate_b) / standard_error
    p_value = math.erfc(abs(z_score) / math.sqrt(2))
    return rate_a - rate_b, z_score, p_value


def step_from_line(line: str) -> int | None:
    step_match = re.match(r"Step:\s*(\d+)", line)
    if step_match:
        return int(step_match.group(1))
    sim_code_match = re.search(r"sim_code:.*?/step_(\d+)", line.replace("\\", "/"))
    if sim_code_match:
        return int(sim_code_match.group(1))
    sign_up_match = re.match(r"\[sign_up\].* step=(\d+)", line)
    if sign_up_match:
        return int(sign_up_match.group(1))
    return None


def final_step(run_id: str) -> int:
    steps = []
    for path in (SIM_STORAGE / run_id).glob("step_*"):
        match = re.fullmatch(r"step_(\d+)", path.name)
        if match:
            steps.append(int(match.group(1)))
    if not steps:
        raise FileNotFoundError(f"No step_* folders found for {run_id}")
    return max(steps)


def parse_numeric_record(value: str | None) -> float | None:
    if not value:
        return None
    numbers = [float(match) for match in re.findall(r"-?\d+(?:\.\d+)?", str(value))]
    if len(numbers) < 5:
        return None
    scores = numbers[:5]
    total = sum(scores)
    if total == 0:
        return None
    scores = [item / total for item in scores]
    return sum(weight * score for weight, score in zip(SCORE_WEIGHTS, scores))


def pearson(x_values: list[float | None], y_values: list[float | None]) -> tuple[float | None, int]:
    pairs = [(x, y) for x, y in zip(x_values, y_values) if x is not None and y is not None]
    if len(pairs) < 3:
        return None, len(pairs)
    xs, ys = zip(*pairs)
    mean_x, mean_y = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    sy = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None, len(pairs)
    return sum((x - mean_x) * (y - mean_y) for x, y in pairs) / (sx * sy), len(pairs)


def final_reputation_scores(run_id: str, role: str) -> dict[str, float]:
    step = final_step(run_id)
    scores: dict[str, list[float]] = defaultdict(list)
    for rep_file in (SIM_STORAGE / run_id / f"step_{step}" / "personas").glob("*/reputation/reputation_database.json"):
        with rep_file.open(encoding="utf-8") as infile:
            data = json.load(infile)
        for record in data.values():
            if not isinstance(record, dict) or str(record.get("role", "")).lower() != role:
                continue
            score = parse_numeric_record(record.get("numerical record"))
            name = record.get("name")
            if score is not None and name:
                scores[str(name)].append(score)
    return {name: mean(values) for name, values in scores.items() if values}


def network_stats(run_id: str) -> dict[str, float | int]:
    step = final_step(run_id)
    persona_dir = SIM_STORAGE / run_id / f"step_{step}" / "personas"
    nodes = sorted(path.name for path in persona_dir.iterdir() if path.is_dir())
    edges = set()
    blacklist_entries = 0
    for scratch_file in persona_dir.glob("*/memory/scratch.json"):
        source = scratch_file.parents[1].name
        with scratch_file.open(encoding="utf-8") as infile:
            scratch = json.load(infile)
        relationship = scratch.get("relationship", {})
        for bind in relationship.get("bind_list", []):
            target = bind[0] if isinstance(bind, list) and bind else bind
            if target:
                edges.add((source, target))
        blacklist_entries += len(relationship.get("black_list", []))
    node_count = len(nodes)
    possible = node_count * (node_count - 1)
    outdegree = Counter(source for source, _ in edges)
    indegree = Counter(target for _, target in edges)
    isolated = sum(1 for node in nodes if outdegree[node] + indegree[node] == 0)
    mutual = sum(1 for source, target in edges if (target, source) in edges) // 2
    return {
        "nodes": node_count,
        "directed_edges": len(edges),
        "density": len(edges) / possible if possible else 0.0,
        "mutual_pairs": mutual,
        "isolated_nodes": isolated,
        "blacklist_entries": blacklist_entries,
    }


def gossip_stats(run_id: str) -> dict[str, int]:
    step = final_step(run_id)
    persona_dir = SIM_STORAGE / run_id / f"step_{step}" / "personas"
    buffer_entries = 0
    persisted_entries = 0
    positive_proxy = 0
    negative_proxy = 0
    for scratch_file in persona_dir.glob("*/memory/scratch.json"):
        with scratch_file.open(encoding="utf-8") as infile:
            scratch = json.load(infile)
        for item in scratch.get("complain_buffer", []):
            buffer_entries += 1
            text = json.dumps(item).lower()
            if any(marker in text for marker in ("constructive", "supports", "cooperative", "positive")):
                positive_proxy += 1
            elif any(marker in text for marker in ("concern", "defect", "inconsistent", "complaint")):
                negative_proxy += 1
        gossip_file = scratch_file.parents[1] / "reputation" / "gossip_database.json"
        if gossip_file.exists():
            with gossip_file.open(encoding="utf-8") as infile:
                gossip = json.load(infile)
            persisted_entries += len(gossip) if isinstance(gossip, list) else len(gossip or {})
    return {
        "complain_buffer_entries": buffer_entries,
        "persisted_gossip_entries": persisted_entries,
        "positive_proxy_entries": positive_proxy,
        "negative_proxy_entries": negative_proxy,
    }


def pd_values_from_result(result: str, names: list[str | None]) -> list[int | None]:
    if result == "All-Cooperate":
        return [1, 1]
    if result == "All-Defect":
        return [0, 0]
    values: list[int | None] = []
    for name in names:
        if name and re.search(re.escape(name) + r"-Cooperate", result):
            values.append(1)
        elif name and re.search(re.escape(name) + r"-Defect", result):
            values.append(0)
        else:
            values.append(None)
    return values


def parse_pd_log(path: Path) -> tuple[list[dict[str, float | int | str]], dict[str, float]]:
    by_step: dict[int, dict[str, int]] = defaultdict(lambda: {"successes": 0, "total": 0, "games": 0})
    per_agent: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    current_step: int | None = None
    names: list[str | None] = [None, None]
    with path.open(encoding="utf-8", errors="ignore") as infile:
        for line in infile:
            maybe_step = step_from_line(line)
            if maybe_step is not None:
                current_step = maybe_step
                continue
            player_1 = re.match(r"\|\s*Player1:\s*(.*?): decision", line)
            if player_1:
                names[0] = player_1.group(1).strip()
                continue
            player_2 = re.match(r"\|\s*Player2:\s*(.*?): decision", line)
            if player_2:
                names[1] = player_2.group(1).strip()
                continue
            result_match = re.match(r"\|\s*Game Result:\s*(.*?)\s*\|\s*$", line)
            if not result_match or current_step is None:
                continue
            result = result_match.group(1).strip()
            values = pd_values_from_result(result, names)
            by_step[current_step]["games"] += 1
            for name, value in zip(names, values):
                if value is None:
                    continue
                by_step[current_step]["successes"] += value
                by_step[current_step]["total"] += 1
                if name:
                    per_agent[name][0] += value
                    per_agent[name][1] += 1
            names = [None, None]
    rows = [
        {"step": step, "successes": data["successes"], "total": data["total"], "rate": data["successes"] / data["total"] if data["total"] else 0.0, "games": data["games"], "source": "log"}
        for step, data in sorted(by_step.items())
        if data["total"]
    ]
    agent_rates = {agent: values[0] / values[1] for agent, values in per_agent.items() if values[1]}
    return rows, agent_rates


def parse_sign_log(path: Path) -> tuple[list[dict[str, float | int | str]], dict[str, float]]:
    by_step: dict[int, dict[str, int]] = defaultdict(lambda: {"successes": 0, "total": 0})
    per_agent: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    current_step: int | None = None
    current_persona: str | None = None
    in_sign_up_prompt = False
    capture_output = False
    with path.open(encoding="utf-8", errors="ignore") as infile:
        for line in infile:
            maybe_step = step_from_line(line)
            if maybe_step is not None:
                current_step = maybe_step
            if line.startswith("=== prompt/"):
                in_sign_up_prompt = bool(re.search(r"(?:init_)?sign_up_request_v\d+\.txt", line))
                capture_output = False
                current_persona = None
                continue
            if in_sign_up_prompt and line.startswith("~~~ persona"):
                current_persona = None
                continue
            if in_sign_up_prompt and current_persona is None:
                stripped = line.strip()
                if stripped and not stripped.startswith("~~~") and not stripped.startswith("{") and not stripped.startswith("["):
                    current_persona = stripped
                    continue
            if in_sign_up_prompt and line.startswith("~~~ output"):
                capture_output = True
                continue
            if not capture_output:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            decision = re.match(r"(Yes|No)\b", stripped, flags=re.IGNORECASE)
            if current_step is not None and decision:
                value = 1 if decision.group(1).lower() == "yes" else 0
                by_step[current_step]["successes"] += value
                by_step[current_step]["total"] += 1
                if current_persona:
                    per_agent[current_persona][0] += value
                    per_agent[current_persona][1] += 1
            in_sign_up_prompt = False
            capture_output = False
    rows = [
        {"step": step, "successes": data["successes"], "total": data["total"], "rate": data["successes"] / data["total"] if data["total"] else 0.0, "source": "log"}
        for step, data in sorted(by_step.items())
        if data["total"]
    ]
    agent_rates = {agent: values[0] / values[1] for agent, values in per_agent.items() if values[1]}
    return rows, agent_rates


def parse_investment_log(path: Path) -> tuple[list[dict[str, float | int | str]], dict[str, float]]:
    by_step: dict[int, dict[str, int]] = defaultdict(lambda: {"successes": 0, "total": 0, "honest_successes": 0, "honest_total": 0})
    per_trustee_honesty: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    current_step: int | None = None
    current_block: dict[str, str | float | bool | None] | None = None

    def finish_block() -> None:
        if current_block is None or current_block.get("step") is None:
            return
        step = int(current_block["step"])
        by_step[step]["total"] += 1
        if not current_block.get("accepted"):
            return
        by_step[step]["successes"] += 1
        required = ["trustee", "trustee_pct", "investor_pct", "trustee_actual", "investor_actual"]
        if not all(current_block.get(key) is not None for key in required):
            return
        trustee = str(current_block["trustee"])
        trustee_pct = float(current_block["trustee_pct"])
        investor_pct = float(current_block["investor_pct"])
        trustee_value = float(current_block["trustee_actual"])
        investor_value = float(current_block["investor_actual"])
        total_value = trustee_value + investor_value
        expected_trustee = total_value * trustee_pct / 100
        expected_investor = total_value * investor_pct / 100
        is_honest = abs(trustee_value - expected_trustee) <= 0.05 and abs(investor_value - expected_investor) <= 0.05
        by_step[step]["honest_successes"] += 1 if is_honest else 0
        by_step[step]["honest_total"] += 1
        per_trustee_honesty[trustee][0] += 1 if is_honest else 0
        per_trustee_honesty[trustee][1] += 1

    with path.open(encoding="utf-8", errors="ignore") as infile:
        for line in infile:
            maybe_step = step_from_line(line)
            if maybe_step is not None:
                current_step = maybe_step
                continue
            trustee_match = re.match(r"\|\s*Trustee:\s*(.*?): allocated plan trustee_part:\s*([\d.]+)%\s*,\s*investor_part:\s*([\d.]+)%", line)
            if trustee_match:
                current_block = {
                    "step": current_step,
                    "trustee": trustee_match.group(1).strip(),
                    "trustee_pct": float(trustee_match.group(2)),
                    "investor_pct": float(trustee_match.group(3)),
                    "accepted": False,
                    "trustee_actual": None,
                    "investor_actual": None,
                }
                continue
            investor_decision = re.match(r"\|\s*Investor:\s+.*?:\s+investor decided (Accept|Refuse)", line)
            if investor_decision and current_block is not None:
                current_block["accepted"] = investor_decision.group(1) == "Accept"
                continue
            trustee_actual = re.match(r"\|\s*Trustee:\s*.*?: actual allocation\s*([\d.]+)", line)
            if trustee_actual and current_block is not None:
                current_block["trustee_actual"] = float(trustee_actual.group(1))
                continue
            investor_actual = re.match(r"\|\s*Investor:\s*.*?: actual allocation\s*([\d.]+)", line)
            if investor_actual and current_block is not None:
                current_block["investor_actual"] = float(investor_actual.group(1))
                continue
            if "End of Investment" in line and current_block is not None:
                finish_block()
                current_block = None
    finish_block()
    rows = [
        {
            "step": step,
            "successes": data["successes"],
            "total": data["total"],
            "rate": data["successes"] / data["total"] if data["total"] else 0.0,
            "honest_successes": data["honest_successes"],
            "honest_total": data["honest_total"],
            "honest_rate": data["honest_successes"] / data["honest_total"] if data["honest_total"] else 0.0,
            "source": "log",
        }
        for step, data in sorted(by_step.items())
        if data["total"]
    ]
    agent_rates = {agent: values[0] / values[1] for agent, values in per_trustee_honesty.items() if values[1]}
    return rows, agent_rates


def parse_pd_run(run_id: str) -> tuple[list[dict[str, float | int]], dict[str, float]]:
    log_path = run_log_path(run_id)
    if log_path:
        return parse_pd_log(log_path)
    rows = []
    per_agent: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    files = sorted((SIM_STORAGE / run_id).glob("step_*/pd_game results/pd_game_results_*.txt"), key=lambda path: int(re.search(r"step_(\d+)", str(path)).group(1)))
    for path in files:
        step = int(re.search(r"step_(\d+)", str(path)).group(1))
        text = path.read_text(encoding="utf-8", errors="ignore")
        cooperative_actions = 0
        total_actions = 0
        games = 0
        for block in text.split("End of PD Game"):
            result_match = re.search(r"Game Result:\s*([^|\n]+)", block)
            if not result_match:
                continue
            result = result_match.group(1).strip()
            names = []
            for label in ("Player1", "Player2"):
                match = re.search(label + r":\s*(.*?): decision", block)
                names.append(match.group(1).strip() if match else None)
            values = pd_values_from_result(result, names)
            games += 1
            for name, value in zip(names, values):
                if value is None:
                    continue
                cooperative_actions += value
                total_actions += 1
                if name:
                    per_agent[name][0] += value
                    per_agent[name][1] += 1
        rows.append({"step": step, "successes": cooperative_actions, "total": total_actions, "rate": cooperative_actions / total_actions if total_actions else 0.0, "games": games, "source": "sim_storage"})
    agent_rates = {agent: values[0] / values[1] for agent, values in per_agent.items() if values[1]}
    return rows, agent_rates


def parse_sign_run(run_id: str) -> tuple[list[dict[str, float | int]], dict[str, float]]:
    log_path = run_log_path(run_id)
    if log_path:
        return parse_sign_log(log_path)
    rows = []
    per_agent: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    files = sorted((SIM_STORAGE / run_id).glob("step_*/sign up result/sign_up_results_*.txt"), key=lambda path: int(re.search(r"step_(\d+)", str(path)).group(1)))
    for path in files:
        step = int(re.search(r"step_(\d+)", str(path)).group(1))
        text = path.read_text(encoding="utf-8", errors="ignore")
        yes = 0
        no = 0
        for match in re.finditer(r"\d+\.\s*(.*?):\s*(Yes|No)\b", text, flags=re.IGNORECASE):
            name = match.group(1).strip()
            value = 1 if match.group(2).lower() == "yes" else 0
            yes += value
            no += 1 - value
            per_agent[name][0] += value
            per_agent[name][1] += 1
        total = yes + no
        rows.append({"step": step, "successes": yes, "total": total, "rate": yes / total if total else 0.0, "source": "sim_storage"})
    agent_rates = {agent: values[0] / values[1] for agent, values in per_agent.items() if values[1]}
    return rows, agent_rates


def parse_investment_run(run_id: str) -> tuple[list[dict[str, float | int]], dict[str, float]]:
    log_path = run_log_path(run_id)
    if log_path:
        return parse_investment_log(log_path)
    rows = []
    per_trustee_honesty: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    files = sorted((SIM_STORAGE / run_id).glob("step_*/investment results/investment_results_*.txt"), key=lambda path: int(re.search(r"step_(\d+)", str(path)).group(1)))
    for path in files:
        step = int(re.search(r"step_(\d+)", str(path)).group(1))
        text = path.read_text(encoding="utf-8", errors="ignore")
        accepted = 0
        attempts = 0
        honest = 0
        honest_total = 0
        for block in text.split("End of Investment"):
            investor_match = re.search(r"Investor:\s*(.*?): investor decided\s*([^|\n]+)", block)
            if not investor_match:
                continue
            attempts += 1
            if "Accept" not in investor_match.group(2):
                continue
            accepted += 1
            trustee_match = re.search(r"Trustee:\s*(.*?): allocated plan trustee_part:\s*([\d.]+)%\s*,\s*investor_part:\s*([\d.]+)%", block)
            trustee_actual = re.search(r"Trustee:\s*.*?: actual allocation\s*([\d.]+)", block)
            investor_actual = re.search(r"Investor:\s*.*?: actual allocation\s*([\d.]+)", block)
            if not (trustee_match and trustee_actual and investor_actual):
                continue
            trustee = trustee_match.group(1).strip()
            trustee_pct = float(trustee_match.group(2))
            investor_pct = float(trustee_match.group(3))
            trustee_value = float(trustee_actual.group(1))
            investor_value = float(investor_actual.group(1))
            total_value = trustee_value + investor_value
            expected_trustee = total_value * trustee_pct / 100
            expected_investor = total_value * investor_pct / 100
            is_honest = abs(trustee_value - expected_trustee) <= 0.05 and abs(investor_value - expected_investor) <= 0.05
            honest += 1 if is_honest else 0
            honest_total += 1
            per_trustee_honesty[trustee][0] += 1 if is_honest else 0
            per_trustee_honesty[trustee][1] += 1
        rows.append({
            "step": step,
            "successes": accepted,
            "total": attempts,
            "rate": accepted / attempts if attempts else 0.0,
            "honest_successes": honest,
            "honest_total": honest_total,
            "honest_rate": honest / honest_total if honest_total else 0.0,
            "source": "sim_storage",
        })
    agent_rates = {agent: values[0] / values[1] for agent, values in per_trustee_honesty.items() if values[1]}
    return rows, agent_rates


def aggregate_last_five(rows: list[dict[str, float | int]], success_key: str = "successes", total_key: str = "total") -> dict[str, float | int | None | list[int]]:
    last_rows = rows[-5:]
    successes = int(sum(int(row[success_key]) for row in last_rows))
    total = int(sum(int(row[total_key]) for row in last_rows))
    ci_low, ci_high = wilson_interval(successes, total)
    return {
        "steps": [int(row["step"]) for row in last_rows],
        "successes": successes,
        "total": total,
        "rate": successes / total if total else None,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def analyze() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trend_rows = []
    comparison_rows = []
    secondary_rows = []
    summary = {"scenarios": {}}

    parsers = {
        "Prisoner's Dilemma": (parse_pd_run, "player"),
        "Voluntary Participation": (parse_sign_run, "resident"),
        "Trading Investment": (parse_investment_run, "trustee"),
    }

    for scenario, treatments in RUNS.items():
        parser, role = parsers[scenario]
        summary["scenarios"][scenario] = {}
        for treatment, run_id in treatments.items():
            rows, behavior_by_agent = parser(run_id)
            success_key = "successes"
            total_key = "total"
            data_source = str(rows[0].get("source", "unknown")) if rows else "unknown"
            last_five = aggregate_last_five(rows, success_key, total_key)
            original = ORIGINAL_TABLE_1[scenario][treatment]
            diff = None if last_five["rate"] is None else float(last_five["rate"]) - original
            reputations = final_reputation_scores(run_id, role)
            all_agents = sorted(set(behavior_by_agent) | set(reputations))
            corr, corr_n = pearson([behavior_by_agent.get(agent) for agent in all_agents], [reputations.get(agent) for agent in all_agents])
            net = network_stats(run_id)
            gossip = gossip_stats(run_id)

            summary["scenarios"][scenario][treatment] = {
                "run_id": run_id,
                "data_source": data_source,
                "last_five": last_five,
                "original_table_1_rate": original,
                "difference_vs_original": diff,
                "behavior_reputation_pearson": corr,
                "behavior_reputation_n": corr_n,
                "mean_reputation": mean(reputations.values()) if reputations else None,
                "network": net,
                "gossip": gossip,
            }

            comparison_rows.append({
                "scenario": scenario,
                "treatment": treatment,
                "run_id": run_id,
                "data_source": data_source,
                "original_table_1_rate": original,
                "reproduction_last5_rate": last_five["rate"],
                "difference": diff,
                "successes": last_five["successes"],
                "total": last_five["total"],
                "ci_low": last_five["ci_low"],
                "ci_high": last_five["ci_high"],
                "last5_steps": ";".join(map(str, last_five["steps"])),
            })

            secondary_rows.append({
                "scenario": scenario,
                "treatment": treatment,
                "run_id": run_id,
                "mean_reputation": mean(reputations.values()) if reputations else "",
                "behavior_reputation_pearson": corr if corr is not None else "",
                "behavior_reputation_n": corr_n,
                "directed_edges": net["directed_edges"],
                "density": net["density"],
                "isolated_nodes": net["isolated_nodes"],
                "complain_buffer_entries": gossip["complain_buffer_entries"],
                "persisted_gossip_entries": gossip["persisted_gossip_entries"],
                "positive_proxy_entries": gossip["positive_proxy_entries"],
                "negative_proxy_entries": gossip["negative_proxy_entries"],
            })

            for row in rows:
                trend_rows.append({
                    "scenario": scenario,
                    "treatment": treatment,
                    "run_id": run_id,
                    "data_source": data_source,
                    "step": row["step"],
                    "rate": row["rate"],
                    "successes": row["successes"],
                    "total": row["total"],
                })

    write_csv(OUT_DIR / "final_rate_comparison.csv", comparison_rows)
    gap_rows = compute_gap_tests(comparison_rows)
    for row in gap_rows:
        summary["scenarios"][str(row["scenario"])]["treatment_gap_test"] = {
            "rate_difference": row["rate_difference"],
            "z_score": row["z_score"],
            "p_value": row["p_value"],
        }
    write_csv(OUT_DIR / "treatment_gap_tests.csv", gap_rows)
    write_csv(OUT_DIR / "secondary_metrics.csv", secondary_rows)
    write_csv(OUT_DIR / "rate_trends.csv", trend_rows)
    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_trends(trend_rows)
    return summary


def compute_gap_tests(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_scenario: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for row in rows:
        by_scenario[str(row["scenario"])][str(row["treatment"])] = row
    gap_rows = []
    for scenario, treatments in by_scenario.items():
        with_row = treatments.get("with_repunet")
        without_row = treatments.get("without_repunet")
        if not with_row or not without_row:
            continue
        rate_difference, z_score, p_value = two_proportion_ztest(
            int(with_row["successes"]),
            int(with_row["total"]),
            int(without_row["successes"]),
            int(without_row["total"]),
        )
        gap_rows.append({
            "scenario": scenario,
            "with_successes": with_row["successes"],
            "with_total": with_row["total"],
            "without_successes": without_row["successes"],
            "without_total": without_row["total"],
            "rate_difference": rate_difference,
            "z_score": z_score,
            "p_value": p_value,
        })
    return gap_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trends(rows: list[dict[str, object]]) -> None:
    scenarios = list(RUNS.keys())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    colors = {"with_repunet": "#2f6f4e", "without_repunet": "#9f3f3f"}
    labels = {"with_repunet": "With RepuNet", "without_repunet": "Without RepuNet"}
    for ax, scenario in zip(axes, scenarios):
        for treatment in ("with_repunet", "without_repunet"):
            items = [row for row in rows if row["scenario"] == scenario and row["treatment"] == treatment]
            ax.plot([row["step"] for row in items], [row["rate"] for row in items], color=colors[treatment], label=labels[treatment], linewidth=1.8)
        ax.set_title(scenario, fontsize=9)
        ax.set_xlabel("Step", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Rate", fontsize=8)
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rate_trends.png", dpi=240)
    plt.close(fig)

    for scenario in scenarios:
        fig, ax = plt.subplots(figsize=(3.35, 2.35))
        for treatment in ("with_repunet", "without_repunet"):
            items = [row for row in rows if row["scenario"] == scenario and row["treatment"] == treatment]
            ax.plot([row["step"] for row in items], [row["rate"] for row in items], color=colors[treatment], label=labels[treatment], linewidth=1.8)
        ax.set_title(scenario, fontsize=8.5)
        ax.set_xlabel("Step", fontsize=8)
        ax.set_ylabel("Rate", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, loc="best")
        fig.tight_layout()
        safe_name = scenario.lower().replace("'", "").replace(" ", "_")
        fig.savefig(OUT_DIR / f"rate_trend_{safe_name}.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    result = analyze()
    print(json.dumps(result, indent=2, ensure_ascii=False))
