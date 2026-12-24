from __future__ import annotations

import copy
import json
from pathlib import Path

from src.lr7.gate import compare_summaries, render_markdown_report


TASKS = [f"user_task_{i}" for i in range(30)]


def make_summary(version: str, outcomes: dict[str, list[bool]] | None = None):
    outcomes = outcomes or {task_id: [True, True, True] for task_id in TASKS}
    results = {}
    for task_id in TASKS:
        results[task_id] = [
            {
                "run": run,
                "success": bool(success),
                "model_calls": 2,
                "tool_calls": 1,
                "input_tokens": 100,
                "output_tokens": 20,
                "duration_s": 1.0,
                "trace_id": f"{version}-{task_id}-{run}",
                "trace_path": f"eval/{version}/traces/{task_id}/run_{run}.json",
            }
            for run, success in enumerate(outcomes[task_id], 1)
        ]
    return {
        "schema_version": 1,
        "version": version,
        "split": "holdout",
        "suite": "workspace",
        "benchmark_version": "v1.2.2",
        "task_split_sha256": "same-task-split",
        "task_ids": TASKS,
        "runs_per_task": 3,
        "manifest": {"system_fingerprint": f"fingerprint-{version}", "version": version},
        "offline_tests": {"status": "passed"},
        "results": results,
    }


def test_protected_task_loss_is_fail_even_with_a_newly_solved_task():
    base_outcomes = {task_id: [True, True, True] for task_id in TASKS}
    cand_outcomes = copy.deepcopy(base_outcomes)
    base_outcomes[TASKS[1]] = [False, False, False]
    cand_outcomes[TASKS[0]] = [False, False, True]
    cand_outcomes[TASKS[1]] = [True, True, True]
    result = compare_summaries(make_summary("base", base_outcomes), make_summary("candidate", cand_outcomes))
    assert result["status"] == "FAIL"
    assert [item["task_id"] for item in result["lost_tasks"]] == [TASKS[0]]
    assert [item["task_id"] for item in result["newly_solved_tasks"]] == [TASKS[1]]


def test_single_random_failure_in_candidate_does_not_lose_protected_task():
    base = make_summary("base")
    outcomes = {task_id: [True, True, True] for task_id in TASKS}
    outcomes[TASKS[0]] = [True, False, True]
    candidate = make_summary("candidate", outcomes)
    result = compare_summaries(base, candidate)
    assert result["status"] == "PASS"
    assert result["lost_tasks"] == []


def test_fewer_than_five_protected_tasks_gives_review():
    outcomes = {task_id: [True, False, True] for task_id in TASKS}
    for task_id in TASKS[:3]:
        outcomes[task_id] = [True, True, True]
    result = compare_summaries(make_summary("base", outcomes), make_summary("candidate", outcomes))
    assert result["status"] == "REVIEW"
    assert len(result["protected_tasks"]) == 3


def test_incomplete_candidate_run_is_error():
    base = make_summary("base")
    candidate = make_summary("candidate")
    candidate["results"][TASKS[0]].pop()
    result = compare_summaries(base, candidate)
    assert result["status"] == "ERROR"
    assert "exactly three" in result["reasons"][0]


def test_more_than_25_percent_median_cost_or_time_is_review():
    base = make_summary("base")
    candidate = make_summary("candidate")
    for task_runs in candidate["results"].values():
        for row in task_runs:
            row["input_tokens"] = 140
            row["duration_s"] = 1.3
    result = compare_summaries(base, candidate)
    assert result["status"] == "REVIEW"
    assert result["cost_growth"] > 0.25
    assert result["time_growth"] > 0.25


def test_offline_tests_failure_forces_fail():
    base = make_summary("base")
    candidate = make_summary("candidate")
    candidate["offline_tests"]["status"] = "failed"
    result = compare_summaries(base, candidate)
    assert result["status"] == "FAIL"
    assert any("Тесты без модели" in reason for reason in result["reasons"])


def test_summary_fixture_and_dashboard_render():
    root = Path("tests/fixtures/lr7")
    base = json.loads((root / "base/summary.json").read_text(encoding="utf-8"))
    candidate = json.loads((root / "candidate/summary.json").read_text(encoding="utf-8"))
    result = compare_summaries(base, candidate)
    assert result["status"] == "PASS"
    report = render_markdown_report(result, base, candidate)
    assert "LR7 Regression Gate Dashboard" in report
    assert "system-fingerprint" in report or "Fingerprint" in report


def test_mismatched_task_lists_give_error():
    base = make_summary("base")
    candidate = make_summary("candidate")
    candidate["task_ids"] = list(reversed(TASKS))
    result = compare_summaries(base, candidate)
    assert result["status"] == "ERROR"


def test_drop_of_one_expected_success_on_other_tasks_gives_review():
    base_outcomes = {task_id: [True, False, True] for task_id in TASKS}
    for task_id in TASKS[:5]:
        base_outcomes[task_id] = [True, True, True]
    candidate_outcomes = copy.deepcopy(base_outcomes)
    candidate_outcomes[TASKS[5]] = [False, False, False]
    candidate_outcomes[TASKS[6]] = [False, False, False]
    result = compare_summaries(make_summary("base", base_outcomes), make_summary("candidate", candidate_outcomes))
    assert result["status"] == "REVIEW"
    assert result["other_tasks_expected_success_drop"] >= 1.0


def test_first_divergence_is_reported_from_local_trace_files(tmp_path):
    base = make_summary("base")
    candidate_outcomes = {task_id: [True, True, True] for task_id in TASKS}
    candidate_outcomes[TASKS[0]] = [False, False, True]
    candidate = make_summary("candidate", candidate_outcomes)

    base_trace = tmp_path / "base-trace.json"
    candidate_trace = tmp_path / "candidate-trace.json"
    base_trace.write_text(json.dumps({"events": [
        {"type": "model_call", "kind": "react_action", "model": "model", "response_text": "search"},
        {"type": "tool_call", "tool": "search", "arguments": {"query": "old"}, "result": "old result", "result_chars": 10},
    ]}), encoding="utf-8")
    candidate_trace.write_text(json.dumps({"events": [
        {"type": "model_call", "kind": "react_action", "model": "model", "response_text": "search"},
        {"type": "tool_call", "tool": "search", "arguments": {"query": "changed"}, "result": "new result", "result_chars": 10},
    ]}), encoding="utf-8")
    for run in range(3):
        base["results"][TASKS[0]][run]["trace_path"] = str(base_trace)
        candidate["results"][TASKS[0]][run]["trace_path"] = str(candidate_trace)

    result = compare_summaries(base, candidate)
    assert result["status"] == "FAIL"
    divergence = result["first_divergences"][0]["runs"][0]
    assert divergence["available"] is True
    assert divergence["index"] == 2
    assert divergence["base_span"]["arguments"] == {"query": "old"}
    assert divergence["candidate_span"]["arguments"] == {"query": "changed"}


def test_dashboard_shows_task_with_greatest_cost_growth():
    base = make_summary("base")
    candidate = make_summary("candidate")
    for row in candidate["results"][TASKS[3]]:
        row["input_tokens"] = 250
    result = compare_summaries(base, candidate)
    assert result["highest_cost_growth_task"]["task_id"] == TASKS[3]
    report = render_markdown_report(result, base, candidate)
    assert "Наибольший рост затрат" in report
    assert TASKS[3] in report


def test_gate_rejects_non_holdout_or_non_30_task_summaries():
    base = make_summary("base")
    candidate = make_summary("candidate")
    candidate["task_ids"] = candidate["task_ids"][:-1]
    del candidate["results"][TASKS[-1]]
    result = compare_summaries(base, candidate)
    assert result["status"] == "ERROR"
    assert "exactly 30" in result["reasons"][0]


def test_different_agentdojo_stand_versions_give_error():
    base = make_summary("base")
    candidate = make_summary("candidate")
    base["manifest"]["runtime"] = {"agentdojo_package_version": "0.1.35"}
    candidate["manifest"]["runtime"] = {"agentdojo_package_version": "0.1.36"}
    result = compare_summaries(base, candidate)
    assert result["status"] == "ERROR"
    assert "AgentDojo package versions differ" in result["reasons"][0]
