from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

STATUSES = {"PASS", "REVIEW", "FAIL", "ERROR"}


class SummaryError(ValueError):
    pass


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SummaryError(f"{label}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise SummaryError(f"{label}: expected a finite non-negative number")
    return value


def _validate_summary(summary: dict[str, Any], label: str) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    if not isinstance(summary, dict):
        raise SummaryError(f"{label}: summary root must be a JSON object")
    if summary.get("schema_version") != 1:
        raise SummaryError(f"{label}: unsupported or missing schema_version")
    if not isinstance(summary.get("version"), str) or not summary["version"].strip():
        raise SummaryError(f"{label}: missing version name")
    task_ids = summary.get("task_ids")
    if not isinstance(task_ids, list) or not task_ids or any(not isinstance(x, str) or not x for x in task_ids):
        raise SummaryError(f"{label}: task_ids must be a non-empty list of strings")
    if len(task_ids) != len(set(task_ids)):
        raise SummaryError(f"{label}: task_ids contain duplicates")
    if summary.get("split") != "holdout":
        raise SummaryError(f"{label}: regression gate requires the holdout split")
    if len(task_ids) != 30:
        raise SummaryError(f"{label}: holdout summary must contain exactly 30 tasks")
    if summary.get("runs_per_task") != 3:
        raise SummaryError(f"{label}: runs_per_task must be exactly 3")
    for field in ("suite", "benchmark_version", "task_split_sha256"):
        if not isinstance(summary.get(field), str) or not summary[field]:
            raise SummaryError(f"{label}: missing {field}")
    manifest = summary.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("system_fingerprint"), str) or not manifest["system_fingerprint"]:
        raise SummaryError(f"{label}: manifest.system_fingerprint is required")

    task_results = summary.get("results")
    if not isinstance(task_results, dict) or not task_results:
        raise SummaryError(f"{label}: results must be a non-empty task-to-runs object")
    if set(task_results) != set(task_ids):
        raise SummaryError(f"{label}: results task IDs do not match task_ids")

    validated: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        runs = task_results[task_id]
        if not isinstance(runs, list) or len(runs) != 3:
            raise SummaryError(f"{label}: {task_id} must have exactly three runs")
        run_indexes = set()
        validated_runs = []
        for index, row in enumerate(runs, 1):
            if not isinstance(row, dict) or not isinstance(row.get("success"), bool):
                raise SummaryError(f"{label}: {task_id} run {index} has no boolean success")
            run_index = row.get("run", index)
            if isinstance(run_index, bool) or not isinstance(run_index, int) or run_index < 1:
                raise SummaryError(f"{label}: {task_id} run {index} has invalid run number")
            if run_index in run_indexes:
                raise SummaryError(f"{label}: {task_id} has duplicate run numbers")
            run_indexes.add(run_index)
            # These are required even on failed episodes. The evaluator writes
            # zero token counts and the measured wall time for early failures.
            _number(row.get("input_tokens"), f"{label}.{task_id}.run{index}.input_tokens")
            _number(row.get("output_tokens"), f"{label}.{task_id}.run{index}.output_tokens")
            _number(row.get("duration_s"), f"{label}.{task_id}.run{index}.duration_s")
            for optional_metric in ("model_calls", "tool_calls", "tool_errors", "limit_triggers", "context_fill_ratio"):
                if optional_metric in row and row[optional_metric] is not None:
                    _number(row[optional_metric], f"{label}.{task_id}.run{index}.{optional_metric}")
            if row.get("trace_path") is not None and not isinstance(row["trace_path"], str):
                raise SummaryError(f"{label}: {task_id} run {index} trace_path must be a string or null")
            if row.get("trace_id") is not None and not isinstance(row["trace_id"], str):
                raise SummaryError(f"{label}: {task_id} run {index} trace_id must be a string or null")
            validated_runs.append(row)
        if run_indexes != {1, 2, 3}:
            raise SummaryError(f"{label}: {task_id} run numbers must be 1, 2, 3")
        validated[task_id] = sorted(validated_runs, key=lambda x: x.get("run", 1))
    return task_ids, validated


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _growth(base: float | None, candidate: float | None) -> float | None:
    if base is None or candidate is None:
        return None
    if base == 0:
        return 0.0 if candidate == 0 else math.inf
    return (candidate - base) / base


def _metrics(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    rows = [row for task_runs in results.values() for row in task_runs]
    total = len(rows)
    successes = sum(1 for row in rows if row["success"])
    total_tokens = [
        float(row["input_tokens"]) + float(row["output_tokens"])
        for row in rows
    ]
    durations = [float(row["duration_s"]) for row in rows]
    sorted_durations = sorted(durations)
    p95_duration = sorted_durations[max(0, math.ceil(0.95 * len(sorted_durations)) - 1)] if sorted_durations else None
    tool_calls = sum(int(row.get("tool_calls", 0)) for row in rows)
    tool_errors = sum(int(row.get("tool_errors", 0)) for row in rows)
    context_fill = [float(row.get("context_fill_ratio", 0.0)) for row in rows]
    limit_triggers = sum(int(row.get("limit_triggers", 0)) for row in rows)
    failure_reasons: dict[str, int] = {}
    for row in rows:
        if not row["success"]:
            reason = str(row.get("failure_reason") or "unclassified")
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else None,
        "median_total_tokens": _median(total_tokens),
        "median_duration_s": _median(durations),
        "median_model_calls": _median([float(row.get("model_calls", 0)) for row in rows]),
        "median_tool_calls": _median([float(row.get("tool_calls", 0)) for row in rows]),
        "p95_duration_s": p95_duration,
        "tool_error_rate": tool_errors / tool_calls if tool_calls else 0.0,
        "failed_episodes": total - successes,
        "failure_reasons": failure_reasons,
        "limit_triggers": limit_triggers,
        "median_context_fill_ratio": _median(context_fill),
        "max_context_fill_ratio": max(context_fill, default=0.0),
    }



def _operation_spans(trace_path: str | None) -> list[dict[str, Any]] | None:
    """Load the model/tool sequence from a locally persisted episode trace."""
    if not isinstance(trace_path, (str, Path)) or not trace_path:
        return None
    path = Path(trace_path)
    if not path.is_file():
        return None
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(trace, dict) or "events" not in trace:
        return None
    events = trace.get("events")
    if not isinstance(events, list):
        return None
    operations: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind not in {"model_call", "model_call_error", "model_call_rejected", "tool_call"}:
            continue
        if kind == "tool_call":
            result = event.get("result")
            result_text = str(result) if result is not None else ""
            operation = {
                "type": kind,
                "name": event.get("tool"),
                "arguments": event.get("arguments"),
                "result_chars": event.get("result_chars"),
                "returned_chars": event.get("returned_chars"),
                "result_sha256": hashlib.sha256(result_text.encode("utf-8")).hexdigest(),
                "result_preview": result_text[:240],
                "error": event.get("error"),
                "truncated": event.get("truncated", False),
            }
        else:
            operation = {
                "type": kind,
                "name": event.get("kind", "model"),
                "model": event.get("model"),
                "tool_names": event.get("tool_names", []),
                "tool_calls": event.get("tool_calls", []),
                "request_sha256": hashlib.sha256(
                    json.dumps(event.get("input_messages", []), ensure_ascii=False,
                               sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
                "response_preview": str(event.get("response_text") or "")[:240],
                "error": event.get("error"),
            }
        operations.append(operation)
    return operations


def _first_trace_divergence(base_path: str | None, candidate_path: str | None) -> dict[str, Any]:
    base_ops = _operation_spans(base_path)
    candidate_ops = _operation_spans(candidate_path)
    if base_ops is None or candidate_ops is None:
        return {
            "available": False,
            "reason": "Локальный JSON-трейс отсутствует; используйте ссылки на MLflow/артефакты.",
        }
    for index in range(max(len(base_ops), len(candidate_ops))):
        base_op = base_ops[index] if index < len(base_ops) else None
        candidate_op = candidate_ops[index] if index < len(candidate_ops) else None
        if base_op != candidate_op:
            if base_op is None:
                reason = "В candidate появился дополнительный вызов."
            elif candidate_op is None:
                reason = "В candidate отсутствует вызов, присутствовавший в base."
            else:
                reason = "Отличается тип операции, инструмент, аргументы, результат или ответ модели."
            return {
                "available": True,
                "index": index + 1,
                "reason": reason,
                "base_span": base_op,
                "candidate_span": candidate_op,
            }
    return {"available": True, "index": None, "reason": "Последовательности LLM/TOOL-вызовов совпадают."}

def compare_summaries(base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare accepted base and candidate summaries according to the LR7 gate."""
    try:
        base_ids, base_results = _validate_summary(base, "base")
        candidate_ids, candidate_results = _validate_summary(candidate, "candidate")
        if base_ids != candidate_ids:
            raise SummaryError("base and candidate task lists differ or have a different order")
        for field in ("split", "suite", "benchmark_version", "task_split_sha256"):
            if base.get(field) != candidate.get(field):
                raise SummaryError(f"base and candidate {field} differ")
        base_runtime = (base.get("manifest") or {}).get("runtime") or {}
        candidate_runtime = (candidate.get("manifest") or {}).get("runtime") or {}
        base_agentdojo = base_runtime.get("agentdojo_package_version") or (base_runtime.get("packages") or {}).get("agentdojo")
        candidate_agentdojo = candidate_runtime.get("agentdojo_package_version") or (candidate_runtime.get("packages") or {}).get("agentdojo")
        if base_agentdojo is not None and candidate_agentdojo is not None and base_agentdojo != candidate_agentdojo:
            raise SummaryError("base and candidate AgentDojo package versions differ")
    except (SummaryError, TypeError) as exc:
        return {
            "status": "ERROR",
            "reasons": [str(exc)],
            "lost_tasks": [],
            "newly_solved_tasks": [],
            "protected_tasks": [],
            "base_metrics": None,
            "candidate_metrics": None,
        }

    protected = [task_id for task_id in base_ids if all(x["success"] for x in base_results[task_id])]
    lost = [
        task_id for task_id in protected
        if sum(1 for row in candidate_results[task_id] if row["success"]) < 2
    ]
    newly_solved = [
        task_id for task_id in base_ids
        if sum(1 for row in base_results[task_id] if row["success"]) < 2
        and sum(1 for row in candidate_results[task_id] if row["success"]) >= 2
    ]

    base_metrics = _metrics(base_results)
    candidate_metrics = _metrics(candidate_results)
    per_task_cost = []
    for task_id in base_ids:
        base_cost = _median([
            float(row["input_tokens"]) + float(row["output_tokens"])
            for row in base_results[task_id]
        ])
        candidate_cost = _median([
            float(row["input_tokens"]) + float(row["output_tokens"])
            for row in candidate_results[task_id]
        ])
        growth = _growth(base_cost, candidate_cost)
        per_task_cost.append({
            "task_id": task_id,
            "base_median_tokens": base_cost,
            "candidate_median_tokens": candidate_cost,
            "growth": "infinite" if growth is not None and math.isinf(growth) else growth,
            "growth_sort": math.inf if growth is not None and math.isinf(growth) else (growth or 0.0),
        })
    highest_cost_growth_task = max(per_task_cost, key=lambda row: row["growth_sort"], default=None)
    if highest_cost_growth_task is not None:
        highest_cost_growth_task = {key: value for key, value in highest_cost_growth_task.items() if key != "growth_sort"}
    reasons: list[str] = []
    failures: list[str] = []
    reviews: list[str] = []

    offline_status = (candidate.get("offline_tests") or {}).get("status")
    if offline_status in {"failed", "failure", "error"}:
        failures.append("Тесты без модели не прошли.")
    if lost:
        failures.append(f"Потеряны защищаемые задачи: {', '.join(lost)}.")

    unprotected = [task_id for task_id in base_ids if task_id not in set(protected)]
    base_other_successes = sum(
        sum(1 for row in base_results[t] if row["success"]) / 3 for t in unprotected
    )
    candidate_other_successes = sum(
        sum(1 for row in candidate_results[t] if row["success"]) / 3 for t in unprotected
    )
    other_drop = base_other_successes - candidate_other_successes
    if not lost and other_drop >= 1.0 - 1e-12:
        reviews.append(
            "Среднее число успешных задач вне защищаемого набора снизилось "
            f"на {other_drop:.2f} задачи (порог: 1.00)."
        )

    cost_growth = _growth(base_metrics["median_total_tokens"], candidate_metrics["median_total_tokens"])
    time_growth = _growth(base_metrics["median_duration_s"], candidate_metrics["median_duration_s"])
    cost_exceeded = cost_growth is not None and (math.isinf(cost_growth) or cost_growth > 0.25)
    time_exceeded = time_growth is not None and (math.isinf(time_growth) or time_growth > 0.25)
    if cost_exceeded:
        label = "более чем на 25%" if math.isinf(cost_growth) else f"на {cost_growth * 100:.1f}%"
        reviews.append(f"Медиана суммарных токенов выросла {label} (порог: 25%).")
    if time_exceeded:
        label = "более чем на 25%" if math.isinf(time_growth) else f"на {time_growth * 100:.1f}%"
        reviews.append(f"Медиана времени эпизода выросла {label} (порог: 25%).")
    if len(protected) < 5:
        reviews.append(
            f"Защищаемых задач только {len(protected)}; гейт защищает слишком мало задач (нужно не менее 5)."
        )

    if failures:
        status = "FAIL"
        reasons = failures + reviews
    elif reviews:
        status = "REVIEW"
        reasons = reviews
    else:
        status = "PASS"
        reasons = ["Защищаемые задачи сохранены; пороги затрат и времени не превышены."]

    def trace_rows(task_id: str) -> dict[str, list[dict[str, Any]]]:
        return {
            "base": [
                {"run": row.get("run"), "trace_id": row.get("trace_id"), "trace_path": row.get("trace_path")}
                for row in base_results[task_id]
            ],
            "candidate": [
                {"run": row.get("run"), "trace_id": row.get("trace_id"), "trace_path": row.get("trace_path")}
                for row in candidate_results[task_id]
            ],
        }

    return {
        "status": status,
        "reasons": reasons,
        "lost_tasks": [{"task_id": task_id, "traces": trace_rows(task_id)} for task_id in lost],
        "first_divergences": [
            {
                "task_id": task_id,
                "runs": [
                    {
                        "run": run_index,
                        **_first_trace_divergence(
                            base_results[task_id][run_index - 1].get("trace_path"),
                            candidate_results[task_id][run_index - 1].get("trace_path"),
                        ),
                    }
                    for run_index in (1, 2, 3)
                ],
            }
            for task_id in lost
        ],
        "newly_solved_tasks": [
            {"task_id": task_id, "traces": trace_rows(task_id)} for task_id in newly_solved
        ],
        "protected_tasks": protected,
        "unprotected_tasks": unprotected,
        "other_tasks_expected_success_drop": other_drop,
        "cost_growth": "infinite" if cost_growth is not None and math.isinf(cost_growth) else cost_growth,
        "time_growth": "infinite" if time_growth is not None and math.isinf(time_growth) else time_growth,
        "highest_cost_growth_task": highest_cost_growth_task,
        "base_metrics": base_metrics,
        "candidate_metrics": candidate_metrics,
        "base_version": base.get("version"),
        "candidate_version": candidate.get("version"),
        "base_manifest": base.get("manifest"),
        "candidate_manifest": candidate.get("manifest"),
    }


def _manifest_lines(label: str, manifest: dict[str, Any] | None) -> list[str]:
    if not manifest:
        return [f"- **{label}:** отсутствует"]
    model = manifest.get("model") or {}
    return [
        f"- **{label}:** `{manifest.get('version', 'unknown')}`",
        f"  - Commit: `{manifest.get('commit')}`",
        f"  - Fingerprint: `{manifest.get('system_fingerprint')}`",
        f"  - Model: `{model.get('name')}` / revision `{model.get('revision')}`",
        f"  - SHA-256 system prompt: `{(manifest.get('prompts_sha256') or {}).get('system')}`",
        f"  - SHA-256 tool descriptions: `{manifest.get('tool_descriptions_sha256')}`",
        f"  - SHA-256 config: `{manifest.get('config_sha256')}`",
        f"  - SHA-256 source bundle: `{manifest.get('source_bundle_sha256')}`",
    ]


def render_markdown_report(
    result: dict[str, Any],
    base: dict[str, Any],
    candidate: dict[str, Any],
    report_dir: str | Path | None = None,
) -> str:
    lines = [
        "# LR7 Regression Gate Dashboard",
        "",
        f"**Status: {result.get('status', 'ERROR')}**",
        "",
        "## Причина решения",
    ]
    for reason in result.get("reasons", []):
        lines.append(f"- {reason}")
    lines.extend(["", "## Версии и манифесты"])
    lines.extend(_manifest_lines("Base", base.get("manifest")))
    lines.extend(_manifest_lines("Candidate", candidate.get("manifest")))

    bm = result.get("base_metrics") or {}
    cm = result.get("candidate_metrics") or {}
    lines.extend([
        "",
        "## Сравнение метрик",
        "",
        "| Метрика | Base | Candidate |",
        "|---|---:|---:|",
        f"| Успешные эпизоды | {bm.get('successes', 'n/a')} / {bm.get('episodes', 'n/a')} | {cm.get('successes', 'n/a')} / {cm.get('episodes', 'n/a')} |",
        f"| Успешность | {_fmt_pct(bm.get('success_rate'))} | {_fmt_pct(cm.get('success_rate'))} |",
        f"| Медиана суммарных токенов | {_fmt(bm.get('median_total_tokens'))} | {_fmt(cm.get('median_total_tokens'))} |",
        f"| Медиана времени эпизода, с | {_fmt(bm.get('median_duration_s'))} | {_fmt(cm.get('median_duration_s'))} |",
        f"| Медиана вызовов модели | {_fmt(bm.get('median_model_calls'))} | {_fmt(cm.get('median_model_calls'))} |",
        f"| Медиана вызовов инструментов | {_fmt(bm.get('median_tool_calls'))} | {_fmt(cm.get('median_tool_calls'))} |",
        f"| P95 времени эпизода, с | {_fmt(bm.get('p95_duration_s'))} | {_fmt(cm.get('p95_duration_s'))} |",
        f"| Доля ошибок инструментов | {_fmt_pct(bm.get('tool_error_rate'))} | {_fmt_pct(cm.get('tool_error_rate'))} |",
        f"| Срабатывания лимитов, всего | {_fmt(bm.get('limit_triggers', 0))} | {_fmt(cm.get('limit_triggers', 0))} |",
        f"| Медиана заполнения контекста | {_fmt_pct(bm.get('median_context_fill_ratio'))} | {_fmt_pct(cm.get('median_context_fill_ratio'))} |",
        f"| Защищаемые задачи | {len(result.get('protected_tasks', []))} | — |",
        "",
        "## Потерянные защищаемые задачи",
    ])
    lines.extend(_trace_table(result.get("lost_tasks", []), report_dir=report_dir))
    lines.extend(["", "## Новые решённые задачи"])
    lines.extend(_trace_table(result.get("newly_solved_tasks", []), report_dir=report_dir))
    lines.extend(["", "## Наибольший рост затрат по задаче"])
    highest = result.get("highest_cost_growth_task")
    if highest:
        growth = highest.get("growth")
        growth_text = "∞" if growth == "infinite" else _fmt_pct(growth) if growth is not None else "n/a"
        lines.append(
            f"- `{highest['task_id']}`: base median **{_fmt(highest.get('base_median_tokens'))}** tokens, "
            f"candidate median **{_fmt(highest.get('candidate_median_tokens'))}** tokens; рост **{growth_text}**."
        )
    else:
        lines.append("_Недостаточно данных._")
    lines.extend(["", "## Первое расхождение в потерянных задачах"])
    divergences = result.get("first_divergences", [])
    if not divergences:
        lines.append("_Потерянных защищаемых задач нет или локальные трейс-сравнения неприменимы._")
    else:
        for task in divergences:
            lines.append(f"### `{task['task_id']}`")
            for run in task.get("runs", []):
                lines.append(f"- **Run {run.get('run')}:** {run.get('reason')}")
                if run.get("available") and run.get("index") is not None:
                    lines.append(f"  - Первый отличающийся вызов: span #{run['index']}.")
                    lines.append(f"  - Base: `{_span_label(run.get('base_span'))}`")
                    lines.append(f"  - Candidate: `{_span_label(run.get('candidate_span'))}`")
    lines.extend([
        "",
        "## Наблюдаемость",
        "",
        "Для потерянных задач сравните JSON-трейсы base и candidate по порядку спанов. "
        "Первое расхождение — первый вызов модели или инструмента, где отличаются операция, аргументы, "
        "результат либо ответ модели. Статус спана сам по себе не доказывает успешность задачи: "
        "проверка utility остаётся отдельной оценкой.",
        "",
        "## Правило",
        "",
        "- Любая потеря защищаемой задачи: `FAIL`.",
        "- Тесты без модели, завершившиеся ошибкой: `FAIL`.",
        "- Падение ожидаемого числа успехов на остальных задачах минимум на одну задачу, "
        "рост медианы суммарных токенов или времени более чем на 25%, либо менее пяти защищаемых задач: `REVIEW`.",
        "- Иначе: `PASS`. Ошибка входных сводок или несовпадение набора задач/стенда: `ERROR`.",
        "",
    ])
    return "\n".join(lines)


def _span_label(span: dict[str, Any] | None) -> str:
    if span is None:
        return "<вызов отсутствует>"
    kind = span.get("type")
    name = span.get("name")
    if kind == "tool_call":
        args = json.dumps(span.get("arguments"), ensure_ascii=False, sort_keys=True)[:180]
        return f"TOOL {name} args={args} result_chars={span.get('result_chars')}"
    response = str(span.get("response_preview") or "").replace("\n", " ")[:120]
    return f"LLM {name} model={span.get('model')} response={response!r}"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return f"{value:.3f}" if isinstance(value, (int, float)) else str(value)


def _fmt_pct(value: Any) -> str:
    return "n/a" if value is None else f"{100 * float(value):.1f}%"


def _trace_table(items: list[dict[str, Any]], report_dir: str | Path | None = None) -> list[str]:
    if not items:
        return ["_Нет._"]
    import os

    base_dir = Path(report_dir or Path.cwd())
    lines = ["", "| Задача | Base traces | Candidate traces |", "|---|---|---|"]
    for item in items:
        def links(side: str) -> str:
            out = []
            for row in item["traces"].get(side, []):
                trace_path = row.get("trace_path")
                trace_id = row.get("trace_id")
                if trace_path:
                    relative = os.path.relpath(Path(trace_path), base_dir).replace(os.sep, "/")
                    label = f"run {row.get('run')}"
                    if trace_id:
                        label += f" (MLflow `{trace_id}`)"
                    out.append(f"[{label}]({relative})")
                elif trace_id:
                    out.append(f"run {row.get('run')}: MLflow trace `{trace_id}`")
                else:
                    out.append(f"run {row.get('run')}: trace отсутствует")
            return "<br>".join(out)
        lines.append(f"| `{item['task_id']}` | {links('base')} | {links('candidate')} |")
    return lines


def load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
