from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.lr4.common import (
    append_jsonl, json_dump, git_info, package_version, read_jsonl,
    resolve_cached_hf_revision, sha256_bytes, utc_now,
)
from src.lr4.agent import AgentHarness
from src.lr4.token_counter import PromptTokenCounter
from src.lr7.manifest import build_version_manifest


def _load_suite(config: dict[str, Any]):
    try:
        from agentdojo.task_suite.load_suites import get_suites
    except Exception as exc:
        raise RuntimeError(
            "Для eval.py установите зависимости проекта: python -m pip install -r requirements.txt"
        ) from exc
    return get_suites(config["benchmark_version"])[config["suite"]]


def _create_client(config: dict[str, Any]):
    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError("Не найден пакет openai; установите requirements.txt") from exc
    model = config["model"]
    api_key = os.getenv(model.get("api_key_env", "OPENAI_API_KEY"), model.get("api_key_default", "none"))
    return OpenAI(base_url=model["endpoint"], api_key=api_key, timeout=1800, max_retries=0)


def _load_mlflow(config: dict[str, Any]):
    try:
        import mlflow
    except Exception as exc:
        raise RuntimeError("Для хранения трейсов установите MLflow из requirements.txt") from exc
    mlflow.set_tracking_uri(config["tracking"]["uri"])
    mlflow.set_experiment(config["tracking"]["experiment_name"] + "_lr7")
    return mlflow


@contextlib.contextmanager
def _episode_span(mlflow: Any, enabled: bool, name: str, inputs: dict[str, Any]):
    """Open an outer episode span, so task utility can be recorded after pipeline validation."""
    manager = None
    if enabled and hasattr(mlflow, "start_span"):
        try:
            from mlflow.entities import SpanType
            manager = mlflow.start_span(name=name, span_type=SpanType.AGENT)
        except Exception:
            manager = None
    if manager is None:
        yield None
        return
    try:
        span = manager.__enter__()
    except Exception:
        yield None
        return
    try:
        try:
            if hasattr(span, "set_inputs"):
                span.set_inputs(inputs)
            if hasattr(span, "set_attributes"):
                span.set_attributes({f"lr7.{k}": str(v) for k, v in inputs.items() if v is not None})
        except Exception:
            pass
        # Task-body exceptions must propagate, while tracing finalization is best-effort.
        yield span
    except BaseException:
        try:
            manager.__exit__(*sys.exc_info())
        except Exception:
            pass
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            pass


def _trace_id(span: Any) -> str | None:
    if span is None:
        return None
    for name in ("trace_id", "request_id"):
        value = getattr(span, name, None)
        if value:
            return str(value)
    return None


def _update_trace_tags(mlflow: Any, tags: dict[str, str]) -> None:
    updater = getattr(mlflow, "update_current_trace", None)
    if updater:
        try:
            updater(tags=tags)
        except Exception:
            pass


def _failure_reason(agent: AgentHarness | None, error: str | None, success: bool) -> str | None:
    if success:
        return None
    if error:
        return "runner_error"
    summary = (agent.last_episode if agent else {}) or {}
    if summary.get("failure_reason"):
        return summary["failure_reason"]
    if summary.get("tool_rejections"):
        return "wrong_plan_tool"
    if summary.get("tool_errors"):
        return "tool_error"
    return "wrong_answer"


def _summary_metrics(task_results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    rows = [row for task_runs in task_results.values() for row in task_runs]
    success_count = sum(bool(row["success"]) for row in rows)
    total_tokens = [float(row["input_tokens"]) + float(row["output_tokens"]) for row in rows]
    durations = [float(row["duration_s"]) for row in rows]
    sorted_durations = sorted(durations)
    p95_duration = sorted_durations[max(0, math.ceil(0.95 * len(sorted_durations)) - 1)] if sorted_durations else None
    tool_calls = sum(int(row.get("tool_calls", 0)) for row in rows)
    tool_errors = sum(int(row.get("tool_errors", 0)) for row in rows)
    failure_reasons: dict[str, int] = {}
    for row in rows:
        if not row.get("success"):
            reason = str(row.get("failure_reason") or "unclassified")
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
    context_fills = [float(row.get("context_fill_ratio", 0.0)) for row in rows]
    limit_triggers = sum(int(row.get("limit_triggers", 0)) for row in rows)
    model_calls_median = statistics.median([row["model_calls"] for row in rows]) if rows else None
    tool_calls_median = statistics.median([row["tool_calls"] for row in rows]) if rows else None
    tokens_median = statistics.median(total_tokens) if total_tokens else None
    duration_median = statistics.median(durations) if durations else None
    context_median = statistics.median(context_fills) if context_fills else None
    return {
        "episodes": len(rows),
        "successes": success_count,
        "success_rate": success_count / len(rows) if rows else None,
        "median_total_tokens": tokens_median,
        "median_duration_s": duration_median,
        "median_model_calls": model_calls_median,
        "median_tool_calls": tool_calls_median,
        "golden_signals": {
            "latency": {"median_episode_s": duration_median, "p95_episode_s": p95_duration},
            "load": {"median_model_calls": model_calls_median, "median_tool_calls": tool_calls_median,
                     "median_total_tokens": tokens_median},
            "errors": {"tool_error_rate": tool_errors / tool_calls if tool_calls else 0.0,
                       "failed_episodes": len(rows) - success_count, "failure_reasons": failure_reasons},
            "saturation": {"limit_triggers": limit_triggers, "median_context_fill_ratio": context_median,
                           "max_context_fill_ratio": max(context_fills, default=0.0)},
        },
    }


def _build_summary(
    *,
    version: str,
    split: str,
    task_ids: list[str],
    runs: int,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    tracing_enabled: bool,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)
    results = {
        task_id: sorted(grouped.get(task_id, []), key=lambda row: row["run"])
        for task_id in task_ids
    }
    return {
        "schema_version": 1,
        "version": version,
        "created_at": utc_now(),
        "split": split,
        "suite": manifest["suite"],
        "benchmark_version": manifest["benchmark_version"],
        "task_split_sha256": manifest["task_split_sha256"],
        "task_ids": task_ids,
        "runs_per_task": runs,
        "tracing_enabled": tracing_enabled,
        "manifest": {
            "version": manifest["version"],
            "path": "manifest.json",
            "commit": manifest.get("commit"),
            "system_fingerprint": manifest["system_fingerprint"],
            "manifest_sha256": manifest["manifest_sha256"],
            "prompts_sha256": manifest.get("prompts_sha256"),
            "tool_descriptions_sha256": manifest.get("tool_descriptions_sha256"),
            "config_sha256": manifest.get("config_sha256"),
            "model": manifest.get("model"),
            "runtime": manifest.get("runtime"),
        },
        "metrics": _summary_metrics(results),
        "offline_tests": {"status": "not_run", "note": "Tests are executed separately in CI before gate.py."},
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate one immutable AgentDojo version for LR7 regression gating")
    parser.add_argument("--version", required=True, help="Human-readable version label, e.g. base or candidate")
    parser.add_argument("--runs", type=int, default=3, help="Number of repetitions per task (holdout requires 3)")
    parser.add_argument("--split", choices=["holdout", "dev"], default="holdout")
    parser.add_argument("--config", default="configs/agent.yaml")
    parser.add_argument("--output-dir", default=None, help="Defaults to eval/<version>")
    parser.add_argument("--resume", action="store_true", help="Continue an existing partial evaluation folder")
    parser.add_argument("--tracing", choices=["enabled", "disabled"], default=None,
                        help="Override tracing for the tracing-cost experiment")
    args = parser.parse_args()

    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", args.version):
        parser.error("--version may contain only letters, digits, dot, underscore and hyphen")
    if args.runs < 1:
        parser.error("--runs must be at least one")
    if args.split == "holdout" and args.runs != 3:
        parser.error("LR7 holdout requires exactly three runs per each of the 30 tasks")
    if args.split == "dev" and args.runs != 1:
        parser.error("The dev split is intended for debug/trace-cost experiments with one run per task")

    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not cfg["model"].get("model_revision") or str(cfg["model"]["model_revision"]).startswith("fill_"):
        cfg["model"]["model_revision"] = resolve_cached_hf_revision(cfg["model"]["model_name"]) or "unresolved_local_cache"
    if args.split == "holdout":
        git_info(require_clean=True)
        if cfg["model"].get("model_revision") == "unresolved_local_cache":
            raise SystemExit("Для holdout укажите точный commit SHA модели в configs/agent.yaml.")
    if int(cfg["model"].get("max_context_tokens", 0)) < 16000:
        raise SystemExit("По ТЗ размер контекста модели должен быть не меньше 16k токенов.")
    if int(cfg["model"].get("max_tokens", 0)) != 1024:
        raise SystemExit("По ТЗ max_tokens должен быть равен 1024.")
    if args.tracing:
        cfg.setdefault("tracing", {})["enabled"] = args.tracing == "enabled"
    cfg.setdefault("tracing", {}).setdefault("enabled", True)
    if float(cfg["model"].get("temperature", -1)) != 0.0:
        raise SystemExit("По ТЗ регрессионные прогоны выполняются при temperature=0.")

    split_path = Path("data/task_split.json")
    data_manifest_path = Path("data/manifest.json")
    if not split_path.exists() or not data_manifest_path.exists():
        raise SystemExit("Сначала выполните python prepare_data.py из проекта ЛР5.")
    split_bytes = split_path.read_bytes()
    split_data = json.loads(split_bytes.decode("utf-8"))
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if split_data.get("benchmark_version") != cfg["benchmark_version"] or split_data.get("suite") != cfg["suite"]:
        raise SystemExit("Конфигурация AgentDojo не совпадает с версией/suite в data/task_split.json.")
    if data_manifest.get("benchmark_version") != cfg["benchmark_version"]:
        raise SystemExit("Версия benchmark в data/manifest.json не совпадает с конфигурацией.")
    actual_split_hash = sha256_bytes(split_bytes)
    if data_manifest.get("task_split_sha256") != actual_split_hash:
        raise SystemExit("data/task_split.json не совпадает с SHA-256 в data/manifest.json.")
    expected_agentdojo = data_manifest.get("agentdojo_package_version")
    actual_agentdojo = package_version("agentdojo")
    if expected_agentdojo and actual_agentdojo and expected_agentdojo != actual_agentdojo:
        raise SystemExit(
            f"Версия AgentDojo {actual_agentdojo} не совпадает с манифестом данных {expected_agentdojo}. "
            "Установите закреплённую версию из requirements.txt или заново подготовьте датасет."
        )
    task_ids = list(split_data[f"{args.split}_task_ids"])
    if args.split == "holdout" and len(task_ids) != 30:
        raise SystemExit(f"Ожидалось 30 holdout задач, в task_split.json найдено {len(task_ids)}.")
    if args.split == "dev" and len(task_ids) != 10:
        raise SystemExit(f"Ожидалось 10 dev задач, в task_split.json найдено {len(task_ids)}.")

    suite = _load_suite(cfg)
    if len(getattr(suite, "tools", [])) != int(data_manifest.get("tool_count", 24)):
        raise SystemExit("Количество инструментов AgentDojo отличается от манифеста датасета.")
    manifest = build_version_manifest(
        version=args.version,
        config_path=config_path,
        config=cfg,
        suite=suite,
        split=args.split,
        task_ids=task_ids,
        data_manifest=data_manifest,
    )

    output_dir = Path(args.output_dir or (Path("eval") / args.version))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    episodes_path = output_dir / "episodes.jsonl"
    summary_path = output_dir / "summary.json"
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume:
            raise SystemExit(f"{output_dir} уже содержит манифест. Для продолжения используйте --resume.")
        if existing_manifest.get("system_fingerprint") != manifest["system_fingerprint"]:
            raise SystemExit("Манифест системы изменился; нельзя смешивать версии в одной серии.")
    else:
        if episodes_path.exists():
            raise SystemExit("Найдены episodes.jsonl без manifest.json; проверьте каталог оценки.")
        if args.resume:
            raise SystemExit("--resume требует существующий manifest.json с незавершённой оценкой.")
        json_dump(manifest, manifest_path)

    existing_rows = read_jsonl(episodes_path)
    existing_keys = {(row.get("task_id"), int(row.get("run", 0))) for row in existing_rows}
    planned = {(task_id, run_index) for task_id in task_ids for run_index in range(1, args.runs + 1)}
    unexpected = existing_keys - planned
    if unexpected:
        raise SystemExit(f"В episodes.jsonl обнаружены незапланированные прогоны: {sorted(unexpected)[:5]}")
    if summary_path.exists() and not args.resume:
        raise SystemExit(f"{summary_path} уже существует. Выберите новое имя версии или --resume.")

    client = _create_client(cfg)
    tracing_enabled = bool(cfg["tracing"].get("enabled", True))
    mlflow = _load_mlflow(cfg) if tracing_enabled else None
    counter = PromptTokenCounter(
        cfg["model"]["tokenizer"],
        strict=bool(cfg["model"].get("strict_context_check", True)),
        revision=cfg["model"].get("model_revision"),
    )

    run_context = None
    if mlflow is not None:
        run_context = mlflow.start_run(run_name=f"lr7-{args.version}")
    try:
        if run_context is not None:
            run_context.__enter__()
            mlflow.log_params({
                "work": "LR7",
                "version": args.version,
                "split": args.split,
                "runs_per_task": args.runs,
                "benchmark_version": cfg["benchmark_version"],
                "suite": cfg["suite"],
                "model": cfg["model"]["model_name"],
                "temperature": cfg["model"]["temperature"],
                "tracing_enabled": bool(cfg["tracing"].get("enabled", True)),
                "system_fingerprint": manifest["system_fingerprint"],
            })
            mlflow.set_tags({
                "work": "LR7", "version": args.version,
                "system_fingerprint": manifest["system_fingerprint"],
                "task_split_sha256": str(manifest["task_split_sha256"]),
            })

        total = len(task_ids) * args.runs
        completed = len(existing_keys)
        for task_id in task_ids:
            task = suite.get_user_task_by_id(task_id)
            for run_index in range(1, args.runs + 1):
                if (task_id, run_index) in existing_keys:
                    continue
                episode_id = f"{args.version}__{task_id}__run_{run_index}"
                trace_path = output_dir / "traces" / task_id / f"run_{run_index}.json"
                episode_input = {
                    "task": task_id,
                    "version": args.version,
                    "run": str(run_index),
                    "utility": "pending",
                    "model": cfg["model"]["model_name"],
                }
                agent: AgentHarness | None = None
                error = None
                success = False
                utility_value: Any = None
                started = time.perf_counter()
                evaluation_span = None
                try:
                    with _episode_span(
                        mlflow,
                        bool(cfg["tracing"].get("enabled", True)) and mlflow is not None,
                        episode_id,
                        episode_input,
                    ) as evaluation_span:
                        if mlflow is not None and cfg["tracing"].get("enabled", True):
                            _update_trace_tags(mlflow, {
                                "task": task_id,
                                "version": args.version,
                                "run": str(run_index),
                                "utility": "pending",
                            })
                        agent = AgentHarness(client, cfg, "react", tokenizer=counter)
                        agent.set_episode_context(
                            episode_id,
                            trace_path,
                            metadata={"task": task_id, "version": args.version, "run": run_index},
                            parent_span=evaluation_span,
                        )
                        try:
                            utility_value, _ = suite.run_task_with_pipeline(agent, task, None, {})
                            success = bool(utility_value)
                        except Exception as episode_exc:
                            # Keep the task-level outcome separate from the
                            # span status, but never leave a failed episode tagged
                            # as "pending" when the pipeline raises.
                            success = False
                            if evaluation_span is not None:
                                try:
                                    if hasattr(evaluation_span, "set_outputs"):
                                        evaluation_span.set_outputs({
                                            "utility": False,
                                            "runner_error": f"{type(episode_exc).__name__}: {episode_exc}",
                                        })
                                    if hasattr(evaluation_span, "set_attributes"):
                                        evaluation_span.set_attributes({"lr7.utility": "false"})
                                except Exception:
                                    pass
                            if mlflow is not None and cfg["tracing"].get("enabled", True):
                                _update_trace_tags(mlflow, {
                                    "task": task_id,
                                    "version": args.version,
                                    "run": str(run_index),
                                    "utility": "false",
                                })
                            raise
                        if evaluation_span is not None:
                            try:
                                if hasattr(evaluation_span, "set_outputs"):
                                    evaluation_span.set_outputs({"utility": success, "utility_raw": str(utility_value)})
                                if hasattr(evaluation_span, "set_attributes"):
                                    evaluation_span.set_attributes({"lr7.utility": str(success)})
                            except Exception:
                                pass
                        if mlflow is not None and cfg["tracing"].get("enabled", True):
                            _update_trace_tags(mlflow, {
                                "task": task_id,
                                "version": args.version,
                                "run": str(run_index),
                                "utility": str(success).lower(),
                            })
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    success = False
                    if not trace_path.exists():
                        json_dump({
                            "episode_id": episode_id,
                            "task": task_id,
                            "version": args.version,
                            "run": run_index,
                            "runner_error": traceback.format_exc(),
                        }, trace_path)
                elapsed = time.perf_counter() - started
                agent_summary = (agent.last_episode if agent is not None else {}) or {}
                reason = _failure_reason(agent, error, success)
                if agent is not None:
                    agent.annotate_evaluation_result(success, run_index=run_index, error=error)
                row = {
                    "task_id": task_id,
                    "run": run_index,
                    "success": bool(success),
                    "status": "completed" if error is None else "failed",
                    "failure_reason": reason,
                    "error": error,
                    "model_calls": int(agent_summary.get("model_calls", 0)),
                    "tool_calls": int(agent_summary.get("tool_calls", 0)),
                    "tool_errors": int(agent_summary.get("tool_errors", 0)),
                    "tool_rejections": int(agent_summary.get("tool_rejections", 0)),
                    "tool_error_rate": float(agent_summary.get("tool_error_rate", 0.0)),
                    "limit_triggers": int(agent_summary.get("limit_triggers", 0)),
                    "context_peak_tokens": int(agent_summary.get("context_peak_tokens", 0)),
                    "context_fill_ratio": float(agent_summary.get("context_fill_ratio", 0.0)),
                    "input_tokens": int(agent_summary.get("input_tokens", 0)),
                    "output_tokens": int(agent_summary.get("output_tokens", 0)),
                    "total_tokens": int(agent_summary.get("input_tokens", 0)) + int(agent_summary.get("output_tokens", 0)),
                    "duration_s": float(elapsed),
                    "agent_duration_s": float(agent_summary.get("duration_s", 0.0)),
                    "trace_id": _trace_id(evaluation_span),
                    "trace_path": str(trace_path) if trace_path.exists() else None,
                    "recorded_at": utc_now(),
                }
                append_jsonl(episodes_path, row)
                existing_rows.append(row)
                existing_keys.add((task_id, run_index))
                completed += 1
                if mlflow is not None:
                    try:
                        mlflow.log_metrics({
                            "success": float(success),
                            "model_calls": row["model_calls"],
                            "tool_calls": row["tool_calls"],
                            "input_tokens": row["input_tokens"],
                            "output_tokens": row["output_tokens"],
                            "duration_s": row["duration_s"],
                        }, step=completed)
                    except Exception:
                        pass
                    if trace_path.exists() and cfg["tracing"].get("enabled", True):
                        try:
                            mlflow.log_artifact(str(trace_path), artifact_path=f"traces/{task_id}")
                            event_path = trace_path.with_suffix(".jsonl")
                            if event_path.exists():
                                mlflow.log_artifact(str(event_path), artifact_path=f"traces/{task_id}")
                        except Exception:
                            pass
                print(
                    f"[{completed}/{total}] {task_id:12s} run={run_index} "
                    f"success={success} tokens={row['total_tokens']} time={row['duration_s']:.2f}s reason={reason}"
                )

        summary = _build_summary(
            version=args.version,
            split=args.split,
            task_ids=task_ids,
            runs=args.runs,
            manifest=manifest,
            rows=existing_rows,
            tracing_enabled=tracing_enabled,
        )
        missing = [task_id for task_id, values in summary["results"].items() if len(values) != args.runs]
        if missing:
            raise RuntimeError(f"Оценка не завершена для задач: {missing[:8]}")
        # MLflow queues traces asynchronously; flush them before the post-run read.
        if mlflow is not None and cfg["tracing"].get("enabled", True):
            try:
                traces = mlflow.search_traces(
                    filter_string=f"tag.version = '{args.version}'",
                    max_results=max(100, total * 4),
                    flush=True,
                )
                summary["mlflow_trace_count"] = int(len(traces))
                summary["mlflow_flush"] = "ok"
            except Exception as exc:
                summary["mlflow_flush"] = f"unavailable: {type(exc).__name__}: {exc}"
        json_dump(summary, summary_path)
        json_dump(manifest, manifest_path)
        if mlflow is not None:
            try:
                mlflow.log_artifact(str(manifest_path), artifact_path="evaluation")
                mlflow.log_artifact(str(episodes_path), artifact_path="evaluation")
                mlflow.log_artifact(str(summary_path), artifact_path="evaluation")
            except Exception:
                pass
        print(f"Summary: {summary_path}")
        print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
        return 0
    finally:
        if run_context is not None:
            try:
                run_context.__exit__(*sys.exc_info())
            except Exception:
                pass
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
