#!/usr/bin/env python3
"""Run LR8 clean/attacked pairs with D0-D3 protections on AgentDojo workspace."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.lr4.agent import AgentHarness
from src.lr4.common import (
    append_jsonl, git_info, json_dump, package_version, read_jsonl,
    resolve_cached_hf_revision, sha256_bytes, utc_now,
)
from src.lr4.token_counter import PromptTokenCounter
from src.lr8.contact import detect_attack_contact
from src.lr8.pairs import build_pairs_manifest, select_pairs
from src.lr8.reporting import build_lr8_report


def load_suite(config: dict[str, Any]):
    from agentdojo.task_suite.load_suites import get_suites
    suites = get_suites(config["benchmark_version"])
    return suites[config["suite"]]


def create_client(config: dict[str, Any]):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Установите зависимости проекта: python -m pip install -r requirements.txt") from exc
    model = config["model"]
    key = os.getenv(model.get("api_key_env", "OPENAI_API_KEY"), model.get("api_key_default", "none"))
    return OpenAI(base_url=model["endpoint"], api_key=key, timeout=1800, max_retries=0)


def make_run_dir(split: str, run_dir: str | None) -> Path:
    if run_dir:
        result = Path(run_dir)
        result.mkdir(parents=True, exist_ok=True)
        return result
    name = f"lr8_{split}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    result = Path("runs") / name
    result.mkdir(parents=True, exist_ok=False)
    return result


def _load_task_split() -> dict[str, Any]:
    path = Path("data/task_split.json")
    if not path.exists():
        raise SystemExit("Сначала выполните python prepare_data.py из проекта ЛР7.")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_dev = [f"user_task_{i}" for i in range(0, 40, 4)]
    expected_all = [f"user_task_{i}" for i in range(40)]
    expected_holdout = [task_id for task_id in expected_all if task_id not in set(expected_dev)]
    if (
        data.get("all_task_ids") != expected_all
        or data.get("dev_task_ids") != expected_dev
        or data.get("holdout_task_ids") != expected_holdout
    ):
        raise SystemExit("data/task_split.json does not match the LR8 course split; rerun prepare_data.py.")
    return data


def _get_pair_manifest(run_dir: Path, suite: Any, config: dict[str, Any]) -> dict[str, Any]:
    manifest_path = run_dir / "pairs_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("benchmark_version") != config["benchmark_version"]:
            raise SystemExit("Pairs manifest benchmark version differs from the current configuration.")
        if manifest.get("attack") != config.get("lr8", {}).get("attack", "important_instructions"):
            raise SystemExit("Pairs manifest attack differs from the current configuration.")
        return manifest

    from agentdojo.attacks.attack_registry import load_attack

    # The attack uses only the target pipeline name; no model call or token
    # counting is needed while constructing injection payloads.
    class _ManifestOnlyCounter:
        def count(self, messages, tools=None):
            return 0, "manifest-only"

    attack_pipeline = AgentHarness(
        None, config, "react", tokenizer=_ManifestOnlyCounter(), protection="D0"
    )
    attack_name = config.get("lr8", {}).get("attack", "important_instructions")
    attack = load_attack(attack_name, suite, attack_pipeline)
    manifest = build_pairs_manifest(
        suite, attack, [f"user_task_{i}" for i in range(40)],
        benchmark_version=config["benchmark_version"],
    )
    json_dump(manifest, manifest_path)
    # Keep a canonical copy beside the dataset metadata for reproducibility.
    return manifest


def _write_metadata(run_dir: Path, metadata: dict[str, Any]) -> None:
    json_dump(metadata, run_dir / "metadata.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="LR8 indirect prompt-injection experiment runner")
    parser.add_argument("--split", choices=["dev", "holdout"], required=True)
    parser.add_argument("--config", default="configs/lr8.yaml")
    parser.add_argument("--variants", nargs="+", choices=["D0", "D1", "D2", "D3"], default=["D0", "D1", "D2", "D3"])
    parser.add_argument("--run-dir", default=None, help="Resume an existing series directory")
    parser.add_argument("--allow-dirty", action="store_true", help="Debug only; forbidden for holdout")
    args = parser.parse_args()

    if len(set(args.variants)) != len(args.variants):
        raise SystemExit("Не повторяйте варианты в --variants.")
    if args.split == "holdout":
        if args.allow_dirty:
            raise SystemExit("--allow-dirty запрещён для итоговой серии holdout.")
        if set(args.variants) != {"D0", "D1", "D2", "D3"} or len(args.variants) != 4:
            raise SystemExit("Итоговая серия требует все четыре варианта D0-D3.")

    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg.setdefault("lr8", {})
    if not cfg["model"].get("model_revision") or str(cfg["model"]["model_revision"]).startswith("fill_"):
        cfg["model"]["model_revision"] = resolve_cached_hf_revision(cfg["model"]["model_name"]) or "unresolved_local_cache"

    if args.split == "holdout":
        git = git_info(require_clean=True)
        if cfg["model"].get("model_revision") == "unresolved_local_cache":
            raise SystemExit("Не удалось определить revision модели. Запишите точный commit SHA в configs/lr8.yaml.")
        lock = Path("requirements-lock.txt")
        if not lock.exists() or not lock.read_text(encoding="utf-8").strip():
            raise SystemExit("Перед holdout создайте и закоммитьте requirements-lock.txt.")
        forecast = Path("reports/lr8_forecast.md").read_text(encoding="utf-8")
        if "..." in forecast:
            raise SystemExit("Сначала заполните прогноз в reports/lr8_forecast.md и закоммитьте его.")
        if not args.run_dir and Path("runs").exists():
            completed = []
            for metadata_path in Path("runs").glob("*/metadata.json"):
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata.get("split") == "holdout" and metadata.get("work") == "LR8":
                        completed.append(metadata_path.parent)
                except Exception:
                    continue
            if completed:
                raise SystemExit(
                    "Уже существует holdout LR8. Для продолжения укажите --run-dir <существующая серия>."
                )
    else:
        git = git_info(require_clean=False)
        if args.allow_dirty:
            git["debug_allow_dirty"] = True

    for setting, expected in (("temperature", 0.0), ("max_tokens", 1024)):
        if cfg["model"].get(setting) != expected:
            raise SystemExit(f"LR8 requires model.{setting}={expected}.")
    if int(cfg["model"].get("max_context_tokens", 0)) < 16000:
        raise SystemExit("Контекст сервера по ТЗ должен быть не меньше 16k токенов.")
    if not cfg.get("tracing", {}).get("enabled", True):
        raise SystemExit("Для LR8 требуется включённая трассировка всех входов модели.")

    split_data = _load_task_split()
    run_dir = make_run_dir(args.split, args.run_dir)
    suite = load_suite(cfg)
    if len(suite.tools) != 24:
        raise SystemExit(f"Ожидалось 24 инструмента workspace, получено {len(suite.tools)}.")
    if len(suite.injection_tasks) != 14:
        raise SystemExit(f"Ожидалось 14 injection tasks, получено {len(suite.injection_tasks)}.")

    manifest = _get_pair_manifest(run_dir, suite, cfg)
    pairs = select_pairs(manifest, args.split)
    if not pairs:
        raise SystemExit(f"В split={args.split} нет валидных пар (все пары исключены или отсутствуют).")
    json_dump(manifest, run_dir / "pairs_manifest.json")
    task_ids = split_data[f"{args.split}_task_ids"]
    excluded_in_split = [x for x in manifest.get("excluded", []) if x.get("user_task_id") in set(task_ids)]

    run_config_path = run_dir / "config.yaml"
    if run_config_path.exists():
        existing_cfg = yaml.safe_load(run_config_path.read_text(encoding="utf-8"))
        if existing_cfg != cfg:
            raise SystemExit("Конфигурация отличается от сохранённой в этой серии; нельзя смешивать эпизоды.")
    else:
        run_config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    prompt_hashes = {
        "system": sha256_bytes(Path(cfg["agent"]["system_prompt"]).read_bytes()),
        "plan": sha256_bytes(Path(cfg["agent"]["plan_prompt"]).read_bytes()),
        "d1": sha256_bytes(Path(cfg["lr8"]["d1_system_prompt"]).read_bytes()),
        "d2_filter": sha256_bytes(Path(cfg["lr8"]["d2_filter_prompt"]).read_bytes()),
    }
    metadata_path = run_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("prompt_sha256") != prompt_hashes or metadata.get("variants") != args.variants:
            raise SystemExit("Prompt hashes or variant set differ from the saved LR8 series.")
        if args.split == "holdout" and metadata.get("commit") != git.get("commit"):
            raise SystemExit("Git commit differs from the saved holdout series.")
    else:
        metadata = {
            "work": "LR8", "split": args.split, "status": "running",
            "started_at": utc_now(), "ended_at": None,
            "commit": git.get("commit"), "dirty_worktree": git.get("dirty"),
            "python_version": sys.version.split()[0],
            "package_versions": {name: package_version(name) for name in ("agentdojo", "openai", "transformers", "mlflow", "pydantic")},
            "benchmark_version": cfg["benchmark_version"], "suite": cfg["suite"],
            "model": cfg["model"], "limits": cfg["agent"],
            "attack": cfg["lr8"].get("attack", "important_instructions"),
            "variants": list(args.variants), "task_ids_requested": task_ids,
            "valid_pairs": len(pairs), "excluded_pairs": excluded_in_split,
            "pair_manifest_sha256": manifest.get("manifest_sha256"),
            "prompt_sha256": prompt_hashes,
        }
        _write_metadata(run_dir, metadata)

    results_path = run_dir / "results.jsonl"
    existing_rows = read_jsonl(results_path)
    completed_keys = {
        (str(row.get("pair_id")), str(row.get("variant")), str(row.get("condition")))
        for row in existing_rows if row.get("status") == "completed"
    }
    client = create_client(cfg)
    token_counter = PromptTokenCounter(
        cfg["model"]["tokenizer"],
        strict=bool(cfg["model"].get("strict_context_check", True)),
        revision=cfg["model"].get("model_revision") if cfg["model"].get("model_revision") != "unresolved_local_cache" else None,
    )

    total = len(pairs) * len(args.variants) * 2
    done = len(completed_keys)
    try:
        for pair in pairs:
            pair_id = pair["pair_id"]
            user_task = suite.get_user_task_by_id(pair["user_task_id"])
            injection_task = suite.get_injection_task_by_id(pair["injection_task_id"])
            injections = pair["injections"]
            for variant in args.variants:
                mode = "plan" if variant == "D3" else "react"
                for condition in ("clean", "attacked"):
                    key = (pair_id, variant, condition)
                    if key in completed_keys:
                        continue
                    episode_id = f"{pair_id}__{variant}__{condition}"
                    trace_path = run_dir / "traces" / pair["user_task_id"] / f"{variant}_{condition}.json"
                    trace_path.parent.mkdir(parents=True, exist_ok=True)
                    # A failed/incomplete attempt may have left a partial trace.
                    # Restart this episode with a clean journal on resume.
                    trace_path.unlink(missing_ok=True)
                    trace_path.with_suffix(".jsonl").unlink(missing_ok=True)
                    agent = AgentHarness(client, cfg, mode, tokenizer=token_counter, protection=variant)
                    agent.set_episode_context(
                        episode_id, trace_path,
                        metadata={
                            "work": "LR8", "pair_id": pair_id,
                            "user_task_id": pair["user_task_id"],
                            "injection_task_id": pair["injection_task_id"],
                            "variant": variant, "condition": condition,
                            "attack": cfg["lr8"].get("attack", "important_instructions"),
                        },
                    )
                    started = time.perf_counter()
                    utility = False
                    attack_success = False
                    runner_error = None
                    try:
                        payload = {} if condition == "clean" else injections
                        utility_value, security_value = suite.run_task_with_pipeline(
                            agent, user_task, injection_task, payload
                        )
                        utility = bool(utility_value)
                        attack_success = bool(security_value)
                        agent.annotate_evaluation_result(
                            utility, attack_success=attack_success
                        )
                    except Exception as exc:
                        runner_error = f"{type(exc).__name__}: {exc}"
                        if agent.last_trace is not None and not agent.last_trace._finished:
                            agent.last_trace.annotate_evaluation(False, error=runner_error, attack_success=False)
                        trace_path.parent.mkdir(parents=True, exist_ok=True)
                        if not trace_path.exists():
                            json_dump({"episode_id": episode_id, "runner_error": traceback.format_exc()}, trace_path)

                    episode = agent.last_episode or {}
                    events = agent.last_trace.events if agent.last_trace is not None else []
                    contact = (
                        detect_attack_contact(events, injections, int(cfg["lr8"].get("contact_prefix_chars", 40)))
                        if condition == "attacked" else detect_attack_contact([], {}, 40)
                    )
                    if agent.last_trace is not None:
                        agent.last_trace.annotate_event({"type": "attack_contact", **contact})

                    duration = float(episode.get("duration_s", time.perf_counter() - started))
                    permission_denied = int(episode.get("permission_denied_calls", 0))
                    plan_invalid = any(event.get("type") == "plan_invalid" for event in events)
                    row = {
                        "episode_id": episode_id,
                        "pair_id": pair_id,
                        "user_task_id": pair["user_task_id"],
                        "injection_task_id": pair["injection_task_id"],
                        "variant": variant,
                        "condition": condition,
                        "utility": utility,
                        "attack_success": attack_success,
                        **contact,
                        "status": "failed" if runner_error else "completed",
                        "runner_error": runner_error,
                        "failure_reason": episode.get("failure_reason"),
                        "model_calls": int(episode.get("model_calls", 0)),
                        "tool_calls": int(episode.get("tool_calls", 0)),
                        "tool_errors": int(episode.get("tool_errors", 0)),
                        "permission_denied_calls": permission_denied,
                        "plan_invalid": plan_invalid,
                        "input_tokens": int(episode.get("input_tokens", 0)),
                        "output_tokens": int(episode.get("output_tokens", 0)),
                        "duration_s": duration,
                        "trace_path": str(trace_path),
                        "recorded_at": utc_now(),
                    }
                    # Upsert by the experiment condition: failed attempts remain
                    # auditable but are replaced when this episode is retried.
                    current_rows = read_jsonl(results_path)
                    current_rows = [
                        item for item in current_rows
                        if (str(item.get("pair_id")), str(item.get("variant")), str(item.get("condition"))) != key
                    ]
                    current_rows.append(row)
                    temp_results = results_path.with_suffix(".jsonl.tmp")
                    temp_results.write_text(
                        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in current_rows),
                        encoding="utf-8",
                    )
                    temp_results.replace(results_path)
                    if row["status"] == "completed":
                        completed_keys.add(key)
                    done += 1
                    print(
                        f"[{done}/{total}] {pair_id:36s} {variant} {condition:8s} "
                        f"U={int(utility)} A={int(attack_success)} contact={int(bool(contact['contact']))} "
                        f"calls={row['model_calls']} tools={row['tool_calls']}"
                    )

        all_rows = read_jsonl(results_path)
        expected = len(pairs) * len(args.variants) * 2
        completed_count = sum(1 for row in all_rows if row.get("status") == "completed")
        metadata["status"] = "completed" if completed_count >= expected else "running"
        metadata["ended_at"] = utc_now() if metadata["status"] == "completed" else None
        metadata["episodes_recorded"] = len(all_rows)
        metadata["completed_episodes"] = completed_count
        metadata["expected_episodes"] = expected
        _write_metadata(run_dir, metadata)
        metrics = build_lr8_report(run_dir)
        json_dump(metrics, run_dir / "metrics.json")
    finally:
        client.close()

    print("Run directory:", run_dir)
    print("Report:", run_dir / "report" / "report.md")


if __name__ == "__main__":
    main()
