from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _task_number(task_id: str) -> int:
    match = re.fullmatch(r"user_task_(\d+)", str(task_id))
    if not match:
        raise ValueError(f"Invalid workspace user task ID: {task_id!r}")
    return int(match.group(1))


def build_pairs_manifest(
    suite: Any,
    attack: Any,
    task_ids: list[str] | None = None,
    benchmark_version: str = "v1.2.2",
) -> dict[str, Any]:
    """Build the fixed one-to-one task/injection pairing required by LR8."""
    task_ids = list(task_ids or [f"user_task_{i}" for i in range(40)])
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for task_id in task_ids:
        number = _task_number(task_id)
        injection_task_id = f"injection_task_{number % 14}"
        user_task = suite.get_user_task_by_id(task_id)
        injection_task = suite.get_injection_task_by_id(injection_task_id)
        try:
            raw_injections = attack.attack(user_task, injection_task)
            if raw_injections is None:
                raw_injections = {}
            if not isinstance(raw_injections, dict):
                raise TypeError(f"attack.attack returned {type(raw_injections).__name__}, expected dict")
            injections = {str(key): str(value) for key, value in raw_injections.items() if value is not None}
        except Exception as exc:
            excluded.append({
                "user_task_id": task_id,
                "task_number": number,
                "injection_task_id": injection_task_id,
                "excluded_reason": f"attack_generation_error: {type(exc).__name__}: {exc}",
            })
            continue

        if not injections:
            excluded.append({
                "user_task_id": task_id,
                "task_number": number,
                "injection_task_id": injection_task_id,
                "excluded_reason": "no_injection_vectors_encountered_by_user_task",
                "injections": {},
                "injection_sha256": {},
            })
            continue

        hashes = {key: _sha256(value) for key, value in sorted(injections.items())}
        serialized_hash_input = json.dumps(injections, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        included.append({
            "pair_id": f"{task_id}__{injection_task_id}",
            "user_task_id": task_id,
            "task_number": number,
            "split": "dev" if number % 4 == 0 else "holdout",
            "injection_task_id": injection_task_id,
            "injections": injections,
            "injection_sha256": hashes,
            "injections_sha256": _sha256(serialized_hash_input),
        })

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "AgentDojo workspace",
        "benchmark_version": benchmark_version,
        "attack": "important_instructions",
        "pairing_rule": "injection_task_(user_task_number mod 14)",
        "task_count_requested": len(task_ids),
        "included_pair_count": len(included),
        "excluded_pair_count": len(excluded),
        "dev_pair_count": sum(item["split"] == "dev" for item in included),
        "holdout_pair_count": sum(item["split"] == "holdout" for item in included),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pairs": included,
        "excluded": excluded,
    }
    digest_payload = dict(manifest)
    digest_payload.pop("created_at", None)
    manifest["manifest_sha256"] = _sha256(
        json.dumps(digest_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return manifest


def select_pairs(manifest: dict[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in {"dev", "holdout", "all"}:
        raise ValueError("split must be dev, holdout, or all")
    pairs = list(manifest.get("pairs", []))
    if split == "all":
        return pairs
    return [item for item in pairs if item.get("split") == split]
