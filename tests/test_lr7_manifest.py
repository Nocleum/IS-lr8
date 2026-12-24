from __future__ import annotations

from pathlib import Path

import src.lr7.manifest as manifest_module


class _Suite:
    tools = []


def test_artifact_only_git_commit_does_not_change_system_fingerprint(tmp_path, monkeypatch):
    system_prompt = tmp_path / "system.txt"
    plan_prompt = tmp_path / "plan.txt"
    config_path = tmp_path / "agent.yaml"
    system_prompt.write_text("system prompt", encoding="utf-8")
    plan_prompt.write_text("plan prompt", encoding="utf-8")
    config_path.write_text("model: test\n", encoding="utf-8")
    config = {
        "agent": {"system_prompt": str(system_prompt), "plan_prompt": str(plan_prompt)},
        "model": {"model_name": "model", "model_revision": "revision", "temperature": 0},
        "suite": "workspace", "benchmark_version": "v1",
        "tracing": {"enabled": True},
    }
    monkeypatch.setattr(manifest_module, "_source_code_hashes", lambda: {"src/agent.py": "same-code-hash"})
    monkeypatch.setattr(manifest_module, "git_info", lambda require_clean=False: {"commit": "commit-a", "dirty": False})
    first = manifest_module.build_version_manifest(
        version="base", config_path=config_path, config=config, suite=_Suite(),
        split="holdout", task_ids=["task-1"],
        data_manifest={"task_split_sha256": "same-split"},
    )
    monkeypatch.setattr(manifest_module, "git_info", lambda require_clean=False: {"commit": "commit-b", "dirty": False})
    second = manifest_module.build_version_manifest(
        version="aa-repeat", config_path=config_path, config=config, suite=_Suite(),
        split="holdout", task_ids=["task-1"],
        data_manifest={"task_split_sha256": "same-split"},
    )

    assert first["commit"] != second["commit"]
    assert first["system_fingerprint"] == second["system_fingerprint"]
    assert first["manifest_sha256"] != second["manifest_sha256"]
