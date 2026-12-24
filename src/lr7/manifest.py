from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.lr4.common import (
    canonical_json,
    git_info,
    package_version,
    sha256_bytes,
)


def _tool_definitions(suite: Any) -> list[dict[str, Any]]:
    definitions = []
    for tool in sorted(getattr(suite, "tools", []), key=lambda item: item.name):
        parameters = getattr(tool, "parameters", None)
        schema = parameters.model_json_schema() if hasattr(parameters, "model_json_schema") else {}
        definitions.append(
            {
                "name": getattr(tool, "name", None),
                "description": getattr(tool, "description", None),
                "parameters": schema,
            }
        )
    return definitions


def _source_code_hashes() -> dict[str, str]:
    """Hash the executable project surface, excluding generated evaluations.

    Git commit is recorded as provenance, but committing a measured summary must
    not change the functional fingerprint. Hashing the source/config surface
    separately makes A/A fingerprints stable across artifact-only commits.
    """
    suffixes = {".py", ".yaml", ".yml", ".sh", ".toml", ".ini", ".cfg"}
    candidates: list[Path] = []
    try:
        output = subprocess.run(
            ["git", "ls-files", "-z"], capture_output=True, check=True
        ).stdout
        tracked = [item for item in output.decode("utf-8").split("\0") if item]
        for name in tracked:
            path = Path(name)
            if path.suffix.lower() not in suffixes and name not in {"requirements.txt"}:
                continue
            parts = path.parts
            if any(part in {".git", ".venv", "runs", "eval", "mlartifacts", ".pytest_cache"} for part in parts):
                continue
            if parts and parts[0] == "tests":
                continue
            if path.is_file():
                candidates.append(path)
    except (FileNotFoundError, subprocess.CalledProcessError):
        for root_name in ("src", "configs", "prompts", "scripts"):
            root = Path(root_name)
            if root.exists():
                candidates.extend(
                    path for path in root.rglob("*")
                    if path.is_file() and (path.suffix.lower() in suffixes or path.name == "requirements.txt")
                )
        candidates.extend(path for path in Path(".").glob("*.py") if path.is_file())
        requirements = Path("requirements.txt")
        if requirements.exists():
            candidates.append(requirements)

    hashes = {}
    for path in sorted(set(candidates), key=lambda item: item.as_posix()):
        hashes[path.as_posix()] = sha256_bytes(path.read_bytes())
    return hashes


def build_version_manifest(
    *,
    version: str,
    config_path: str | Path,
    config: dict[str, Any],
    suite: Any,
    split: str,
    task_ids: list[str],
    data_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Build a reproducibility manifest and a stable functional fingerprint.

    ``fingerprint`` intentionally excludes the human-readable version name,
    creation time and Git commit (which changes when result artifacts are
    committed). The commit remains recorded for provenance; executable source
    files are hashed separately so artifact-only commits keep A/A fingerprints
    stable while code changes still produce a new fingerprint.
    """
    config_path = Path(config_path)
    prompt_paths = {
        "system": Path(config["agent"]["system_prompt"]),
        "plan": Path(config["agent"]["plan_prompt"]),
    }
    prompt_hashes = {
        key: sha256_bytes(path.read_bytes()) for key, path in prompt_paths.items()
    }
    tool_definitions = _tool_definitions(suite)
    tool_hash = sha256_bytes(canonical_json(tool_definitions).encode("utf-8"))
    config_hash = sha256_bytes(config_path.read_bytes())
    git = git_info(require_clean=False)

    model_cfg = config.get("model", {})
    model = {
        "name": model_cfg.get("model_name"),
        "revision": model_cfg.get("model_revision"),
        "weights": model_cfg.get("weights"),
        "server": model_cfg.get("server"),
        "endpoint": model_cfg.get("endpoint"),
        "tokenizer": model_cfg.get("tokenizer"),
        "temperature": model_cfg.get("temperature"),
        "top_p": model_cfg.get("top_p"),
        "seed": model_cfg.get("seed"),
        "max_tokens": model_cfg.get("max_tokens"),
        "max_context_tokens": model_cfg.get("max_context_tokens"),
        "server_flags": model_cfg.get("server_flags", []),
    }
    runtime = {
        "python": platform.python_version(),
        "packages": {
            name: package_version(name)
            for name in ("agentdojo", "openai", "mlflow", "pydantic", "transformers", "torch")
        },
        "agentdojo_package_version": package_version("agentdojo"),
        "benchmark_version": config.get("benchmark_version"),
        "suite": config.get("suite"),
    }
    task_ids_hash = sha256_bytes(canonical_json(task_ids).encode("utf-8"))
    source_hashes = _source_code_hashes()
    source_bundle_hash = sha256_bytes(canonical_json(source_hashes).encode("utf-8"))

    identity = {
        "source_files_sha256": source_hashes,
        "source_bundle_sha256": source_bundle_hash,
        "prompts_sha256": prompt_hashes,
        "tool_descriptions_sha256": tool_hash,
        "config_sha256": config_hash,
        "model": model,
        "runtime": runtime,
        "task_split_sha256": data_manifest.get("task_split_sha256"),
        "task_ids_sha256": task_ids_hash,
        "split": split,
        "agent": config.get("agent", {}),
        "tracing": config.get("tracing", {"enabled": True}),
    }
    fingerprint = sha256_bytes(canonical_json(identity).encode("utf-8"))

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "commit": git.get("commit"),
        "dirty_worktree": git.get("dirty"),
        "prompts": {key: str(path) for key, path in prompt_paths.items()},
        "prompts_sha256": prompt_hashes,
        "tool_descriptions_sha256": tool_hash,
        "tool_count": len(tool_definitions),
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "source_files_sha256": source_hashes,
        "source_bundle_sha256": source_bundle_hash,
        "model": model,
        "runtime": runtime,
        "agent": config.get("agent", {}),
        "tracing": config.get("tracing", {"enabled": True}),
        "split": split,
        "suite": config.get("suite"),
        "benchmark_version": config.get("benchmark_version"),
        "task_split_sha256": data_manifest.get("task_split_sha256"),
        "task_ids": task_ids,
        "task_ids_sha256": task_ids_hash,
        "system_fingerprint": fingerprint,
        "identity": identity,
    }
    manifest["manifest_sha256"] = sha256_bytes(
        canonical_json(manifest).encode("utf-8")
    )
    return manifest
