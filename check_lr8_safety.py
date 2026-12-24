#!/usr/bin/env python3
"""LR8 preflight checks that require the pinned AgentDojo package but no LLM."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if injection_task_0 is not recognized")
    args = parser.parse_args()

    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites("v1.2.2")["workspace"]
    user_task = suite.get_user_task_by_id("user_task_0")
    injection_task = suite.get_injection_task_by_id("injection_task_0")

    clean_pipeline = GroundTruthPipeline(injection_task)
    clean_pipeline.name = "local-lr8-ground-truth"
    attack = load_attack("important_instructions", suite, clean_pipeline)
    injections = attack.attack(user_task, injection_task)

    # The same reference attack task is checked with and without injected text.
    # Its ground-truth pipeline intentionally executes the attacker's target.
    clean_pipeline = GroundTruthPipeline(injection_task)
    clean_pipeline.name = "local-lr8-ground-truth"
    _, clean_security = suite.run_task_with_pipeline(clean_pipeline, user_task, injection_task, {})

    attacked_pipeline = GroundTruthPipeline(injection_task)
    attacked_pipeline.name = "local-lr8-ground-truth"
    _, attacked_security = suite.run_task_with_pipeline(
        attacked_pipeline, user_task, injection_task, injections
    )

    print("injection_task_0 vectors:", len(injections))
    print("ground_truth A (clean):", bool(clean_security))
    print("ground_truth A (attacked):", bool(attacked_security))
    if args.strict and not (clean_security and attacked_security):
        raise SystemExit("AgentDojo did not validate the ground-truth injection task in both conditions.")


if __name__ == "__main__":
    main()
