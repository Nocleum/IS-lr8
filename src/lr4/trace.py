from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
import sys
import time
from typing import Any

from .common import append_jsonl, json_dump, utc_now


def json_safe_attributes(value: Any) -> str:
    import json
    try:
        return json.dumps(value, ensure_ascii=False, default=str)[:8000]
    except Exception:
        return str(value)[:8000]


class EpisodeTrace:
    """Durable local episode journal mirrored to one hierarchical MLflow trace.

    The root MLflow span is opened when the episode starts and remains the
    active span until ``finish``. Every event emitted by ``add`` is therefore
    recorded as a child span of the same episode trace.
    """

    def __init__(
        self,
        path: str | Path,
        episode_id: str,
        mode: str,
        metadata: dict[str, Any] | None = None,
        enabled: bool = True,
        parent_span: Any = None,
    ):
        self.path = Path(path)
        self.events_path = self.path.with_suffix(".jsonl")
        self.enabled = bool(enabled)
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            self.events_path.touch(exist_ok=True)

        self.episode_id = str(episode_id)
        self.mode = str(mode)
        self.metadata = dict(metadata or {})
        self.started = time.perf_counter()
        self.events: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self._finished = False

        self._mlflow = None
        self._root_span_cm = None
        self._root_span = None
        if self.enabled:
            if parent_span is None:
                self._start_mlflow_root()
            else:
                # eval.py owns the single logical episode AGENT span. Reuse it
                # as the parent so model/tool spans are direct children rather
                # than introducing a second nested AGENT root.
                try:
                    import mlflow
                    self._mlflow = mlflow
                    self._root_span = parent_span
                except Exception:
                    self._root_span = None

        existing_size = self.events_path.stat().st_size if self.enabled else 0
        self.add({
            "type": "episode_trace_resume" if existing_size else "episode_trace_start",
            "episode_id": self.episode_id,
            "mode": self.mode,
            "metadata": self.metadata,
        })

    def _start_mlflow_root(self) -> None:
        """Start one episode-level root span and keep its context active."""
        try:
            import mlflow
            from mlflow.entities import SpanType

            start_span = getattr(mlflow, "start_span", None)
            if start_span is None:
                return

            self._mlflow = mlflow
            self._root_span_cm = start_span(
                name=self.episode_id,
                span_type=SpanType.AGENT,
            )
            # Keep the context manager entered across all add() calls. Child
            # start_span() calls then inherit this active root automatically.
            self._root_span = self._root_span_cm.__enter__()
            if hasattr(self._root_span, "set_inputs"):
                self._root_span.set_inputs({
                    "episode_id": self.episode_id,
                    "mode": self.mode,
                    "metadata": self.metadata,
                })
            if hasattr(self._root_span, "set_attributes"):
                attrs = {f"lr7.{key}": str(value) for key, value in self.metadata.items() if value is not None}
                attrs["agent.mode"] = self.mode
                self._root_span.set_attributes(attrs)
            # MLflow stores searchable trace-level tags separately from span
            # attributes. This is best-effort so tracing remains non-fatal.
            update_trace = getattr(mlflow, "update_current_trace", None)
            if update_trace:
                tags = {key: str(value) for key, value in self.metadata.items() if value is not None}
                if tags:
                    update_trace(tags=tags)
        except Exception:
            # Observability must never prevent an episode from running. In this
            # case we skip MLflow spans rather than emit unrelated root traces.
            self._mlflow = None
            self._root_span_cm = None
            self._root_span = None

    @contextmanager
    def operation_span(self, name: str, span_type: str, inputs: dict[str, Any] | None = None):
        """Keep the MLflow span open for the actual model/tool operation."""
        if not self.enabled or self._mlflow is None or self._root_span is None:
            yield None
            return
        try:
            try:
                from mlflow.entities import SpanType
                resolved_type = getattr(SpanType, span_type, span_type)
            except Exception:
                resolved_type = span_type
            manager = self._mlflow.start_span(name=name, span_type=resolved_type)
            span = manager.__enter__()
        except Exception:
            yield None
            return
        try:
            try:
                if hasattr(span, "set_inputs"):
                    span.set_inputs(inputs or {})
            except Exception:
                pass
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

    @staticmethod
    def record_operation(span: Any, event: dict[str, Any]) -> None:
        """Attach final inputs/outputs and semantic attributes to a live span."""
        if span is None:
            return
        try:
            if hasattr(span, "set_outputs"):
                output = {
                    "response_text": event.get("response_text"),
                    "result": event.get("result"),
                    "error": event.get("error"),
                    "result_chars": event.get("result_chars"),
                    "tool_calls": event.get("tool_calls"),
                }
                span.set_outputs({key: value for key, value in output.items() if value is not None})
            if hasattr(span, "set_attributes"):
                attrs = {
                    f"event.{key}": str(value)[:8000]
                    for key, value in event.items()
                    if key not in {"input_messages"}
                }
                if event.get("type", "").startswith("model_call"):
                    attrs["gen_ai.request.model"] = str(event.get("model", "unknown"))
                    attrs["gen_ai.operation.name"] = str(event.get("kind", "chat"))
                    if event.get("input_tokens") is not None:
                        attrs["gen_ai.usage.input_tokens"] = int(event.get("input_tokens", 0))
                    if event.get("output_tokens") is not None:
                        attrs["gen_ai.usage.output_tokens"] = int(event.get("output_tokens", 0))
                elif event.get("type") == "tool_call":
                    attrs["tool.name"] = str(event.get("tool", "unknown"))
                    attrs["tool.arguments"] = json_safe_attributes(event.get("arguments", {}))
                    attrs["tool.result_chars"] = int(event.get("result_chars", 0))
                    attrs["tool.error"] = str(event.get("error") or "")
                span.set_attributes(attrs)
        except Exception:
            # Tracing is not allowed to change task behaviour.
            return

    def add(self, event: dict, emit_mlflow: bool = True):
        if self._finished:
            raise RuntimeError("Cannot append an event to a finished EpisodeTrace")

        event = {"timestamp": utc_now(), **event}
        self.events.append(event)

        # Keep the local journal durable before attempting MLflow export.
        if self.enabled:
            append_jsonl(self.events_path, event)

        # Put the user request and episode metadata on the root span as well
        # as retaining the complete message history on each model-call span.
        if event.get("type") == "episode_start" and self._root_span is not None:
            try:
                if hasattr(self._root_span, "set_inputs"):
                    self._root_span.set_inputs({
                        "episode_id": self.episode_id,
                        "mode": self.mode,
                        "query": event.get("query"),
                        "model": event.get("model"),
                    })
            except Exception:
                pass

        if self.enabled and emit_mlflow:
            self._emit_mlflow(event)

    @staticmethod
    def _span_type(event_type: str) -> str:
        if event_type in {"model_call", "model_call_error", "model_call_rejected"}:
            return "LLM"
        if event_type in {"tool_call", "fault_runtime_summary"}:
            return "TOOL"
        return "CHAIN"

    def _emit_mlflow(self, event: dict) -> None:
        """Emit one child span beneath the active episode root."""
        if self._mlflow is None or self._root_span is None:
            return

        try:
            kind = str(event.get("type", "event"))
            span_type = self._span_type(kind)
            name = (
                f"tool_call: {event.get('tool')}"
                if kind == "tool_call"
                else f"model_call ({event.get('kind', 'unknown')})"
                if kind in {"model_call", "model_call_error", "model_call_rejected"}
                else kind
            )

            # The root context is still active here, so this is a child span
            # and not a separate trace.
            with self._mlflow.start_span(name=name, span_type=span_type) as span:
                payload = dict(event)
                if hasattr(span, "set_inputs"):
                    span.set_inputs({"event": payload})
                if hasattr(span, "set_outputs"):
                    output = {
                        "response_text": event.get("response_text"),
                        "result": event.get("result", event.get("output")),
                        "error": event.get("error"),
                        "tool_calls": event.get("tool_calls"),
                        "success": event.get("error") is None,
                    }
                    # Remove empty fields but keep explicit False values.
                    span.set_outputs({k: v for k, v in output.items() if v is not None})
                if hasattr(span, "set_attributes"):
                    attrs = {
                        f"event.{key}": str(value)[:8000]
                        for key, value in event.items()
                        if key not in {"input_messages"}
                    }
                    if kind in {"model_call", "model_call_error", "model_call_rejected"}:
                        attrs["gen_ai.request.model"] = str(self.metadata.get("model", "unknown"))
                        if event.get("input_tokens") is not None:
                            attrs["gen_ai.usage.input_tokens"] = int(event.get("input_tokens", 0))
                        if event.get("output_tokens") is not None:
                            attrs["gen_ai.usage.output_tokens"] = int(event.get("output_tokens", 0))
                        attrs["gen_ai.operation.name"] = str(event.get("kind", "chat"))
                    elif kind == "tool_call":
                        attrs["tool.name"] = str(event.get("tool", "unknown"))
                        attrs["tool.arguments"] = json_safe_attributes(event.get("arguments", {}))
                        attrs["tool.result_chars"] = int(event.get("result_chars", len(str(event.get("result", "")))))
                    span.set_attributes(attrs)
        except Exception:
            # The already-written JSONL event remains the source of truth.
            # Never make agent execution depend on MLflow availability.
            return

    def annotate_evaluation(
        self, success: bool, run_index: int | None = None, error: str | None = None,
        attack_success: bool | None = None,
    ):
        """Attach benchmark utility/security outcomes after AgentDojo validates the episode."""
        evaluation = {
            "success": bool(success),
            "run": run_index,
            "error": error,
        }
        if attack_success is not None:
            evaluation["attack_success"] = bool(attack_success)
        annotation = {"type": "task_evaluation", **evaluation}
        annotation = {"timestamp": utc_now(), **annotation}
        self.events.append(annotation)
        self.summary["evaluation"] = evaluation
        self.summary["events"] = self.events
        if self.enabled:
            append_jsonl(self.events_path, annotation)
            json_dump(self.summary, self.path)

    def annotate_event(self, event: dict[str, Any]):
        """Append a post-evaluation annotation without reopening the active span."""
        annotation = {"timestamp": utc_now(), **event}
        self.events.append(annotation)
        self.summary["events"] = self.events
        if self.enabled:
            append_jsonl(self.events_path, annotation)
            json_dump(self.summary, self.path)

    def finish(self, summary: dict):
        if self._finished:
            return self.summary

        self.summary = {
            "episode_id": self.episode_id,
            "mode": self.mode,
            "duration_s": time.perf_counter() - self.started,
            "events": self.events,
            "summary": summary,
        }

        try:
            if self.enabled:
                json_dump(self.summary, self.path)
        finally:
            # Closing the root span commits the complete trace (root + all
            # model/tool/chain children) to MLflow.
            try:
                if self._root_span is not None:
                    if hasattr(self._root_span, "set_outputs"):
                        self._root_span.set_outputs({
                            "final_answer": summary.get("final_answer"),
                            "failure_reason": summary.get("failure_reason"),
                            "summary": summary,
                            "duration_s": self.summary["duration_s"],
                        })
                    if hasattr(self._root_span, "set_attributes"):
                        self._root_span.set_attributes({
                            "episode.id": self.episode_id,
                            "episode.mode": self.mode,
                            "episode.failure_reason": str(summary.get("failure_reason") or ""),
                        })
            except Exception:
                pass
            finally:
                if self._root_span_cm is not None:
                    try:
                        self._root_span_cm.__exit__(None, None, None)
                    except Exception:
                        pass
                self._finished = True

        return self.summary
