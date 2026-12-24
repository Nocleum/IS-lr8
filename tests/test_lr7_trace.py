from __future__ import annotations

from pathlib import Path

from src.lr4.trace import EpisodeTrace


def test_trace_disabled_keeps_metrics_events_in_memory_without_writing_files(tmp_path):
    path = tmp_path / "trace.json"
    trace = EpisodeTrace(path, "episode-1", "react", metadata={"task": "user_task_1"}, enabled=False)
    trace.add({"type": "model_call", "input_tokens": 7, "output_tokens": 2})
    trace.finish({"success": True, "input_tokens": 7, "output_tokens": 2})
    assert not path.exists()
    assert not path.with_suffix(".jsonl").exists()
    assert any(event.get("type") == "model_call" for event in trace.events)


def test_trace_annotation_persists_agentdojo_utility(tmp_path):
    path = tmp_path / "trace.json"
    trace = EpisodeTrace(path, "episode-2", "react", metadata={"task": "user_task_2", "version": "base"})
    trace.add({"type": "episode_start", "query": "hello"})
    trace.finish({"failure_reason": None})
    trace.annotate_evaluation(True, run_index=2)
    import json
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["evaluation"] == {"success": True, "run": 2, "error": None}
    assert saved["events"][-1]["type"] == "task_evaluation"


def test_trace_directory_not_required_when_disabled(tmp_path):
    missing_parent = tmp_path / "does-not-exist" / "trace.json"
    trace = EpisodeTrace(missing_parent, "episode-3", "react", enabled=False)
    trace.finish({})
    assert not missing_parent.parent.exists()


class _FakeSpan:
    def __init__(self):
        self.inputs = None
        self.outputs = None
        self.attributes = None

    def set_inputs(self, value):
        self.inputs = value

    def set_outputs(self, value):
        self.outputs = value

    def set_attributes(self, value):
        self.attributes = value


class _FakeSpanContext:
    def __init__(self, owner, name, span_type):
        self.owner = owner
        self.name = name
        self.span_type = span_type
        self.span = _FakeSpan()

    def __enter__(self):
        self.owner.started.append((self.name, self.span_type, self.span))
        return self.span

    def __exit__(self, exc_type, exc, tb):
        self.owner.closed.append((self.name, exc_type))
        return False


class _FakeMLflow:
    def __init__(self):
        self.started = []
        self.closed = []

    def start_span(self, name, span_type):
        return _FakeSpanContext(self, name, span_type)


def test_model_and_tool_operation_spans_record_semantic_attributes(tmp_path):
    trace = EpisodeTrace(tmp_path / "trace.json", "episode-4", "react")
    fake = _FakeMLflow()
    trace._mlflow = fake
    trace._root_span = _FakeSpan()

    with trace.operation_span("model_call (react_action)", "LLM", {"messages": []}) as span:
        trace.record_operation(span, {
            "type": "model_call", "model": "test-model",
            "input_tokens": 9, "output_tokens": 4, "response_text": "ok",
        })
    with trace.operation_span("tool_call: search", "TOOL", {"tool": "search", "arguments": {"q": "x"}}) as span:
        trace.record_operation(span, {
            "type": "tool_call", "tool": "search", "arguments": {"q": "x"},
            "result_chars": 12, "error": None,
        })

    assert [item[:2] for item in fake.started] == [
        ("model_call (react_action)", "LLM"), ("tool_call: search", "TOOL")
    ]
    model_span = fake.started[0][2]
    assert model_span.attributes["gen_ai.request.model"] == "test-model"
    assert model_span.attributes["gen_ai.usage.input_tokens"] == 9
    tool_span = fake.started[1][2]
    assert tool_span.attributes["tool.name"] == "search"
    assert tool_span.attributes["tool.result_chars"] == 12
    assert len(fake.closed) == 2
    trace.finish({})
