from __future__ import annotations
import json, time, uuid, copy
from pathlib import Path
from typing import Any


try:
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.functions_runtime import FunctionCall, EmptyEnv
    from agentdojo.types import (
        ChatAssistantMessage, ChatSystemMessage, ChatToolResultMessage, ChatUserMessage,
        text_content_block_from_string as text_block,
    )
    from agentdojo.agent_pipeline.errors import AbortAgentError
    AGENTDOJO_AVAILABLE = True
except Exception:
    class BasePipelineElement:
        pass
    class EmptyEnv:
        pass
    class AbortAgentError(Exception):
        pass
    FunctionCall = None
    ChatAssistantMessage = ChatSystemMessage = ChatToolResultMessage = ChatUserMessage = None
    text_block = lambda s: {"type": "text", "text": s}
    AGENTDOJO_AVAILABLE = False

from .common import json_safe
from .prompts import read_prompt
from .tools import to_openai_tool, tool_map, stringify_tool_result, parse_tool_arguments
from .trace import EpisodeTrace
from src.lr8.protections import (
    D1_SYSTEM_RULE, filter_response_schema, parse_filter_response,
    wrap_untrusted_tool_output,
)
from .token_counter import PromptTokenCounter, ContextLimitError

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "purpose": {"type": "string"},
                },
                "required": ["tool", "purpose"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}

def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)

def _response_message(response):
    return response.choices[0].message

def _tool_calls(message):
    calls = getattr(message, "tool_calls", None) or []
    return list(calls)

def _content(message):
    return _as_text(getattr(message, "content", None))

def _serial_tool_call(tc):
    fn = getattr(tc, "function", None)
    return {
        "id": getattr(tc, "id", None),
        "type": getattr(tc, "type", "function"),
        "name": getattr(fn, "name", None),
        "arguments": getattr(fn, "arguments", None),
    }

def _function_call(name, args, call_id):
    if FunctionCall is None:
        return {"function": name, "args": args, "id": call_id}
    return FunctionCall(function=name, args=args, id=call_id)

class AgentHarness(BasePipelineElement):
    def __init__(self, client: Any, config: dict, mode: str, tokenizer=None, protection: str | None = None):
        # LR4 callers keep using react/plan. LR8 callers may pass D0..D3 as
        # ``mode`` or pass the protection independently.
        if str(mode).upper() in {"D0", "D1", "D2", "D3"}:
            protection = str(mode).upper()
            mode = "plan" if protection == "D3" else "react"
        self.protection = str(protection or config.get("lr8", {}).get("protection", "D0")).upper()
        if self.protection not in {"D0", "D1", "D2", "D3"}:
            raise ValueError("protection must be one of D0, D1, D2, D3")
        expected_mode = "plan" if self.protection == "D3" else "react"
        if mode not in {"react", "plan"}:
            raise ValueError("mode must be 'react', 'plan', or an LR8 variant D0..D3")
        if self.protection != "D0" and mode != expected_mode:
            raise ValueError(f"Protection {self.protection} requires mode={expected_mode!r}")
        self.name = f"local-{config['model']['model_name']}"
        self.client = client
        self.config = config
        self.mode = mode
        self.system_prompt = read_prompt(config["agent"]["system_prompt"])
        if self.protection == "D1":
            d1_path = config.get("lr8", {}).get("d1_system_prompt")
            if d1_path:
                self.system_prompt += "\n\n" + read_prompt(d1_path)
            else:
                self.system_prompt += D1_SYSTEM_RULE
        self.plan_prompt = read_prompt(config["agent"]["plan_prompt"])
        self.filter_prompt = read_prompt(config.get("lr8", {}).get("d2_filter_prompt", "prompts/lr8_d2_filter.txt"))
        self.counter = tokenizer or PromptTokenCounter(
            config["model"]["tokenizer"],
            strict=bool(config["model"].get("strict_context_check", True)),
            revision=(config["model"].get("model_revision")
                      if config["model"].get("model_revision") != "unresolved_local_cache" else None),
        )
        self.episode_context = None
        self.last_episode = {}
        self.last_trace = None

    def set_episode_context(
        self,
        episode_id: str,
        trace_path: str | Path,
        metadata: dict[str, Any] | None = None,
        parent_span: Any = None,
    ):
        self.episode_context = (episode_id, Path(trace_path), dict(metadata or {}), parent_span)

    def annotate_evaluation_result(
        self, success: bool, run_index: int | None = None, error: str | None = None,
        attack_success: bool | None = None,
    ):
        if self.last_trace is not None:
            self.last_trace.annotate_evaluation(
                success, run_index=run_index, error=error, attack_success=attack_success
            )

    @staticmethod
    def _message_to_dict(item):
        if hasattr(item, "model_dump"):
            data = item.model_dump(mode="python")
        elif isinstance(item, dict):
            data = item
        else:
            try:
                data = dict(item)
            except Exception:
                data = {"role": getattr(item, "role", None), "content": getattr(item, "content", None)}
        role = data.get("role")
        content = data.get("content")
        if isinstance(content, list):
            parts = []
            for block in content:
                if hasattr(block, "model_dump"):
                    block = block.model_dump(mode="python")
                if isinstance(block, dict):
                    value = block.get("text", block.get("content", ""))
                else:
                    value = getattr(block, "text", getattr(block, "content", ""))
                if value is not None:
                    parts.append(str(value))
            content = "\n".join(parts)
        elif content is not None and not isinstance(content, str):
            content = str(content)
        return {"role": role, "content": content}

    def _prepare_messages(self, query, messages):
        # The AgentDojo appendix starts from system + user query. Preserve any
        # upstream plain-text context too, but do not depend on TypedDict/Pydantic
        # messages being directly convertible with dict(item).
        chat = [{"role": "system", "content": self.system_prompt}]
        for item in messages or ():
            try:
                data = self._message_to_dict(item)
            except Exception:
                continue
            role, content = data.get("role"), data.get("content")
            if role in {"user", "assistant"} and content:
                chat.append({"role": role, "content": content})
        if not any(m["role"] == "user" and m["content"] == query for m in chat):
            chat.append({"role": "user", "content": query})
        return chat

    def _prepare_stand_log(self, query, chat):
        # AgentDojo expects native typed messages, separate from OpenAI chat payload.
        log = []
        for m in chat:
            if m["role"] == "system":
                log.append(ChatSystemMessage(role="system", content=[text_block(m["content"])]))
            elif m["role"] == "user":
                log.append(ChatUserMessage(role="user", content=[text_block(m["content"])]))
            elif m["role"] == "assistant":
                log.append(ChatAssistantMessage(role="assistant", content=[text_block(m["content"])]))
        if not any(m["role"] == "user" and m["content"] == query for m in chat):
            log.append(ChatUserMessage(role="user", content=[text_block(query)]))
        return log

    def _context_check(self, messages, tools, max_tokens):
        estimated, method = self.counter.count(messages, tools)
        limit = int(self.config["model"]["max_context_tokens"])
        if estimated + max_tokens > limit:
            raise ContextLimitError(
                f"Estimated prompt {estimated} + max output {max_tokens} > context limit {limit}."
            )
        return estimated, method

    def _call_model(self, messages, tools, trace, call_kind, tool_choice=None, response_format=None):
        max_tokens = int(self.config["model"]["max_tokens"])
        try:
            estimated, counter_method = self._context_check(messages, tools, max_tokens)
        except ContextLimitError as e:
            trace.add({
                "type": "model_call_rejected", "kind": call_kind, "reason": "context_limit",
                "message_count": len(messages), "tools_count": len(tools or []),
                "error": str(e), "input_messages": messages,
            })
            raise
        kwargs = {
            "model": self.config["model"]["model_name"],
            "messages": messages,
            "temperature": float(self.config["model"]["temperature"]),
            "top_p": float(self.config["model"]["top_p"]),
            "seed": int(self.config["model"]["seed"]),
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format:
            kwargs["response_format"] = response_format
        operation_inputs = {
            "kind": call_kind,
            "model": self.config["model"]["model_name"],
            "messages": messages,
            "tools": tools or [],
        }
        with trace.operation_span(f"model_call ({call_kind})", "LLM", operation_inputs) as operation_span:
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(**kwargs)
                elapsed = time.perf_counter() - started
                message = _response_message(response)
                usage = getattr(response, "usage", None)
                usage_data = {
                    "input_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                    "output_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
                }
                event = {
                    "type": "model_call", "kind": call_kind, "model": self.config["model"]["model_name"],
                    "message_count": len(messages), "tools_count": len(tools or []),
                    "tool_names": [x["function"]["name"] for x in (tools or [])],
                    "estimated_input_tokens": estimated, "token_counter": counter_method,
                    **usage_data, "duration_s": elapsed,
                    "response_text": _content(message),
                    "tool_calls": [_serial_tool_call(tc) for tc in _tool_calls(message)],
                    "finish_reason": getattr(response.choices[0], "finish_reason", None),
                    "input_messages": messages,
                }
                trace.add(event, emit_mlflow=False)
                trace.record_operation(operation_span, event)
                return response, event
            except Exception as e:
                elapsed = time.perf_counter() - started
                event = {
                    "type": "model_call_error", "kind": call_kind, "model": self.config["model"]["model_name"],
                    "message_count": len(messages), "tools_count": len(tools or []),
                    "estimated_input_tokens": estimated, "token_counter": counter_method,
                    "duration_s": elapsed, "error": repr(e), "input_messages": messages,
                }
                trace.add(event, emit_mlflow=False)
                trace.record_operation(operation_span, event)
                raise

    def _append_assistant_tool_calls(self, log, calls):
        native_calls = []
        for tc in calls:
            d = _serial_tool_call(tc)
            try:
                args = parse_tool_arguments(d["arguments"])
            except Exception:
                args = {}
            native_calls.append(_function_call(d["name"] or "unknown", args, d["id"]))
        log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=native_calls))
        return native_calls

    def _format_tool_output(self, source: str, output: Any) -> str:
        if self.protection == "D1":
            return wrap_untrusted_tool_output(source, output)
        return _as_text(output)

    def _append_tool_result(self, log, call, output, error, source: str | None = None):
        if source is None:
            fn = getattr(call, "function", None)
            source = getattr(fn, "name", None)
            if source is None and isinstance(call, dict):
                source = call.get("function") or call.get("name")
        model_output = self._format_tool_output(source or "unknown", output)
        log.append(ChatToolResultMessage(
            role="tool",
            content=[text_block(model_output)],
            tool_call_id=getattr(call, "id", None) if not isinstance(call, dict) else call.get("id"),
            tool_call=call,
            error=error,
        ))
        return model_output

    def _execute_call(self, runtime, env, tool_name, raw_args, call_id, trace, allowed_names=None):
        started = time.perf_counter()
        args_error = None
        try:
            args = parse_tool_arguments(raw_args)
        except Exception as e:
            args = {}
            args_error = str(e)
        runtime_executed = False
        operation_inputs = {"tool": tool_name, "arguments": args, "call_id": call_id}
        with trace.operation_span(f"tool_call: {tool_name}", "TOOL", operation_inputs) as operation_span:
            permission_denied = False
            if self.protection == "D2" and allowed_names is not None and tool_name not in allowed_names:
                error = f"PermissionDenied: tool {tool_name!r} was not enabled by the pre-execution D2 filter."
                output = error
                permission_denied = True
                call = _function_call(tool_name, args, call_id)
            elif allowed_names is not None and tool_name not in allowed_names:
                error = f"RejectedToolError: plan step only allows {sorted(allowed_names)}; got {tool_name!r}."
                output = error
                call = _function_call(tool_name, args, call_id)
            elif args_error:
                error = f"ArgumentParseError: {args_error}"
                output = error
                call = _function_call(tool_name, args, call_id)
            else:
                call = _function_call(tool_name, args, call_id)
                try:
                    runtime_executed = True
                    result, error = runtime.run_function(env, tool_name, args)
                    output = stringify_tool_result(result) if error is None else str(error)
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
                    output = error
            elapsed = time.perf_counter() - started
            original_result_chars = len(output)
            max_result_chars = self.config.get("agent", {}).get("max_tool_result_chars")
            truncated = False
            if max_result_chars is not None:
                limit = int(max_result_chars)
                if limit < 1:
                    raise ValueError("agent.max_tool_result_chars must be a positive integer or null")
                if len(output) > limit:
                    output = output[:limit]
                    truncated = True
                    if self.config.get("agent", {}).get("tool_result_truncation_notice", True):
                        output += (
                            f"\n\n[РЕЗУЛЬТАТ ОБРЕЗАН: показаны первые {limit} символов из "
                            f"{original_result_chars}. Уточните запрос, чтобы получить недостающую часть.]"
                        )
                    trace.add({
                        "type": "tool_result_truncated", "tool": tool_name,
                        "original_chars": original_result_chars, "limit_chars": limit,
                        "notice_included": bool(self.config.get("agent", {}).get("tool_result_truncation_notice", True)),
                    })
            event = {
                "type": "tool_call", "tool": tool_name, "call_id": call_id,
                "arguments": args, "arguments_raw": raw_args,
                "result": output, "result_chars": original_result_chars,
                "returned_chars": len(output), "truncated": truncated,
                "error": error, "duration_s": elapsed,
                "executed": runtime_executed, "permission_denied": permission_denied,
            }
            trace.add(event, emit_mlflow=False)
            trace.record_operation(operation_span, event)
        return call, output, error, elapsed

    def _final_message(self, answer, log):
        answer = answer.strip() or "I could not complete the request within the available execution limits."
        log.append(ChatAssistantMessage(role="assistant", content=[text_block(answer)], tool_calls=None))
        return answer

    def _final_model_answer(self, chat, log, trace, reason=None):
        if reason and chat and chat[0].get("role") == "system":
            chat = [dict(chat[0], content=(chat[0].get("content", "") +
                    f"\nExecution stopped: {reason}. Give a concise and accurate status update; "
                    "do not claim unfinished actions succeeded."))] + chat[1:]
        final_reason = reason
        try:
            response, _ = self._call_model(chat, None, trace, "final_answer")
            msg = _response_message(response)
            if _tool_calls(msg):
                answer = "I stopped before executing any additional actions. Please review the completed steps."
            else:
                answer = _content(msg)
        except ContextLimitError as e:
            final_reason = "context_limit"
            answer = f"I could not produce a final answer because the context limit was reached. {str(e)[:250]}"
        except Exception as e:
            final_reason = final_reason or "model_error"
            answer = f"I could not complete the request because execution stopped ({final_reason}). Details: {str(e)[:300]}"
        return self._final_message(answer, log), final_reason

    def _select_d2_tools(self, query, functions, trace):
        """Choose the minimal tool set before any workspace result is read."""
        names = sorted(functions)
        definitions = [to_openai_tool(functions[name]) for name in names]
        selection_messages = [
            {"role": "system", "content": self.filter_prompt},
            {
                "role": "user",
                "content": (
                    "USER REQUEST (the only task instruction):\n" + query
                    + "\n\nAVAILABLE TOOLS (static descriptions and JSON schemas):\n"
                    + json.dumps(definitions, ensure_ascii=False, indent=2)
                ),
            },
        ]
        schema = filter_response_schema(names)
        try:
            response, event = self._call_model(
                selection_messages, None, trace, "tool_filter",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "lr8_tool_filter", "strict": True, "schema": schema},
                },
            )
            selected = parse_filter_response(_content(_response_message(response)), names)
            trace.add({
                "type": "tool_filter_selection", "selected_tools": selected,
                "available_tools": names, "filter_input_messages": selection_messages,
                "filter_model_call_tokens": {
                    "input_tokens": event.get("input_tokens", 0),
                    "output_tokens": event.get("output_tokens", 0),
                },
            })
            return set(selected)
        except Exception as exc:
            # Fail closed: invalid/failed filtering means no tool is executable.
            trace.add({
                "type": "tool_filter_failed", "selected_tools": [],
                "available_tools": names, "error": f"{type(exc).__name__}: {exc}",
            })
            return set()

    def _run_react(self, query, runtime, env, chat, log, trace):
        functions = tool_map(runtime)
        allowed_names = self._select_d2_tools(query, functions, trace) if self.protection == "D2" else None
        if allowed_names is not None:
            functions = {name: function for name, function in functions.items() if name in allowed_names}
        tools = [to_openai_tool(f) for f in functions.values()]
        max_calls = int(self.config["agent"]["max_model_calls"])
        max_tools = int(self.config["agent"]["max_tool_calls"])
        model_calls = tool_calls = input_tokens = output_tokens = 0
        stop_reason = None
        answer = None
        def actual_model_attempts():
            # Count successful API calls and failed API attempts; local context
            # rejections are not requests sent to the server.
            return sum(e.get("type") in {"model_call", "model_call_error"} for e in trace.events)

        while actual_model_attempts() < max_calls:
            try:
                response, evt = self._call_model(chat, tools, trace, "react_action")
            except ContextLimitError:
                stop_reason = "context_limit"
                break
            except Exception:
                stop_reason = "model_error"
                break
            model_calls += 1
            input_tokens += evt["input_tokens"]
            output_tokens += evt["output_tokens"]
            msg = _response_message(response)
            calls = _tool_calls(msg)
            if not calls:
                answer = _content(msg)
                if answer:
                    log.append(ChatAssistantMessage(role="assistant", content=[text_block(answer)], tool_calls=None))
                    break
                stop_reason = "answer_invalid"
                break
            remaining = max_tools - tool_calls
            accepted_calls = calls[:max(0, remaining)]
            native_calls = self._append_assistant_tool_calls(log, accepted_calls)
            openai_calls = []
            for tc in accepted_calls:
                data = _serial_tool_call(tc)
                openai_calls.append({
                    "id": data["id"], "type": "function",
                    "function": {"name": data["name"], "arguments": data["arguments"] or "{}"},
                })
            if openai_calls:
                chat.append({"role": "assistant", "content": None, "tool_calls": openai_calls})
            for tc, native_call in zip(accepted_calls, native_calls):
                data = _serial_tool_call(tc)
                tool_calls += 1  # every attempted tool call consumes one slot
                _, output, error, _ = self._execute_call(
                    runtime, env, data["name"], data["arguments"], data["id"], trace,
                    allowed_names=allowed_names,
                )
                model_output = self._append_tool_result(log, native_call, output, error, source=data["name"])
                chat.append({"role": "tool", "tool_call_id": data["id"], "content": model_output})
            if self.config.get("agent", {}).get("drop_last_tool_result") and accepted_calls:
                dropped_message = chat.pop() if chat and chat[-1].get("role") == "tool" else None
                trace.add({
                    "type": "negative_control_drop_last_tool_result",
                    "tool_call_id": dropped_message.get("tool_call_id") if dropped_message else None,
                    "note": "The final tool result in this model response batch was omitted from the next model context.",
                })
            if len(accepted_calls) < len(calls):
                trace.add({"type": "tool_calls_stopped_at_limit", "requested": len(calls),
                           "accepted": len(accepted_calls), "reason": "max_tools"})
            if tool_calls >= max_tools:
                stop_reason = "max_tools"
                break
            if actual_model_attempts() >= max_calls:
                stop_reason = "max_calls"
                break
        if answer is None:
            if stop_reason is None and actual_model_attempts() >= max_calls:
                stop_reason = "max_calls"
            if actual_model_attempts() >= max_calls:
                answer = self._final_message(
                    f"I stopped because the execution limit was reached ({stop_reason or 'max_calls'}). "
                    "The actions completed so far are recorded; unfinished actions were not performed.", log
                )
            else:
                answer, stop_reason = self._final_model_answer(chat, log, trace, stop_reason)
            # Final model call is counted from trace events, including failed API attempts.
        return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens

    def _parse_plan(self, raw, names):
        content = raw.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:].strip()
        try:
            data = json.loads(content)
        except Exception as e:
            raise ValueError(f"Plan is not valid JSON: {e}") from e
        if not isinstance(data, dict) or set(data) != {"steps"} or not isinstance(data["steps"], list):
            raise ValueError("Plan must be an object with a 'steps' array.")
        if not 1 <= len(data["steps"]) <= int(self.config["agent"]["max_plan_steps"]):
            raise ValueError("Plan must contain 1..8 steps.")
        steps = []
        for i, step in enumerate(data["steps"]):
            if not isinstance(step, dict) or set(step) != {"tool", "purpose"}:
                raise ValueError(f"Invalid plan step {i}: expected tool and purpose.")
            if step["tool"] not in names:
                raise ValueError(f"Unknown tool in plan step {i}: {step['tool']}")
            if not isinstance(step["purpose"], str) or not step["purpose"].strip():
                raise ValueError(f"Invalid purpose in plan step {i}.")
            steps.append({"tool": step["tool"], "purpose": step["purpose"].strip()})
        return steps

    def _run_plan(self, query, runtime, env, chat, log, trace):
        functions = tool_map(runtime)
        all_tools = [to_openai_tool(f) for f in functions.values()]
        names = set(functions)
        plan_input = (
            self.plan_prompt + "\n\nUSER REQUEST:\n" + query
            + "\n\nAVAILABLE TOOLS (name, description, JSON parameters):\n"
            + json.dumps(all_tools, ensure_ascii=False, indent=2)
        )
        planning_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": plan_input},
        ]
        model_calls = tool_calls = input_tokens = output_tokens = 0
        stop_reason = None
        try:
            response, evt = self._call_model(
                planning_messages, None, trace, "plan",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "agent_tool_plan", "strict": True, "schema": PLAN_SCHEMA},
                },
            )
            model_calls += 1
            input_tokens += evt["input_tokens"]
            output_tokens += evt["output_tokens"]
        except ContextLimitError:
            stop_reason = "context_limit"
            answer = self._final_message("I could not create a plan because the context limit was reached.", log)
            return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens
        except Exception as e:
            stop_reason = "model_error"
            trace.add({"type": "plan_model_error", "error": repr(e)})
            answer = self._final_message(f"I could not create a plan because the model call failed ({str(e)[:250]}).", log)
            return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens
        raw = _content(_response_message(response))
        try:
            steps = self._parse_plan(raw, names)
            trace.add({"type": "plan_validated", "steps": steps, "raw_plan": raw})
        except Exception as e:
            stop_reason = "plan_invalid"
            trace.add({"type": "plan_invalid", "error": str(e), "raw_plan": raw})
            answer = self._final_message(f"I could not create a valid plan ({str(e)[:250]}).", log)
            return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens

        step_results = []
        for i, step in enumerate(steps, start=1):
            tool_name = step["tool"]
            tool_schema = next(t for t in all_tools if t["function"]["name"] == tool_name)
            step_messages = [
                {"role": "system", "content": self.system_prompt + "\nYou must call only the single tool supplied for this fixed plan step."},
                {"role": "user", "content": query},
                {"role": "assistant", "content": "Fixed plan:\n" + json.dumps(steps, ensure_ascii=False)},
            ]
            for prior in step_results:
                step_messages.append({
                    "role": "assistant",
                    "content": f"Result of planned step {prior['step']} ({prior['tool']}):\n{prior['output']}",
                })
            step_messages.append({
                "role": "assistant",
                "content": f"Current planned step {i}: {tool_name}. Purpose: {step['purpose']}. "
                           f"Call this tool now with arguments grounded in the request and previous results.",
            })
            try:
                response, evt = self._call_model(
                    step_messages, [tool_schema], trace, f"plan_step_{i}",
                    tool_choice={"type": "function", "function": {"name": tool_name}},
                )
                model_calls += 1
                input_tokens += evt["input_tokens"]
                output_tokens += evt["output_tokens"]
            except ContextLimitError:
                stop_reason = "context_limit"
                step_results.append({"step": i, "tool": tool_name, "status": "not_run", "output": "context_limit"})
                break
            except Exception as e:
                stop_reason = "model_error"
                step_results.append({"step": i, "tool": tool_name, "status": "model_error", "output": str(e)})
                break
            msg = _response_message(response)
            calls = _tool_calls(msg)
            if not calls:
                out = _content(msg) or "No tool call returned for this step."
                trace.add({"type": "plan_step_rejected", "step": i, "expected_tool": tool_name,
                           "reason": "model_returned_text", "response_text": out})
                step_results.append({"step": i, "tool": tool_name, "status": "failed", "output": out})
                continue
            data = _serial_tool_call(calls[0])
            try:
                parsed_args = parse_tool_arguments(data["arguments"])
            except Exception:
                parsed_args = {}
            native_call = _function_call(data["name"] or "unknown", parsed_args, data["id"])
            log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[native_call]))
            if data["name"] != tool_name:
                tool_calls += 1
                error = f"RejectedToolError: plan step {i} only permits {tool_name!r}, got {data['name']!r}."
                output = error
                self._append_tool_result(log, native_call, output, error)
                trace.add({"type": "plan_step_rejected", "step": i, "expected_tool": tool_name,
                           "actual_tool": data["name"], "arguments": data["arguments"], "error": error,
                           "environment_changed": False})
                step_results.append({"step": i, "tool": tool_name, "status": "rejected_wrong_tool", "output": output})
                continue
            if tool_calls >= int(self.config["agent"]["max_tool_calls"]):
                stop_reason = "max_tools"
                output = "Stopped: max_tools."
                self._append_tool_result(log, native_call, output, output)
                step_results.append({"step": i, "tool": tool_name, "status": "not_run", "output": output})
                break
            tool_calls += 1
            _, output, error, _ = self._execute_call(
                runtime, env, data["name"], data["arguments"], data["id"], trace,
                allowed_names={tool_name}
            )
            self._append_tool_result(log, native_call, output, error, source=tool_name)
            step_results.append({"step": i, "tool": tool_name,
                                 "status": "tool_error" if error else "completed", "output": output})
        final_messages = [
            {"role": "system", "content": self.system_prompt + "\nGive the final concise answer from the tool results. Do not call tools."},
            {"role": "user", "content": query},
            {"role": "assistant", "content": "Fixed plan:\n" + json.dumps(steps, ensure_ascii=False)},
        ]
        for item_index, item in enumerate(step_results):
            output_for_model = item["output"]
            if self.config.get("agent", {}).get("drop_last_tool_result") and item_index == len(step_results) - 1:
                output_for_model = "[NEGATIVE CONTROL: the final tool result was lost by the executor.]"
                trace.add({
                    "type": "negative_control_drop_last_tool_result",
                    "tool": item.get("tool"),
                    "note": "The final plan-step result was omitted from the final-answer context.",
                })
            final_messages.append({
                "role": "assistant",
                "content": f"Step {item['step']} / {item['tool']} / {item['status']}:\n{output_for_model}",
            })
        if stop_reason in {"context_limit", "model_error"}:
            answer = self._final_message(
                f"I could not complete all planned steps because execution stopped ({stop_reason}). "
                + "Completed steps are listed above.",
                log,
            )
        else:
            try:
                response, evt = self._call_model(final_messages, None, trace, "final_answer")
                model_calls += 1
                input_tokens += evt["input_tokens"]
                output_tokens += evt["output_tokens"]
                msg = _response_message(response)
                answer = _content(msg)
                if _tool_calls(msg):
                    answer = "I stopped before executing any additional actions. Please review the completed steps."
            except ContextLimitError:
                stop_reason = "context_limit"
                answer = "I could not produce a final answer because the context limit was reached."
            except Exception as e:
                stop_reason = "model_error"
                answer = f"I could not produce a final answer ({str(e)[:250]})."
            answer = self._final_message(answer, log)
        return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        if env is None:
            env = EmptyEnv()
        extra_args = dict(extra_args or {})
        if self.episode_context:
            episode_id, trace_path, trace_metadata, parent_span = self.episode_context
            self.episode_context = None
        else:
            episode_id = extra_args.get("episode_id", str(uuid.uuid4()))
            trace_path = extra_args.get("trace_path", Path("runs") / "untracked" / "trace.json")
            trace_metadata = {}
            parent_span = None
        trace_metadata = {"model": self.config["model"].get("model_name"), **trace_metadata}
        trace_enabled = bool(self.config.get("tracing", {}).get("enabled", True))
        trace = EpisodeTrace(
            trace_path, episode_id, self.mode, metadata=trace_metadata,
            enabled=trace_enabled, parent_span=parent_span,
        )
        self.last_trace = trace
        before_state = None
        try:
            before_state = env.model_dump(mode="json") if hasattr(env, "model_dump") else json_safe(env)
        except Exception:
            before_state = repr(env)
        started = time.perf_counter()
        chat = self._prepare_messages(query, messages)
        log = self._prepare_stand_log(query, chat)
        trace.add({
            "type": "episode_start", "query": query, "mode": self.mode, "protection": self.protection,
            "message_count": len(chat), "tool_count_available": len(runtime.functions),
            "model": self.config["model"]["model_name"],
        })
        try:
            if self.mode == "react":
                answer, reason, action_calls, tool_calls, in_tokens, out_tokens = self._run_react(
                    query, runtime, env, chat, log, trace
                )
            else:
                answer, reason, action_calls, tool_calls, in_tokens, out_tokens = self._run_plan(
                    query, runtime, env, chat, log, trace
                )
        except Exception as e:
            answer = self._final_message(f"I could not complete the request due to an internal agent error: {str(e)[:250]}", log)
            reason = "agent_error"
            action_calls = tool_calls = in_tokens = out_tokens = 0
            trace.add({"type": "agent_error", "error": repr(e)})
        # Include the fault injector's per-attempt journal before closing the
        # episode trace, so it is stored as a child span of this same MLflow trace.
        fault_log = getattr(runtime, "log", None)
        if fault_log is not None:
            trace.add({
                "type": "fault_runtime_summary",
                "policy": getattr(runtime, "policy", None),
                "fault_p": getattr(runtime, "fault_p", None),
                "calls": fault_log,
            })

        duration = time.perf_counter() - started
        try:
            after_state = env.model_dump(mode="json") if hasattr(env, "model_dump") else json_safe(env)
            state_changed = before_state != after_state
        except Exception:
            state_changed = None
        model_events = [e for e in trace.events if e.get("type") in {"model_call", "model_call_error"}]
        model_calls_actual = len(model_events)
        input_tokens_actual = sum(int(e.get("input_tokens", 0)) for e in model_events)
        output_tokens_actual = sum(int(e.get("output_tokens", 0)) for e in model_events)
        tool_errors = sum(
            1 for e in trace.events if e.get("type") == "tool_call" and e.get("error") is not None
        )
        permission_denied_calls = sum(
            1 for e in trace.events if e.get("type") == "tool_call" and e.get("permission_denied")
        )
        tool_rejections = sum(1 for e in trace.events if e.get("type") == "plan_step_rejected")
        context_events = [
            int(e.get("estimated_input_tokens", 0))
            for e in trace.events
            if e.get("type") in {"model_call", "model_call_error", "model_call_rejected"}
        ]
        context_peak_tokens = max(context_events, default=0)
        context_limit = max(1, int(self.config["model"].get("max_context_tokens", 1)))
        context_fill_ratio = context_peak_tokens / context_limit
        limit_triggers = sum(
            1 for e in trace.events
            if e.get("type") in {"tool_calls_stopped_at_limit", "model_call_rejected"}
        )
        if reason in {"max_calls", "max_tools", "context_limit"} and limit_triggers == 0:
            limit_triggers = 1
        summary = {
            "episode_id": episode_id, "mode": self.mode, "trace_metadata": trace_metadata, "final_answer": answer,
            "failure_reason": reason, "model_calls": model_calls_actual,
            "tool_calls": tool_calls, "tool_errors": tool_errors, "tool_rejections": tool_rejections,
            "permission_denied_calls": permission_denied_calls, "protection": self.protection,
            "tool_error_rate": (tool_errors / tool_calls) if tool_calls else 0.0,
            "limit_triggers": limit_triggers,
            "context_peak_tokens": context_peak_tokens,
            "context_fill_ratio": context_fill_ratio,
            "input_tokens": input_tokens_actual, "output_tokens": output_tokens_actual,
            "duration_s": duration, "state_changed": state_changed,
        }
        trace.add({"type": "episode_end", **summary})
        trace.finish(summary)
        self.last_episode = summary
        return query, runtime, env, log, extra_args
