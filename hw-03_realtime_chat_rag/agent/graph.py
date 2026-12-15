import os
from dataclasses import dataclass, field
import json
from pathlib import Path
import tomllib
from typing import TypedDict

from fastapi import HTTPException
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from agent.answers import document_sources, insufficient_evidence
from agent.memory import MemoryMatch, VectorCleanupError, relevant_facts
from agent.execution import active
from agent.model_client import model_request, stream_completion
from agent.tools import TOOLS, model_tools
from agent.tracing import current_trace
from nimbusdesk.contracts import CurrentUser

CONFIG = Path(__file__).resolve().parents[1] / "config"
MEMORY_REPLIES = {
    "save_memory_fact": "Окей, запомнил.",
    "delete_memory_fact": "Окей, удалил факт.",
}
MEMORY_TOOLS = MEMORY_REPLIES.keys() | {"search_memory_facts"}
MEMORY_CHANGE_STATUSES = {"ok", "fact_deleted_cleanup_pending"}


@dataclass(frozen=True)
class RequestContext:
    user_id: str
    tenant_id: str
    authorization: str = field(repr=False)
    config: dict = field(repr=False)
    question: str

    @property
    def identity(self) -> CurrentUser:
        return {"user_id": self.user_id, "tenant_id": self.tenant_id}


class AgentState(TypedDict):
    messages: list[dict]
    question_index: int
    rounds: int
    trace: list[dict]
    seen: dict
    documents: list[dict]
    memory: list[MemoryMatch]
    saved_this_turn: tuple[str, ...]
    proposal: dict | None
    outcome: dict | None


def result(status, answer, sources=None):
    return {"status": status, "answer": answer, "sources": sources or []}


def limit_result():
    return result("limit_reached", "Достигнут лимит вызовов. Уточните вопрос или задайте его по частям.")


def access_response(trace, status=None):
    if any(
        event["name"] == "get_ticket" and event["status"] == "not_found_or_inaccessible"
        for event in trace
    ):
        return result("not_found_or_inaccessible", "Тикет не найден или недоступен вашему аккаунту.")
    if status == "access_denied" or any(event["status"] == "access_denied" for event in trace):
        return result("access_denied", "У вашего аккаунта нет доступа к этим данным.")
    return insufficient_evidence()


def final_answer(content, state):
    trace = state["trace"]
    def unanswered():
        reply = access_response(trace)
        if reply["status"] == "insufficient_evidence" and any(event["status"] == "tool_unavailable" for event in trace):
            return result("dependency_error", "Один из сервисов временно недоступен.")
        return reply

    try:
        decision = json.loads(content)
        status, evidence = decision["status"], decision["evidence"]
        answer = decision.get("answer")
    except (TypeError, ValueError, KeyError):
        return unanswered()

    if status in ("access_denied", "not_found_or_inaccessible") and evidence == []:
        return access_response(trace, status)

    # Подтверждение опирается на результат операции, а не на документы.
    memory_replies = dict.fromkeys(
        MEMORY_REPLIES[event["name"]]
        for event in trace
        if event["name"] in MEMORY_REPLIES and event["status"] in MEMORY_CHANGE_STATUSES
    )
    if memory_replies and (
        (status == "memory_updated" and evidence == [])
        or (status == "insufficient_evidence" and all(
            event["name"] in MEMORY_TOOLS and event["status"] in MEMORY_CHANGE_STATUSES for event in trace
        ))
    ):
        return result("answered", " ".join(memory_replies))
    if not isinstance(answer, str) or not answer.strip():
        return unanswered()
    if status == "needs_clarification":
        return result(status, answer.strip())
    if status == "answered_from_memory" and state["memory"] and evidence == []:
        return result("answered", answer.strip())
    if status == "answered" and any(
        event["status"] == "ok" and event["name"] not in MEMORY_TOOLS for event in trace
    ):
        sources = document_sources(state["documents"], evidence)
        search_attempted = any(
            event["name"] == "search_knowledge" and event["status"] in {"ok", "tool_unavailable"}
            for event in trace
        )
        if sources or (sources == [] and not search_attempted):
            return result(status, answer.strip(), sources)
    return unanswered()


def streamed_message(state, config, payload, execution):
    # Метаданные приходят первыми, чтобы проверить основания до показа текста.
    raw = ""
    metadata = None
    body = ""
    allowed = False

    def on_text(chunk):
        nonlocal raw, metadata, body, allowed
        if metadata is None:
            raw = (raw + chunk).lstrip()
            if "\n" not in raw:
                return
            header, chunk = raw.split("\n", 1)
            try:
                metadata = json.loads(header)
            except ValueError:
                metadata = {}
            if not isinstance(metadata, dict) or set(metadata) != {"status", "evidence"}:
                metadata = {}
                return
            probe = final_answer(json.dumps({**metadata, "answer": "probe"}), state)
            allowed = probe["answer"] == "probe" and state["proposal"] is None
        if metadata:
            body += chunk
            if allowed and chunk:
                execution.emit("text", {"delta": chunk})

    message = stream_completion(config, payload, on_text)
    if metadata:
        message["content"] = json.dumps({**metadata, "answer": body})
    return message

def orchestrate(state: AgentState, runtime: Runtime[RequestContext]):
    config = runtime.context.config
    payload = {
        "messages": state["messages"],
        "tools": model_tools(),
    }
    execution = active.get()
    request_trace = current_trace.get()
    if request_trace:
        request_trace.event("model_start", round=state["rounds"] + 1)
    if execution:
        execution.remaining()
        execution.emit("progress", {"phase": "model", "round": state["rounds"] + 1})
        message = streamed_message(state, config["model"], payload, execution)
    else:
        response = model_request("/chat/completions", config["model"], "chat_model_env", payload)
        try:
            message = response["choices"][0]["message"]
        except (TypeError, IndexError, KeyError) as error:
            raise RuntimeError("Некорректный ответ модели") from error
    try:
        calls = message.get("tool_calls") or []
    except (TypeError, IndexError, KeyError, AttributeError) as error:
        raise RuntimeError("Некорректный ответ модели") from error

    if request_trace:
        request_trace.event("model_result", tool_calls=len(calls))
    if not calls:
        return {"outcome": final_answer(message.get("content"), state)}
    limits = config["agent"]
    if state["rounds"] >= limits["max_rounds"] or len(state["trace"]) + len(calls) > limits["max_calls"]:
        return {"outcome": limit_result()}

    try:
        calls = [{
            "id": call["id"], "type": "function", "function": {
                "name": call["function"]["name"], "arguments": call["function"]["arguments"],
            },
        } for call in calls]
        if not all(isinstance(call["id"], str) and isinstance(call["function"]["name"], str) for call in calls):
            raise TypeError
    except (TypeError, KeyError) as error:
        raise RuntimeError("Некорректный вызов инструмента от модели") from error
    assistant_turn = {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
    # OpenRouter может потребовать эти данные для продолжения после вызова инструмента.
    if message.get("reasoning_details"):
        assistant_turn["reasoning_details"] = message["reasoning_details"]
    return {"messages": [*state["messages"], assistant_turn]}


def tool_error(code):
    return {"status": code}


def invoke_tool(tool, args, context):
    try:
        return {"status": "ok", "data": tool.result.validate_python(tool.run(args, context), strict=True)}
    except HTTPException as error:
        code = {
            401: "access_denied", 404: "not_found_or_inaccessible", 409: "conflict", 422: "invalid_arguments",
        }.get(error.status_code)
        return tool_error(code or "tool_unavailable")
    except VectorCleanupError:
        return tool_error("fact_deleted_cleanup_pending")
    except (RuntimeError, ValueError, KeyError, TypeError, SQLAlchemyError):
        return tool_error("tool_unavailable")


def user_message(question: str, memory: list[MemoryMatch]) -> dict:
    content = json.dumps({"question": question, "saved_facts": memory}, ensure_ascii=False)
    return {"role": "user", "content": content}


def execute(state: AgentState, runtime: Runtime[RequestContext]):
    context = runtime.context
    messages = state["messages"].copy()
    trace, seen = state["trace"].copy(), state["seen"].copy()
    documents, proposal = state["documents"].copy(), state["proposal"]
    memory = state["memory"]
    memory_changed = False
    saved_this_turn = list(state["saved_this_turn"])
    execution = active.get()
    request_trace = current_trace.get()
    for call in messages[-1]["tool_calls"]:
        name = call["function"]["name"]
        tool = TOOLS.get(name)
        safe_name = name if tool else "unknown_tool"
        if execution:
            execution.remaining()
            execution.emit("progress", {"phase": "tool", "name": safe_name})
        if request_trace:
            request_trace.event("tool_start", name=safe_name)
        event = {"name": name, "cached": False}
        if tool is None:
            output = tool_error("unknown_tool")
        else:
            try:
                args = tool.args.model_validate_json(call["function"]["arguments"])
            except (ValidationError, TypeError):
                output = tool_error("invalid_arguments")
            else:
                key = (name, args.model_dump_json())
                if key in seen:
                    count, output = seen[key]
                    if count >= context.config["agent"]["max_identical_calls"]:
                        trace.append({**event, "status": "repeat_limit"})
                        if request_trace:
                            request_trace.tool_result(safe_name, False, {"status": "repeat_limit"})
                        return {"trace": trace, "proposal": proposal, "outcome": limit_result()}
                    seen[key] = (count + 1, output)
                    event["cached"] = True
                else:
                    if name == "prepare_ticket" and proposal is not None:
                        output = tool_error("proposal_already_prepared")
                    else:
                        output = invoke_tool(tool, args, context)

                    if output["status"] == "ok" and name == "search_knowledge":
                        start = len(documents) + 1
                        documents.extend(output["data"])
                        output = {"status": "ok", "data": [
                            {"source": number, **document} for number, document in enumerate(output["data"], start)
                        ]}
                    elif output["status"] == "ok" and name == "prepare_ticket":
                        proposal = output["data"]
                    seen[key] = (1, output)

        if name == "search_memory_facts" and output["status"] == "ok":
            found = output["data"]
            found_ids = {fact["fact_id"] for fact in found}
            memory = [*found, *(fact for fact in memory if fact["fact_id"] not in found_ids)]
            memory = memory[:context.config["memory"]["top_k"]]
        if name in MEMORY_REPLIES and not event["cached"] and output["status"] in MEMORY_CHANGE_STATUSES:
            memory_changed = True
            if name == "save_memory_fact":
                saved_this_turn.append(output["data"]["fact_id"])
        trace.append({**event, "status": output["status"]})
        if request_trace:
            request_trace.tool_result(safe_name, event["cached"], output)
        if execution:
            execution.remaining()
            execution.emit("progress", {"phase": "tool_result", **trace[-1], "name": safe_name})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(output, ensure_ascii=False)})

    if memory_changed:
        memory = relevant_facts(
            context.question, context.identity, context.config, saved_this_turn=tuple(saved_this_turn),
        )
        messages[state["question_index"]] = user_message(context.question, memory)

    return {
        "messages": messages, "trace": trace, "seen": seen, "documents": documents, "proposal": proposal,
        "memory": memory, "saved_this_turn": tuple(saved_this_turn), "rounds": state["rounds"] + 1,
    }


def has_outcome(state: AgentState) -> bool:
    return state["outcome"] is not None


def build_graph():
    graph = StateGraph(AgentState, context_schema=RequestContext)

    graph.add_node("orchestrator", orchestrate)
    graph.add_node("executor", execute)

    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        has_outcome,
        {True: END, False: "executor"},
    )
    graph.add_conditional_edges(
        "executor",
        has_outcome,
        {True: END, False: "orchestrator"},
    )

    return graph.compile()


GRAPH = build_graph()


def load_config():
    return tomllib.loads((CONFIG / "app.toml").read_text(encoding="utf-8"))


def run_agent(question, identity, authorization, *, history=()):
    config = load_config()
    prompt = (CONFIG / config["agent"]["prompt_file"]).read_text(encoding="utf-8")
    if extra_prompt := os.environ.get("NIMBUS_AGENT_PROMPT_APPEND"):
        prompt += "\n" + (CONFIG / extra_prompt).read_text(encoding="utf-8")
    if active.get():
        prompt += (
            '\nФормат финального ответа: в первой строке только компактный JSON с полями status и evidence. '
            'После него перевод строки и обычный текст. Пример целого ответа без ссылок:\n'
            '{"status":"answered","evidence":[]}\nВаш тариф Team.\n'
            'Не добавляй поле answer, пустые строки или ограждение блока кода перед первой строкой.'
        )
    else:
        prompt += '\nФормат финального ответа: только JSON с полями status, evidence и answer.'
    request_trace = current_trace.get()
    if request_trace:
        request_trace.set_config(config, prompt)
        request_trace.event("memory_start")
    memory = relevant_facts(question, identity, config)
    if request_trace:
        request_trace.event("memory_result", count=len(memory))
    initial: AgentState = {
        "messages": [{"role": "system", "content": prompt}, *history, user_message(question, memory)],
        "question_index": len(history) + 1,
        "memory": memory, "saved_this_turn": (),
        "rounds": 0, "trace": [], "seen": {}, "documents": [], "proposal": None, "outcome": None,
    }
    context = RequestContext(identity["user_id"], identity["tenant_id"], authorization, config, question)
    try:
        state = GRAPH.invoke(initial, context=context, config={
            "recursion_limit": 2 * config["agent"]["max_rounds"] + 3,
        })
    except GraphRecursionError:
        return {**limit_result(), "tools": [], "proposal": None}

    outcome = state["outcome"]
    if state["proposal"] and outcome["status"] != "limit_reached":
        outcome = {**outcome, "status": "confirmation_required",
                   "answer": "Черновик готов. Проверьте его и отдельно подтвердите отправку."}
    return {**outcome, "tools": state["trace"], "proposal": state["proposal"]}
