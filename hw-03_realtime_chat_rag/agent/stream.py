import asyncio
import json
import logging
from time import monotonic

from agent import dialogs
from agent.execution import Execution, ExecutionStopped, active
from agent.graph import run_agent
from agent.tracing import ChatTrace, current_trace


logger = logging.getLogger(__name__)
FAILURES = {
    "timed_out": "Время обработки истекло. Попробуйте задать вопрос ещё раз.",
    "dependency_error": "Модель или один из сервисов временно недоступны. Повторите запрос позже.",
    "cancelled": "Запрос отменён после разрыва соединения.",
}


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_turn(request, request_id, question, identity, authorization, history, seconds, *, trace: ChatTrace | None = None):
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()
    preview = False

    def emit(event, data):
        nonlocal preview
        if event == "text":
            preview = preview or bool(data["delta"].strip())
            if trace:
                trace.text_ready(data["delta"])
        if event == "progress" and data["phase"] == "tool":
            preview = False
        loop.call_soon_threadsafe(events.put_nowait, (event, {"request_id": str(request_id), **data}))

    execution = Execution(seconds, emit)

    def work():
        marker = active.set(execution)
        trace_marker = current_trace.set(trace)
        result = None
        status = "dependency_error"
        try:
            execution.remaining()
            result = run_agent(question, identity, authorization, history=history)
            execution.remaining()
            status = "completed" if result["status"] != "dependency_error" else "dependency_error"
        except ExecutionStopped as error:
            status = error.status
        except Exception as error:
            try:
                execution.remaining()
            except ExecutionStopped as stopped:
                status = stopped.status
            else:
                logger.warning("Agent request %s failed: %s", request_id, type(error).__name__)
        finally:
            current_trace.reset(trace_marker)
            active.reset(marker)
            if status != "completed":
                result = None
            try:
                if trace and result and not preview:
                    trace.text_ready(result["answer"])
                turn = dialogs.finish_request(request_id, result, failure_status=status, trace=trace)
                status, result = turn["status"], turn["result"]
            except Exception:
                logger.error("Could not finalize agent request %s", request_id)
                status, result = "dependency_error", None
            if status == "completed" and not preview:
                emit("text", {"delta": result["answer"]})
            emit("done", {"status": status, "result": result, "message": FAILURES.get(status)})

    worker = asyncio.create_task(asyncio.to_thread(work))
    last_event = monotonic()
    try:
        yield sse("status", {"request_id": str(request_id), "status": "running"})
        while True:
            if await request.is_disconnected():
                break
            try:
                event, data = await asyncio.wait_for(events.get(), timeout=0.25)
            except TimeoutError:
                if monotonic() - last_event >= 2:
                    yield sse("heartbeat", {"request_id": str(request_id)})
                    last_event = monotonic()
                continue
            last_event = monotonic()
            yield sse(event, data)
            if event == "done":
                break
    finally:
        if not worker.done():
            execution.cancelled.set()
