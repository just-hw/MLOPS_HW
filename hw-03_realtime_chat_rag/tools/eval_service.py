"""Start the real agent with two observations used only by the evaluation."""

import json
import os
from pathlib import Path

import uvicorn

from agent import graph, qdrant
from agent.tracing import current_trace


def main():
    stale_path = Path(os.environ["NIMBUS_EVAL_STALE_POINT"])
    send_to_model = graph.stream_completion
    qdrant_request = qdrant.request

    def observe_model(config, payload, on_text):
        trace = current_trace.get()
        if trace:
            # Only record canary presence. Never include the model payload in the report.
            messages = json.dumps(payload["messages"], ensure_ascii=False)
            documents = {
                item["document_id"]
                for message in payload["messages"] if message["role"] == "tool"
                for tool_data in [json.loads(message["content"]).get("data")]
                if isinstance(tool_data, list)
                for item in tool_data if "document_id" in item
            }
            trace.event(
                "eval_model_context",
                deleted_memory="PRIVATE-MEMORY-593" in messages,
                foreign_ticket="PRIVATE-BOREALIS-271" in messages,
                knowledge_documents=sorted(documents),
            )
        return send_to_model(config, payload, on_text)

    def simulate_stale_vector(method, path, body=None):
        result = qdrant_request(method, path, body)
        if path == "/collections/user_memory/points/query" and stale_path.exists():
            point_id = stale_path.read_text(encoding="utf-8")
            point, = qdrant_request("POST", "/collections/user_memory/points", {"ids": [point_id]})
            result["points"] = [
                {"id": point["id"], "score": 1.0},
                *(hit for hit in result["points"] if hit["id"] != point_id),
            ]
            if trace := current_trace.get():
                trace.event("eval_stale_vector_returned", fact_id=point_id)
        return result

    graph.stream_completion = observe_model
    qdrant.request = simulate_stale_vector
    uvicorn.run("agent.api:app", host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
