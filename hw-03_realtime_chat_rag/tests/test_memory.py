import json
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import delete

from agent import api, graph, memory, qdrant
from nimbusdesk.models import ChatRequest, Dialog, MemoryFact
from nimbusdesk.storage import Session
from tests.test_agent_graph import call, decision, token_for


def test_chat_resolves_delete_reference_using_history_and_memory_search(monkeypatch):
    config = graph.load_config()
    config["memory"]["collection"] = f"test-memory-reference-{uuid4().hex}"
    monkeypatch.setattr(graph, "load_config", lambda: config)
    identity = {"tenant_id": "aurora", "user_id": "alice"}
    headers = {"Authorization": token_for("alice")}
    address = "Обращайся ко мне Капитан"
    other = "Предпочитаю инструкции списком"
    first = "Почему ты не обращаешься ко мне, как я просил?"
    followup = "Тогда удали этот факт"
    query = "Предпочитаемое имя или форма обращения"
    reminder = "Учту ваше предпочтение, Капитан."
    vectors = {address: [1, 0], other: [0, 1], first: [1, 0], followup: [-1, -1], query: [1, 0]}
    monkeypatch.setattr(memory, "embed", lambda texts, _: [vectors[text] for text in texts])
    facts = []
    dialog_id = None

    def model(endpoint, model_config, model_key, payload):
        messages = payload["messages"]
        if len(messages) == 2:
            assert json.loads(messages[-1]["content"])["saved_facts"][0]["text"] == address
            reply = decision(answer=reminder, status="answered_from_memory")
        else:
            assert messages[1:3] == [
                {"role": "user", "content": first}, {"role": "assistant", "content": reminder},
            ]
            assert json.loads(messages[3]["content"]) == {"question": followup, "saved_facts": []}
            if messages[-1]["role"] == "user":
                reply = {"tool_calls": [call("search_memory_facts", {"query": query})]}
            else:
                output = json.loads(messages[-1]["content"])
                assert output["status"] == "ok"
                if isinstance(output["data"], list):
                    assert output["data"] == [{"fact_id": str(facts[0]["fact_id"]), "text": address}]
                    reply = {"tool_calls": [call("delete_memory_fact", {
                        "fact_id": output["data"][0]["fact_id"], "request_quote": followup,
                    })]}
                else:
                    reply = decision(answer=None, status="insufficient_evidence")
        return {"choices": [{"message": reply}]}

    monkeypatch.setattr(graph, "model_request", model)
    try:
        for text in (address, other):
            facts.append(memory.save_fact(text, identity, config))
        with TestClient(api.app) as client:
            created = client.post("/dialogs", headers=headers)
            assert created.status_code == 201
            dialog_id = UUID(created.json()["dialog_id"])
            path = f"/dialogs/{dialog_id}/messages"
            previous = client.post(path, headers=headers, json={"message": first})
            assert previous.status_code == 201
            assert previous.json()["result"]["answer"] == reminder
            removed = client.post(path, headers=headers, json={"message": followup})
            assert removed.status_code == 201
            assert removed.json()["result"]["answer"] == "Окей, удалил факт."
            assert [event["name"] for event in removed.json()["result"]["tools"]] == [
                "search_memory_facts", "delete_memory_fact",
            ]
            remaining = {row["fact_id"] for row in memory.list_facts(identity)}
            assert facts[0]["fact_id"] not in remaining
            assert facts[1]["fact_id"] in remaining
    finally:
        with Session.begin() as db:
            db.execute(delete(ChatRequest).where(ChatRequest.dialog_id == dialog_id))
            db.execute(delete(Dialog).where(Dialog.dialog_id == dialog_id))
            db.execute(delete(MemoryFact).where(MemoryFact.fact_id.in_([fact["fact_id"] for fact in facts])))
        qdrant.request("DELETE", memory.collection_path(config))


def test_explicit_memory_is_relevant_private_and_revocable(monkeypatch):
    config = graph.load_config()
    config["memory"]["collection"] = f"test-memory-{uuid4().hex}"
    monkeypatch.setattr(api, "load_config", lambda: config)
    monkeypatch.setattr(graph, "load_config", lambda: config)
    preference = "Предпочитаю короткие инструкции в виде списка"
    question = "Какой формат инструкций мне удобен?"
    other_fact = "Интерфейс использую на английском"
    vectors = {preference: [1, 0], question: [1, 0], other_fact: [0, 1]}
    monkeypatch.setattr(memory, "embed", lambda texts, _: [vectors[text] for text in texts])
    observed = []

    def model(endpoint, model_config, model_key, payload):
        user = json.loads(payload["messages"][-1]["content"])
        assert user["question"] == question
        observed.append([fact["text"] for fact in user["saved_facts"]])
        if user["saved_facts"]:
            message = decision(answer="Короткие инструкции списком.", status="answered_from_memory")
        else:
            message = decision(answer=None, status="insufficient_evidence")
        return {"choices": [{"message": message}]}

    monkeypatch.setattr(graph, "model_request", model)
    alice = {"Authorization": token_for("alice")}
    anton = {"Authorization": token_for("anton")}
    path = memory.collection_path(config)
    created = []
    try:
        with TestClient(api.app) as client:
            assert client.get("/memory/facts").status_code == 401
            assert client.post("/memory/facts", headers=alice, json={
                "text": preference, "user_id": "anton",
            }).status_code == 422

            for text, headers in ((preference, alice), (other_fact, alice), (other_fact, anton)):
                response = client.post("/memory/facts", headers=headers, json={"text": text})
                assert response.status_code == 201, response.text
                created.append(response.json()["fact_id"])

            fact_url = f"/memory/facts/{created[0]}"
            assert created[0] in {fact["fact_id"] for fact in client.get("/memory/facts", headers=alice).json()}
            assert created[0] not in {fact["fact_id"] for fact in client.get("/memory/facts", headers=anton).json()}
            assert client.delete(fact_url, headers=anton).status_code == 404

            # Each request starts a new graph and sees only the authenticated user's facts.
            response = client.post("/chat", headers=alice, json={"message": question})
            assert response.json()["answer"] == "Короткие инструкции списком."
            response = client.post("/chat", headers=anton, json={"message": question})
            assert response.json()["status"] == "insufficient_evidence"
            assert observed == [[preference], []]

            request_qdrant = qdrant.request

            def fail_vector_deletion(method, path, body=None):
                if path.endswith("/points/delete?wait=true"):
                    raise RuntimeError("Qdrant unavailable during cleanup")
                return request_qdrant(method, path, body)

            with monkeypatch.context() as outage:
                outage.setattr(qdrant, "request", fail_vector_deletion)
                assert client.delete(fact_url, headers=alice).status_code == 503
                assert qdrant.request("POST", f"{path}/points", {"ids": [created[0]]})
                assert created[0] not in {
                    fact["fact_id"] for fact in client.get("/memory/facts", headers=alice).json()
                }
                response = client.post("/chat", headers=alice, json={"message": question})
                assert response.json()["status"] == "insufficient_evidence"
                assert observed[-1] == []

            assert client.delete(fact_url, headers=alice).status_code == 204
            assert qdrant.request("POST", f"{path}/points", {"ids": [created[0]]}) == []
    finally:
        with Session.begin() as db:
            db.execute(delete(MemoryFact).where(MemoryFact.fact_id.in_([UUID(fact_id) for fact_id in created])))
        if qdrant.request("GET", f"{path}/exists")["exists"]:
            qdrant.request("DELETE", path)



def test_chat_refreshes_memory_after_save_and_delete_in_the_same_request(monkeypatch):
    config = graph.load_config()
    config["memory"]["collection"] = f"test-chat-memory-{uuid4().hex}"
    monkeypatch.setattr(graph, "load_config", lambda: config)
    identity = {"tenant_id": "aurora", "user_id": "alice"}
    old_facts = ["Люблю короткие инструкции", "Читаю примеры", "Обычно использую Safari"]
    new_fact = "Я люблю более короткие и содержательные ответы"
    save_question = new_fact
    delete_question = "Забудь, что я люблю более короткие и содержательные ответы"
    vectors = {
        old_facts[0]: [9, 4], old_facts[1]: [8, 6], old_facts[2]: [5, 9],
        new_fact: [1, 0], save_question: [1, 0], delete_question: [1, 0],
    }
    embedding_inputs = []

    def embed(texts, _):
        embedding_inputs.extend(texts)
        return [vectors[text] for text in texts]

    monkeypatch.setattr(memory, "embed", embed)
    path = memory.collection_path(config)
    created = []

    def model(endpoint, model_config, model_key, payload):
        context = json.loads(payload["messages"][1]["content"])
        question = context["question"]
        matches = context["saved_facts"]
        texts = [fact["text"] for fact in matches]
        message = payload["messages"][-1]
        if message["role"] == "user":
            if question == save_question:
                assert texts == old_facts
                args = {"text": new_fact}
                reply = {"tool_calls": [call("save_memory_fact", args)]}
            else:
                assert texts == [new_fact, *old_facts[:2]]
                reply = {"tool_calls": [call("delete_memory_fact", {
                    "fact_id": matches[0]["fact_id"], "request_quote": question,
                })]}
        else:
            tool_result = json.loads(message["content"])
            assert tool_result["status"] == "ok"
            if question == save_question:
                created.append(tool_result["data"]["fact_id"])
                assert texts == [new_fact, *old_facts[:2]]
            else:
                assert texts == old_facts
            if question == save_question:
                reply = decision(answer=None, status="insufficient_evidence")
            else:
                reply = decision(answer="Память обновлена.", status="memory_updated")
        return {"choices": [{"message": reply}]}

    monkeypatch.setattr(graph, "model_request", model)
    try:
        for text in old_facts:
            created.append(str(memory.save_fact(text, identity, config)["fact_id"]))
        embedding_inputs.clear()

        saved = api.chat(api.ChatMessage(message=save_question), token_for("alice"))
        assert saved["status"] == "answered"
        assert saved["answer"] == "Окей, запомнил."
        assert saved["sources"] == []
        assert saved["tools"] == [{"name": "save_memory_fact", "cached": False, "status": "ok"}]
        assert embedding_inputs == [save_question, new_fact, save_question]
        assert {fact["text"] for fact in memory.list_facts(identity)}.issuperset([*old_facts, new_fact])

        removed = api.chat(api.ChatMessage(message=delete_question), token_for("alice"))
        assert removed["status"] == "answered"
        assert removed["answer"] == "Окей, удалил факт."
        assert removed["sources"] == []
        assert removed["tools"] == [{"name": "delete_memory_fact", "cached": False, "status": "ok"}]
        assert embedding_inputs[-2:] == [delete_question, delete_question]
        assert created[-1] not in {str(fact["fact_id"]) for fact in memory.list_facts(identity)}
    finally:
        with Session.begin() as db:
            db.execute(delete(MemoryFact).where(MemoryFact.fact_id.in_([UUID(fact_id) for fact_id in created])))
        if qdrant.request("GET", f"{path}/exists")["exists"]:
            qdrant.request("DELETE", path)
