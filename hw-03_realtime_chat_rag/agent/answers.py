import json
from pathlib import Path

from agent.model_client import model_request

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def insufficient_evidence():
    return {
        "status": "insufficient_evidence",
        "answer": "В доступной документации NimbusDesk нет достаточных сведений, чтобы ответить на этот вопрос.",
        "sources": [],
    }


def answer_from_sources(question, matches, model_config):
    if not matches:
        return insufficient_evidence()

    prompt = (CONFIG_DIR / model_config["prompt_file"]).read_text(encoding="utf-8")
    fragments = [
        {"source": number, "title": match["title"], "text": match["text"]}
        for number, match in enumerate(matches, start=1)
    ]
    response = model_request("/chat/completions", model_config, "chat_model_env", {"messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps({"question": question, "fragments": fragments}, ensure_ascii=False)},
    ]})
    try:
        decision = json.loads(response["choices"][0]["message"]["content"])
        answer = decision["answer"]
        evidence = decision["evidence"]
    except (IndexError, KeyError, TypeError, ValueError):
        return insufficient_evidence()

    if not isinstance(answer, str) or not answer.strip() or not isinstance(evidence, list) or not evidence:
        return insufficient_evidence()

    sources = document_sources(matches, evidence)
    if sources is None:
        return insufficient_evidence()
    return {"status": "answered", "answer": answer.strip(), "sources": sources}


def document_sources(matches, evidence):
    if not isinstance(evidence, list):
        return None
    sources = {}
    for item in evidence:
        if not isinstance(item, dict):
            return None
        source = item.get("source")
        quote = item.get("quote")
        if type(source) is not int or not 1 <= source <= len(matches):
            return None
        match = matches[source - 1]
        if not isinstance(quote, str) or not quote.strip() or quote not in match["text"]:
            return None
        key = (match["document_id"], match["version"])
        sources[key] = {"document_id": key[0], "version": key[1]}

    return list(sources.values())
