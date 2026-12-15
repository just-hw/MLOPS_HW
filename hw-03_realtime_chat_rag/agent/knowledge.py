import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import tomllib
from uuid import NAMESPACE_URL, uuid5

from agent import qdrant
from agent.answers import answer_from_sources
from agent.embeddings import embed

ROOT = Path(__file__).resolve().parents[1]


def split_text(text, max_chars, overlap_words):
    if max_chars < 1:
        raise ValueError("chunk_chars должен быть больше нуля")
    if overlap_words < 0:
        raise ValueError("chunk_overlap_words должен быть неотрицательным")

    words = list(re.finditer(r"\S+", text))
    if any(word.end() - word.start() > max_chars for word in words):
        raise ValueError("В документе есть слово длиннее chunk_chars")

    start = 0
    while start < len(words):
        start_char = words[start].start()
        end = start + 1
        while end < len(words) and words[end].end() - start_char <= max_chars:
            end += 1
        yield text[start_char:words[end - 1].end()]

        if end == len(words):
            break

        # Сокращаем перекрытие, если иначе в следующий фрагмент не войдёт новое слово.
        start = max(start + 1, end - overlap_words)
        while words[end].end() - words[start].start() > max_chars:
            start += 1


def load_chunks(lines, max_chars, overlap_words):
    seen = set()
    for line in lines:
        if not line.strip():
            continue
        document = json.loads(line)
        if document["scope"] != "public" or document["status"] != "current":
            continue
        document_id = document["document_id"]
        if document_id in seen:
            raise ValueError(f"Несколько действующих версий документа {document_id}")
        seen.add(document_id)
        pieces = split_text(document["text"], max_chars, overlap_words)
        for chunk_id, text in enumerate(pieces, start=1):
            yield {
                "document_id": document_id,
                "version": document["version"],
                "chunk_id": chunk_id,
                "title": document["title"],
                "text": text,
            }


def index(chunks, config):
    if not chunks:
        raise ValueError("В корпусе нет текста действующих публичных документов")
    model_config = config["model"]
    model = os.environ.get(model_config["embedding_model_env"])
    base_url = os.environ.get(model_config["base_url_env"], "").rstrip("/")
    alias = config["retrieval"]["collection"]
    snapshot = json.dumps([base_url, model, chunks], sort_keys=True, ensure_ascii=False)
    collection = f"{alias}-{sha256(snapshot.encode()).hexdigest()[:24]}"
    aliases = qdrant.request("GET", "/aliases")["aliases"]
    if any(entry["alias_name"] == alias and entry["collection_name"] == collection for entry in aliases):
        return {"collection": collection, "chunks": len(chunks), "indexed": False}

    texts = [f"{chunk['title']}\n{chunk['text']}" for chunk in chunks]
    vectors = embed(texts, model_config)
    path = f"/collections/{collection}"
    qdrant.ensure_collection(path, len(vectors[0]))

    points = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        key = json.dumps([chunk["document_id"], chunk["version"], chunk["chunk_id"]])
        points.append({"id": str(uuid5(NAMESPACE_URL, key)), "vector": vector, "payload": chunk})

    qdrant.request("PUT", f"{path}/points?wait=true", {"points": points})
    qdrant.request("POST", "/collections/aliases", {"actions": [
        {"delete_alias": {"alias_name": alias}},
        {"create_alias": {"alias_name": alias, "collection_name": collection}},
    ]})
    return {"collection": collection, "chunks": len(chunks), "indexed": True}


def search(question, config):
    vector, = embed([question], config["model"])
    retrieval = config["retrieval"]
    result = qdrant.request("POST", f"/collections/{retrieval['collection']}/points/query", {
        "query": vector, "limit": retrieval["top_k"], "with_payload": True,
    })
    return [{"score": point["score"], **point["payload"]} for point in result["points"]]


def main():
    parser = argparse.ArgumentParser(description="Импорт корпуса и поиск по базе знаний")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("chunks", "index"):
        cmd = commands.add_parser(command)
        cmd.add_argument("--file", default=str(ROOT / "data/knowledge.jsonl"), help="Полный корпус JSONL. '-' читает stdin.")
    for command in ("search", "answer"):
        commands.add_parser(command).add_argument("question")
    args = parser.parse_args()
    with (ROOT / "config/app.toml").open("rb") as file:
        config = tomllib.load(file)

    try:
        if args.command in {"search", "answer"}:
            if not args.question.strip():
                raise ValueError("Введи вопрос")
            result = search(args.question, config)
            if args.command == "answer":
                result = answer_from_sources(args.question, result, config["model"])
        else:
            retrieval = config["retrieval"]
            max_chars = retrieval["chunk_chars"]
            overlap_words = retrieval["chunk_overlap_words"]
            if args.file == "-":
                chunks = list(load_chunks(sys.stdin, max_chars, overlap_words))
            else:
                with Path(args.file).open(encoding="utf-8") as file:
                    chunks = list(load_chunks(file, max_chars, overlap_words))
            result = chunks if args.command == "chunks" else index(chunks, config)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
