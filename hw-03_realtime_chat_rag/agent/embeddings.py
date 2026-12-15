from agent.model_client import model_request


def embed(texts, model_config):
    response = model_request("/embeddings", model_config, "embedding_model_env", {"input": texts})
    items = sorted(response["data"], key=lambda item: item["index"])
    if [item["index"] for item in items] != list(range(len(texts))):
        raise RuntimeError("Сервис эмбеддингов вернул неверное число или индексы векторов")
    vectors = [item["embedding"] for item in items]
    if not vectors[0] or any(len(vector) != len(vectors[0]) for vector in vectors):
        raise RuntimeError("Сервис эмбеддингов вернул векторы разной или нулевой длины")
    return vectors
