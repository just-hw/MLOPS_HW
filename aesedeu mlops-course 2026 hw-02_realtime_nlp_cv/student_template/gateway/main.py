"""FastAPI gateway for Triton and vLLM inference."""
from __future__ import annotations
import os

from prometheus_fastapi_instrumentator import Instrumentator

import jwt
import httpx
import json

from fastapi import Depends, FastAPI, HTTPException, File, UploadFile, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import JSONResponse, StreamingResponse

from contextlib import asynccontextmanager

from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.background import BackgroundTask


from vision import preprocess_image

IMAGENET_CLASSES = (
    Path(__file__).with_name("imagenet_classes.txt")
    .read_text(encoding="utf-8")
    .splitlines()
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=3.0),
    ) as client:
        app.state.http_client = client
        yield


app = FastAPI(title="Real-time Inference Gateway", lifespan=lifespan)
bearer = HTTPBearer(auto_error=False)

Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def require_jwt(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> None:
    unauthorized = HTTPException(
        status_code=401,
        detail="Invalid or missing Bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None:
        raise unauthorized

    try:
        jwt.decode(
            credentials.credentials,
            os.environ["JWT_SECRET"],
            algorithms=["HS256"],
        )
    except jwt.InvalidTokenError:
        raise unauthorized from None


@app.get("/info", dependencies=[Depends(require_jwt)])
def info() -> dict:
    return {
        "student": {
            "name": os.environ["STUDENT_NAME"],
            "email": os.environ["STUDENT_EMAIL"],
        },
        "models": {
            "vision": os.environ["CV_MODEL"],
            "llm": os.environ["LLM_MODEL"],
        },
        "gpu": os.environ["GPU_NAME"],
        "version": "1.0",
    }


@app.get("/triton/health")
async def triton_health() -> JSONResponse:
    triton_url = os.environ["TRITON_URL"].rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{triton_url}/v2/health/ready")
        ready = response.status_code == 200
    except httpx.RequestError:
        ready = False

    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "backend": "triton",
            "ready": ready,
            "model": os.environ["CV_MODEL"],
        },
    )


@app.get("/vllm/health")
async def vllm_health(request: Request) -> JSONResponse:
    vllm_url = os.environ["VLLM_URL"].rstrip("/")
    models = []
    try:
        response = await request.app.state.http_client.get(f"{vllm_url}/models", timeout=2.0)
        response.raise_for_status()
        records = response.json()["data"]
        if not isinstance(records, list):
            raise ValueError("Invalid vLLM model list")
        models = [record["id"] for record in records]
        if any(not isinstance(model, str) for model in models):
            raise ValueError("Invalid vLLM model ID")
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        models = []

    ready = os.environ["LLM_MODEL"] in models
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"backend": "vllm", "ready": ready, "models": models},
    )


async def fetch_metrics(request: Request, target: str) -> Response:
    try:
        response = await request.app.state.http_client.get(os.environ[target], timeout=3.0)
        response.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Backend metrics unavailable") from None

    return Response(content=response.content, media_type="text/plain")


@app.get("/metrics/triton")
async def triton_metrics(request: Request) -> Response:
    return await fetch_metrics(request, "TRITON_METRICS_URL")


@app.get("/metrics/vllm")
async def vllm_metrics(request: Request) -> Response:
    return await fetch_metrics(request, "VLLM_METRICS_URL")


@app.get("/metrics/node")
async def node_metrics(request: Request) -> Response:
    return await fetch_metrics(request, "NODE_METRICS_URL")

def read_image(file) -> np.ndarray:
    with Image.open(file) as image:
        return preprocess_image(image)


@app.post("/vision", dependencies=[Depends(require_jwt)])
async def classify_image(file: UploadFile = File(...)) -> dict:
    try:
        tensor = await run_in_threadpool(read_image, file.file)
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Invalid image") from None

    model = os.environ["CV_MODEL"]
    triton_url = os.environ["TRITON_URL"].rstrip("/")
    tensor_bytes = tensor.astype("<f4", copy=False).tobytes()
    request_header = json.dumps({
        "inputs": [{
            "name": "INPUT__0",
            "datatype": "FP32",
            "shape": list(tensor.shape),
            "parameters": {"binary_data_size": len(tensor_bytes)},
        }],
        "outputs": [{
            "name": "OUTPUT__0",
            "parameters": {"binary_data": False},
        }],
    }).encode("utf-8")

    started = perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.post(
                f"{triton_url}/v2/models/{model}/infer",
                headers={
                    "Content-Type": "application/octet-stream",
                    "Inference-Header-Content-Length": str(len(request_header)),
                },
                content=request_header + tensor_bytes,
            )
            response.raise_for_status()

        logits = np.asarray(
            response.json()["outputs"][0]["data"], dtype=np.float32
        ).reshape(-1)
        if logits.size != len(IMAGENET_CLASSES) or not np.isfinite(logits).all():
            raise ValueError("Invalid Triton logits")
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Triton inference failed") from None

    latency_ms = (perf_counter() - started) * 1000
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    top_ids = np.argsort(scores)[-5:][::-1]

    return {
        "model": model,
        "predictions": [
            {"class_id": int(i), "label": IMAGENET_CLASSES[i], "score": float(scores[i])}
            for i in top_ids
        ],
        "latency_ms": latency_ms,
    }


@app.post("/chat", dependencies=[Depends(require_jwt)])
async def chat(request: Request) -> Response:
    try:
        payload = await request.json()
    except ValueError:
        raise HTTPException(400, "Invalid JSON") from None

    if not isinstance(payload, dict):
        raise HTTPException(400, "Expected a JSON object")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(400, "messages must be a non-empty list")

    stream = payload.setdefault("stream", True)
    if not isinstance(stream, bool):
        raise HTTPException(400, "stream must be a boolean")

    payload["model"] = os.environ["LLM_MODEL"]
    url = f'{os.environ["VLLM_URL"].rstrip("/")}/chat/completions'
    client = request.app.state.http_client

    try:
        upstream_request = client.build_request("POST", url, json=payload)
    except ValueError:
        raise HTTPException(400, "Invalid request data") from None

    try:
        upstream = await client.send(upstream_request, stream=stream)
    except httpx.RequestError:
        raise HTTPException(502, "vLLM unavailable") from None

    if upstream.status_code != 200:
        await upstream.aclose()
        if 400 <= upstream.status_code < 500:
            raise HTTPException(400, "vLLM rejected the request")
        raise HTTPException(502, "vLLM inference failed")

    if not stream:
        return Response(upstream.content, media_type="application/json")

    return StreamingResponse(
        upstream.aiter_bytes(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
        background=BackgroundTask(upstream.aclose),
    )
