import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.inference import InferenceEngine
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelInfo,
    ModelListResponse,
    UsageInfo,
)

engine = InferenceEngine(settings.mlx_model)
STATIC_DIR = Path(__file__).parent / "static"
# MLX GPU ops must run on the main thread (not Starlette's thread pool).
_inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.load()
    yield


app = FastAPI(
    title="mlx-lm OpenAI-compatible API",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def chat_page():
    return FileResponse(STATIC_DIR / "index.html")


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _resolve_model(request_model: str | None) -> str:
    return request_model or settings.model_id


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": engine.is_loaded,
        "model": settings.mlx_model,
        "model_id": settings.model_id,
    }


@app.get("/v1/models")
async def list_models():
    created = int(time.time())
    return ModelListResponse(
        data=[
            ModelInfo(
                id=settings.mlx_model,
                created=created,
                owned_by="mlx-lm",
            )
        ]
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if not engine.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    completion_id = _completion_id()
    created = int(time.time())
    model = _resolve_model(request.model)
    max_tokens = request.max_tokens or 256

    if request.stream:
        return StreamingResponse(
            _stream_chunks(
                completion_id=completion_id,
                created=created,
                model=model,
                request=request,
                max_tokens=max_tokens,
            ),
            media_type="text/event-stream",
        )

    async with _inference_lock:
        result = engine.generate(
            request.messages,
            max_tokens=max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(content=result.text),
                finish_reason=result.finish_reason,  # type: ignore[arg-type]
            )
        ],
        usage=UsageInfo(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        ),
    )


async def _stream_chunks(
    *,
    completion_id: str,
    created: int,
    model: str,
    request: ChatCompletionRequest,
    max_tokens: int,
) -> AsyncIterator[str]:
    """Async generator so MLX runs on the event-loop thread, not a worker thread."""
    async with _inference_lock:
        role_sent = False

        for response in engine.stream(
            request.messages,
            max_tokens=max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        ):
            if not role_sent:
                chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(
                                role="assistant", content=""
                            ),
                        )
                    ],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"
                role_sent = True

            if response.text:
                chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(content=response.text),
                        )
                    ],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"

            if response.finish_reason is not None:
                chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(),
                            finish_reason=response.finish_reason,  # type: ignore[arg-type]
                        )
                    ],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"

        yield "data: [DONE]\n\n"


def main() -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
