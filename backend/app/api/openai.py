import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.config import settings
from app.services.ollama_client import OllamaError, ollama_client

router = APIRouter(prefix="/v1", tags=["openai"])


class ChatMessage(BaseModel):
    role: str
    content: str | None = None


class ChatCompletionsRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


class ChatChoice(BaseModel):
    index: int = 0
    message: dict[str, Any]
    finish_reason: str | None = "stop"


class ChatCompletionsResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _ollama_options(body: ChatCompletionsRequest) -> dict[str, Any] | None:
    options: dict[str, Any] = {}
    if body.temperature is not None:
        options["temperature"] = body.temperature
    if body.max_tokens is not None:
        options["num_predict"] = body.max_tokens
    return options or None


def _to_ollama_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    return [
        {"role": message.role, "content": message.content or ""}
        for message in messages
    ]


@router.get("/models")
async def list_models() -> dict[str, Any]:
    try:
        models = await ollama_client.list_models()
    except OllamaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    now = int(time.time())
    data = []
    for item in models:
        name = item.get("model") or item.get("name")
        if not name:
            continue
        data.append(
            {
                "id": name,
                "object": "model",
                "created": now,
                "owned_by": "ollama",
            }
        )
    return {"object": "list", "data": data}


@router.post("/chat/completions")
async def chat_completions(body: ChatCompletionsRequest):
    model = body.model or settings.default_model
    messages = _to_ollama_messages(body.messages)
    options = _ollama_options(body)

    if body.stream:
        return StreamingResponse(
            _stream_chat(model=model, messages=messages, options=options),
            media_type="text/event-stream",
        )

    try:
        result = await ollama_client.chat(
            model=model,
            messages=messages,
            options=options,
        )
    except OllamaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    message = result.get("message") or {}
    return ChatCompletionsResponse(
        id=_completion_id(),
        created=int(time.time()),
        model=model,
        choices=[
            ChatChoice(
                message={
                    "role": message.get("role", "assistant"),
                    "content": message.get("content", ""),
                },
                finish_reason="stop",
            )
        ],
    )


async def _stream_chat(
    *,
    model: str,
    messages: list[dict[str, Any]],
    options: dict[str, Any] | None,
) -> AsyncIterator[str]:
    completion_id = _completion_id()
    created = int(time.time())
    try:
        async for chunk in ollama_client.chat_stream(
            model=model,
            messages=messages,
            options=options,
        ):
            content = (chunk.get("message") or {}).get("content") or ""
            done = bool(chunk.get("done"))
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": content} if content else {},
                        "finish_reason": "stop" if done else None,
                    }
                ],
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if done:
                break
    except OllamaError as exc:
        error_payload = {"error": {"message": str(exc), "type": "ollama_error"}}
        yield f"data: {json.dumps(error_payload)}\n\n"
    yield "data: [DONE]\n\n"
