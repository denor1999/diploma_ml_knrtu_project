from fastapi import APIRouter

from app.services.ollama_client import ollama_client

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, object]:
    ollama_ok = await ollama_client.health()
    return {
        "status": "ok" if ollama_ok else "degraded",
        "ollama": "ok" if ollama_ok else "unavailable",
    }
