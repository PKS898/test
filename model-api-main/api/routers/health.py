from fastapi import APIRouter

from ..core.dependencies import get_model_service

router = APIRouter(tags=["Health"])


@router.get("/")
async def root():
    """Проверка статуса сервиса."""
    return {"status": "OK", "version": "2.0.0"}


@router.get("/health")
async def health_check():
    """Проверка здоровья сервиса."""
    model_service = get_model_service()
    return {
        "status": "healthy",
        "models_initialized": model_service.initialized,
        "device": model_service.device,
        "active_connections": 0  # TODO: Implement connection tracking
    }
