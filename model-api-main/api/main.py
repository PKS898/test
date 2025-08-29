import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .core.config import settings
from .core.dependencies import get_model_service
from .routers import health, stt, tts


class RemoveTrailingSlashMiddleware(BaseHTTPMiddleware):
    """Удаляет trailing slash из путей для предотвращения редиректов."""

    async def dispatch(self, request: Request, call_next):  # noqa: D102
        if request.url.path != "/" and request.url.path.endswith("/"):
            # Удаляем trailing slash
            path = request.url.path.rstrip("/")
            return RedirectResponse(url=path, status_code=307)

        response = await call_next(request)
        return response

# Создаем FastAPI приложение
app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    redirect_slashes=False  # Отключаем автоматические редиректы
)

# Добавляем middleware для обработки trailing slashes
app.add_middleware(RemoveTrailingSlashMiddleware)

# Добавляем CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=settings.CORS_METHODS,
    allow_headers=["*"],
)

# Инициализируем синглтон моделей при старте приложения
get_model_service()

# Подключаем роуты
app.include_router(health.router)
app.include_router(tts.router)
app.include_router(stt.router)

if __name__ == "__main__":
    uvicorn.run(
        "model_service:app",
        host="0.0.0.0",
        port=5000,
        reload=True,
        log_level="info"
    )
