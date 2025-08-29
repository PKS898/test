"""Зависимости приложения."""

from ..services.model_service import ModelService

# Глобальный синглтон сервиса моделей
_model_service_instance: ModelService | None = None


def get_model_service() -> ModelService:
    """Получить единственный экземпляр ModelService (singleton pattern)."""
    global _model_service_instance

    if _model_service_instance is None:
        _model_service_instance = ModelService()
        # Инициализируем модели при первом обращении
        _model_service_instance.initialize()

    return _model_service_instance


def reset_model_service() -> None:
    """Сбросить экземпляр ModelService (для тестов)."""
    global _model_service_instance
    _model_service_instance = None
