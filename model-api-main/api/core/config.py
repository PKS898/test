import os
from typing import ClassVar, Dict, List


class Settings:
    """Конфигурация приложения."""

    # API настройки
    API_TITLE: str = "TTS/ASR"
    API_DESCRIPTION: str = "TTS/ASR yakut language"
    API_VERSION: str = "2.0.0"
    API_PORT: int = int(os.getenv("API_PORT", "5000"))
    GRPC_PORT: int = int(os.getenv("GRPC_PORT", "50051"))

    # CORS настройки
    CORS_ORIGINS: List[str] = os.getenv("CORS_ORIGINS", "*").split(",")
    CORS_METHODS: ClassVar[List[str]] = ["GET", "POST"]

    # HuggingFace настройки
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    # Storage настройки
    USE_S3: bool = os.getenv("USE_S3", "true").lower() == "true"
    
    # S3 настройки
    S3_ACCESS_KEY: str = os.getenv("S3_ACCESS_KEY", "")
    S3_SECRET_KEY: str = os.getenv("S3_SECRET_KEY", "")
    S3_ENDPOINT_URL: str = os.getenv(
        "S3_ENDPOINT_URL",
        "http://rook-ceph-rgw-ceph-objectstore.rook-ceph.svc.cluster.local"
    )
    S3_USE_SSL: bool = os.getenv("S3_USE_SSL", "false").lower() == "true"
    S3_REGION: str = os.getenv("S3_REGION", "ru-1")

    # Модели настройки 
    TTS_MODEL_DIR: str = os.getenv("TTS_MODEL_DIR", "tts_model")
    STT_MODEL_DIR: str = os.getenv("STT_MODEL_DIR", "stt_model") 
    SPEAKER_SAMPLES_DIR: str = os.getenv("SPEAKER_SAMPLES_DIR", "speaker_samples")
    
    # HuggingFace модели
    TTS_MODEL_NAME: str = os.getenv("TTS_MODEL_NAME", "lab-ii/coqui-xttsv2-sah")
    STT_MODEL_NAME: str = os.getenv("STT_MODEL_NAME", "lab-ii/whisper-large-v3-ctranslate2")

    # Спикеры
    SPEAKER_MAP: ClassVar[Dict[str, str]] = {
        "men": "men.wav",
        "woman": "woman.wav",
        "kid": "kid.wav",
    }

    def validate(self) -> None:
        """Валидация конфигурации."""
        if not self.HF_TOKEN:
            raise ValueError("HF_TOKEN environment variable is required")


settings = Settings()

