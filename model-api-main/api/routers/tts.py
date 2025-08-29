import os

from fastapi import APIRouter
from fastapi.responses import FileResponse

from ..core.config import settings
from ..core.dependencies import get_model_service
from ..core.exceptions import EmptyTextError, InvalidSpeakerError
from ..types import TTSRequest

router = APIRouter(prefix="/tts", tags=["Text-to-Speech"])


@router.post("", response_class=FileResponse)
async def text_to_speech(request: TTSRequest):
    """Преобразование текста в речь.

    - **text**: Текст для преобразования в речь
    - **speaker**: Голос диктора (men, woman, kid)
    """
    if not request.text.strip():
        raise EmptyTextError()

    if request.speaker not in settings.SPEAKER_MAP:
        raise InvalidSpeakerError(list(settings.SPEAKER_MAP.keys()))

    model_service = get_model_service()
    audio_path = await model_service.text_to_speech(request.text, request.speaker)

    def cleanup_file():
        """Безопасное удаление временного файла."""
        try:
            if os.path.exists(audio_path):
                os.unlink(audio_path)
        except Exception:
            pass  # Игнорируем ошибки удаления

    return FileResponse(
        audio_path,
        media_type="audio/wav",
        filename="speech.wav",
        background=cleanup_file
    )


@router.get("/speakers")
async def get_available_speakers():
    """Получить список доступных дикторов."""
    return {"speakers": list(settings.SPEAKER_MAP.keys())}
