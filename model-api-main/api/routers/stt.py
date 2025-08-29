import os
import tempfile

import numpy as np
from fastapi import APIRouter, File, Form, UploadFile

from ..core.dependencies import get_model_service
from ..core.exceptions import InvalidFileError
from ..types import STTResponse

router = APIRouter(prefix="/stt", tags=["Speech-to-Text"])


@router.post("", response_model=STTResponse)
async def speech_to_text(
    file: UploadFile = File(...),  # noqa: B008
):
    """Преобразование речи в текст использованием faster-whisper VAD.

    - **file**: Аудиофайл для распознавания
    """
    if not file.filename:
        raise InvalidFileError("Файл не предоставлен")

    # Проверяем тип файла
    if not file.content_type or not file.content_type.startswith('audio/'):
        raise InvalidFileError()

    # Сохраняем загруженный файл
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    try:
        content = await file.read()
        temp_file.write(content)
        temp_file.close()

        # Обрабатываем аудио
        model_service = get_model_service()
        result = await model_service.speech_to_text(temp_file.name)

        return STTResponse(**result)

    finally:
        # Удаляем временный файл
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


@router.post("/data", response_model=STTResponse)
async def speech_data_to_text(
    audio_data: list[float],
):
    """Преобразование речи в текст использованием faster-whisper VAD.

    - **audio_data**: Аудиоданные для распознавания
    """
    # Обрабатываем аудио
    audio_array = np.array(audio_data, dtype=np.float32)
    model_service = get_model_service()
    result = await model_service.speech_to_text(audio_array)

    return STTResponse(**result)
