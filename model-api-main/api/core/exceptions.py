from fastapi import HTTPException


class ModelInitializationError(HTTPException):
    """Ошибка инициализации модели."""

    def __init__(self, detail: str):
        super().__init__(status_code=500, detail=detail)


class TTSGenerationError(HTTPException):
    """Ошибка генерации речи."""

    def __init__(self, detail: str):
        super().__init__(status_code=500, detail=detail)


class STTTranscriptionError(HTTPException):
    """Ошибка транскрибации речи."""

    def __init__(self, detail: str):
        super().__init__(status_code=500, detail=detail)


class InvalidSpeakerError(HTTPException):
    """Ошибка неизвестного диктора."""

    def __init__(self, available_speakers: list):
        super().__init__(
            status_code=400,
            detail=f"Неизвестный диктор. Доступные: {available_speakers}"
        )


class InvalidFileError(HTTPException):
    """Ошибка неверного файла."""

    def __init__(self, detail: str = "Файл должен быть аудиофайлом"):
        super().__init__(status_code=400, detail=detail)


class EmptyTextError(HTTPException):
    """Ошибка пустого текста."""

    def __init__(self):
        super().__init__(status_code=400, detail="Текст не предоставлен")
