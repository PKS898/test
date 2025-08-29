from typing import Optional, TypedDict

from pydantic import BaseModel


class TranscribeAudio(TypedDict):
    text: str
    language: str

class TTSRequest(BaseModel):
    text: str
    speaker: str = "woman"

class STTResponse(BaseModel):
    text: str
    language: Optional[str] = None

