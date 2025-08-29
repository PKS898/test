import fcntl
import os
import shutil
import site
import tempfile
import time

import numpy as np
import torch
from faster_whisper import WhisperModel
from huggingface_hub import login
from TTS.utils.synthesizer import Synthesizer

from ..core.config import settings
from ..core.exceptions import (
    ModelInitializationError,
    STTTranscriptionError,
    TTSGenerationError,
)
from ..core.performance import measure_time
from ..logger import logger
from ..s3 import huggingmirror_to_local, download_from_huggingface
from ..types import TranscribeAudio


class ModelService:
    """Сервис для работы моделями TTS и STT."""

    def __init__(self):
        self._tts_model: Synthesizer = None
        self._whisper_model: WhisperModel = None
        self.initialized = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _get_tts_model(self):
        """Загрузить и инициализировать TTS модель."""
        os.makedirs(settings.TTS_MODEL_DIR, exist_ok=True)
        
        # Файл-маркер для проверки загрузки
        marker_file = os.path.join(settings.TTS_MODEL_DIR, ".download_complete")
        lock_file = os.path.join(settings.TTS_MODEL_DIR, ".download.lock")
        
        # Создаем lock файл для синхронизации
        os.makedirs(os.path.dirname(lock_file), exist_ok=True)
        
        with open(lock_file, 'w') as lock:
            while True:
                try:
                    # Пытаемся получить эксклюзивную блокировку
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    
                    # Проверяем, не загружена ли уже модель
                    if not os.path.exists(marker_file):
                        if settings.USE_S3:
                            logger.info(f"Воркер {os.getpid()}: Загружаю TTS модель из S3...")
                            huggingmirror_to_local(
                                settings.TTS_MODEL_NAME,
                                "s3://model-bucket/",
                                local_path=settings.TTS_MODEL_DIR
                            )
                        else:
                            logger.info(f"Воркер {os.getpid()}: Загружаю TTS модель {settings.TTS_MODEL_NAME} из HuggingFace...")
                            download_from_huggingface(
                                settings.TTS_MODEL_NAME,
                                local_path=settings.TTS_MODEL_DIR,
                                token=settings.HF_TOKEN
                            )
                        # Создаем маркер успешной загрузки
                        with open(marker_file, 'w') as f:
                            f.write(str(os.getpid()))
                    else:
                        logger.info(f"Воркер {os.getpid()}: TTS модель уже загружена")
                    
                    # Освобождаем блокировку
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                    break
                    
                except BlockingIOError:
                    # Другой процесс загружает, ждем
                    logger.info(f"Воркер {os.getpid()}: Жду завершения загрузки TTS модели...")
                    time.sleep(2)

        # Патчим файл токенизатора
        model_subdir = f"/models--{settings.TTS_MODEL_NAME.replace('/', '--')}/"
        src = os.path.join(
            settings.TTS_MODEL_DIR + model_subdir,
            'tokenizer.py'
        )
        dst = os.path.join(
            site.getsitepackages()[0],
            'TTS', 'tts', 'layers', 'xtts'
        )
        shutil.copy(src, dst)

        return Synthesizer(
            model_dir=settings.TTS_MODEL_DIR + model_subdir
        ).to(self.device)

    def _get_stt_model(self):
        """Загрузить и инициализировать STT модель."""
        os.makedirs(settings.STT_MODEL_DIR, exist_ok=True)
        
        # Файл-маркер для проверки загрузки
        marker_file = os.path.join(settings.STT_MODEL_DIR, ".download_complete")
        lock_file = os.path.join(settings.STT_MODEL_DIR, ".download.lock")
        
        # Создаем lock файл для синхронизации
        os.makedirs(os.path.dirname(lock_file), exist_ok=True)
        
        with open(lock_file, 'w') as lock:
            while True:
                try:
                    # Пытаемся получить эксклюзивную блокировку
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    
                    # Проверяем, не загружена ли уже модель
                    if not os.path.exists(marker_file):
                        if settings.USE_S3:
                            logger.info(f"Воркер {os.getpid()}: Загружаю STT модель из S3...")
                            huggingmirror_to_local(
                                settings.STT_MODEL_NAME,
                                "s3://model-bucket/",
                                local_path=settings.STT_MODEL_DIR
                            )
                        else:
                            logger.info(f"Воркер {os.getpid()}: Загружаю STT модель {settings.STT_MODEL_NAME} из HuggingFace...")
                            download_from_huggingface(
                                settings.STT_MODEL_NAME,
                                local_path=settings.STT_MODEL_DIR,
                                token=settings.HF_TOKEN
                            )
                        # Создаем маркер успешной загрузки
                        with open(marker_file, 'w') as f:
                            f.write(str(os.getpid()))
                    else:
                        logger.info(f"Воркер {os.getpid()}: STT модель уже загружена")
                    
                    # Освобождаем блокировку
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                    break
                    
                except BlockingIOError:
                    # Другой процесс загружает, ждем
                    logger.info(f"Воркер {os.getpid()}: Жду завершения загрузки STT модели...")
                    time.sleep(2)

        model_subdir = f"/models--{settings.STT_MODEL_NAME.replace('/', '--')}"
        return WhisperModel(
            settings.STT_MODEL_DIR + model_subdir,
            device=self.device,
            compute_type="float16" if self.device == "cuda" else "int8",
            cpu_threads=8 if self.device == "cpu" else 0,  # Увеличено для лучшей производительности
            num_workers=2,  # Увеличено для параллельной обработки
        )

    def initialize(self):
        """Инициализировать модели."""
        if self.initialized:
            return True

        try:
            settings.validate()
            logger.info("Инициализация моделей (единственный раз)...")

            # Создаем необходимые директории c правильными правами
            cache_dirs = [
                os.path.expanduser("~/.cache"),
                os.path.expanduser("~/.config"),
                os.path.expanduser("~/.local"),
                settings.TTS_MODEL_DIR,
                settings.STT_MODEL_DIR,
                settings.SPEAKER_SAMPLES_DIR
            ]

            for cache_dir in cache_dirs:
                os.makedirs(cache_dir, exist_ok=True)
                logger.debug(f"Создана директория: {cache_dir}")

            login(settings.HF_TOKEN)

            self._tts_model = self._get_tts_model()
            self._whisper_model = self._get_stt_model()

            # Прогрев моделей для ускорения первых запросов
            logger.info("🔥 Прогрев моделей...")
            self._warmup_models()

            self.initialized = True
            logger.info(f"✅ Модели TTS и STT успешно загружены и прогреты на устройство: {self.device}")
            return True
        except Exception as e:
            logger.error(f"Ошибка входа или загрузки моделей: {e!s}")
            return False

    @measure_time("TTS Generation")
    async def text_to_speech(self, text: str, speaker_label: str) -> str:
        """Генерация речи из текста."""
        if not self.initialized and not self.initialize():
            raise ModelInitializationError("Не удалось загрузить модель TTS")

        try:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            temp_file.close()

            # Для CUDA нельзя использовать executor в forked процессе
            # Запускаем синхронно в текущем потоке
            self._generate_speech(text, speaker_label, temp_file.name)

            return temp_file.name
        except Exception as e:
            raise TTSGenerationError(f"Ошибка генерации речи: {e!s}") from e

    def _generate_speech(self, text: str, speaker_label: str, output_path: str):
        """Вспомогательный метод для генерации речи."""
        speaker_filename = settings.SPEAKER_MAP.get(speaker_label)
        speaker_path = os.path.join(settings.SPEAKER_SAMPLES_DIR, speaker_filename)
        wav = self._tts_model.tts(text, None, 'sah', speaker_wav=speaker_path)
        self._tts_model.save_wav(wav, output_path)

    @measure_time("STT Transcription")
    async def speech_to_text(self, audio_input) -> TranscribeAudio:
        """Транскрибация речи из аудио c использованием встроенного VAD."""
        logger.info(f"Начало транскрибации, тип входа: {type(audio_input)}")
        
        if not self.initialized and not self.initialize():
            raise ModelInitializationError("Не удалось загрузить модель STT")

        try:
            # Для CUDA нельзя использовать executor в forked процессе
            # Запускаем синхронно в текущем потоке
            if isinstance(audio_input, str):
                result = self._transcribe_audio_file(audio_input)
            else:
                result = self._transcribe_audio(audio_input)
            return result
        except Exception as e:
            raise STTTranscriptionError(f"Ошибка распознавания речи: {e!s}") from e

    def _transcribe_audio_file(self, audio_path: str) -> TranscribeAudio:
        """Вспомогательный метод для транскрибации аудиофайла."""
        # Загружаем аудио и обрезаем тишину
        import librosa
        audio_array, _ = librosa.load(audio_path, sr=16000)
        trimmed_audio, _ = librosa.effects.trim(audio_array, top_db=20)
        
        segments, info = self._whisper_model.transcribe(
            trimmed_audio,
            language="sah",
            word_timestamps=False,
            # beam_size=3,  # Увеличено для лучшего качества
            # best_of=3,  # Больше вариантов для выбора лучшего
            # temperature=0.0,  # Небольшая случайность для разнообразия
            # patience=2.0,  # Терпение для beam search
            # length_penalty=0.8,  # Штраф за длину для более коротких результатов
            # repetition_penalty=1.1,  # Штраф за повторения
            # no_repeat_ngram_size=2,  # Предотвращение повторения 2-грамм
            # compression_ratio_threshold=2.4,  # Порог сжатия
            # log_prob_threshold=-1.0,  # Порог логарифмической вероятности
            # no_speech_threshold=0.6,  # Порог для детекции отсутствия речи
            condition_on_previous_text=False,  # Учитываем предыдущий контекст
        )

        full_text = ""
        for segment in segments:
            full_text += segment.text

        return {
            "text": full_text.strip(),
            "language": info.language
        }


    def _transcribe_audio(self, audio_array: np.ndarray) -> TranscribeAudio:
        """Вспомогательный метод для транскрибации numpy array."""
        # Обрезаем тишину перед обработкой
        import librosa
        trimmed_audio, _ = librosa.effects.trim(audio_array, top_db=20)
        
        segments, info = self._whisper_model.transcribe(
            trimmed_audio,
            language="sah",
            word_timestamps=False,
            beam_size=3,  # Увеличено для лучшего качества
            best_of=3,  # Больше вариантов для выбора лучшего
            temperature=0.1,  # Небольшая случайность для разнообразия
            patience=2.0,  # Терпение для beam search
            length_penalty=0.8,  # Штраф за длину для более коротких результатов
            repetition_penalty=1.1,  # Штраф за повторения
            no_repeat_ngram_size=2,  # Предотвращение повторения 2-грамм
            compression_ratio_threshold=2.4,  # Порог сжатия
            log_prob_threshold=-1.0,  # Порог логарифмической вероятности
            no_speech_threshold=0.6,  # Порог для детекции отсутствия речи
            condition_on_previous_text=True,  # Учитываем предыдущий контекст
            initial_prompt="Это якутская речь на саха тыла.",  # Подсказка для модели
        )

        full_text = ""
        for segment in segments:
            full_text += segment.text

        return {
            "text": full_text.strip(),
            "language": info.language
        }

    def _warmup_models(self):
        """Прогрев моделей для ускорения первых запросов."""
        try:
            # Прогрев TTS модели
            start_time = time.time()
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            temp_file.close()

            speaker_path = os.path.join(settings.SPEAKER_SAMPLES_DIR, "woman.wav")
            if os.path.exists(speaker_path):
                wav = self._tts_model.tts("тест", None, 'sah', speaker_wav=speaker_path)
                self._tts_model.save_wav(wav, temp_file.name)
                os.unlink(temp_file.name)

            tts_time = time.time() - start_time
            logger.info(f"🔥 TTS прогрет за {tts_time:.2f}с")

            # Прогрев Whisper модели
            start_time = time.time()
            dummy_audio = np.zeros(16000, dtype=np.float32)  # 1 секунда тишины
            list(self._whisper_model.transcribe(
                dummy_audio,
                language="sah",
                word_timestamps=False,
                beam_size=1,
                best_of=1,
                temperature=0
            ))

            stt_time = time.time() - start_time
            logger.info(f"🔥 STT прогрет за {stt_time:.2f}с")

        except Exception as e:
            logger.warning(f"Ошибка прогрева моделей: {e}")

    def _transcribe_buffer(self, audio_data: np.ndarray) -> TranscribeAudio:
        """Транскрибация буфера аудиоданных."""
        return self._transcribe_audio(audio_data)
