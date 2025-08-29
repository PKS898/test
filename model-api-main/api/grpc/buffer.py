import asyncio
import threading
from typing import Optional

import numpy as np
import torch

from ..logger import logger
from .vad import FixedVADIterator


class AudioBuffer:
    def __init__(self, model, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.lock = threading.Lock()
        self.vad_iterator = FixedVADIterator(
            model=model,
            threshold=0.6,  # Повышен для меньших ложных срабатываний
            sampling_rate=16000,
            min_silence_duration_ms=500,  # Увеличено для предотвращения разрыва речи
            speech_pad_ms=200,  # Больший padding для захвата полной речи
            chunk_size=256  # Увеличен для стабильности
        )

        # Буфер для накопления аудио
        self.audio_buffer = []
        self.buffer_start_sample = 0

        # Очередь для готовых сегментов
        self.ready_segments = asyncio.Queue(maxsize=100)  # Больше места для буферизации

        # Настройки для сегментации (оптимизированы для real-time)
        self.min_speech_duration_ms = 800  # Увеличено для более качественных сегментов
        self.max_speech_duration_ms = 15000  # Увеличено для длинных фраз
        self.continuous_speech_timeout_ms = 8000  # Увеличено для непрерывной речи

        # Tracking для continuous speech
        self.speech_start_time = None
        self.last_speech_time = None

        logger.info("AudioBuffer initialized")

    def add_chunk(self, audio_bytes: bytes) -> bool:
        """Добавляет чанк аудио в буфер и анализирует через VAD."""
        try:
            # Конвертируем bytes в numpy array
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0

            # Нормализация аудио для лучшего качества VAD
            if len(audio_float32) > 0:
                # Простая нормализация по максимуму
                max_amplitude = np.max(np.abs(audio_float32))
                if max_amplitude > 0:
                    audio_float32 = audio_float32 / max_amplitude * 0.8  # Нормализуем до 80% от максимума

            with self.lock:
                # Добавляем в буфер
                chunk_start_sample = self.buffer_start_sample + len(self.audio_buffer)
                self.audio_buffer.extend(audio_float32)

                # Анализируем через VAD
                vad_result = self.vad_iterator(audio_float32)

                if vad_result is not None:
                    self._handle_vad_result(vad_result, chunk_start_sample)

            return True

        except Exception as e:
            logger.error(f"Error adding audio chunk: {e}")
            return False

    def _handle_vad_result(self, vad_result: dict, chunk_start_sample: int):
        """Обрабатывает результат VAD анализа."""
        try:
            current_time = chunk_start_sample / self.sample_rate * 1000  # в миллисекундах

            if 'start' in vad_result:
                # Начало речи обнаружено
                speech_start_sample = vad_result['start']
                self.speech_start_time = speech_start_sample / self.sample_rate * 1000
                self.last_speech_time = current_time
                logger.debug(f"Speech start detected at sample {speech_start_sample}")

            if 'end' in vad_result:
                # Конец речи обнаружен - извлекаем сегмент
                speech_end_sample = vad_result['end']
                logger.debug(f"Speech end detected at sample {speech_end_sample}")

                self._extract_and_send_segment(speech_end_sample, vad_result)
                self.speech_start_time = None

            elif self.speech_start_time is not None:
                # Проверяем continuous speech timeout
                speech_duration = current_time - self.speech_start_time

                if speech_duration >= self.continuous_speech_timeout_ms:
                    # Принудительно отправляем накопленный сегмент
                    logger.debug(f"Continuous speech timeout, forcing segment extraction")
                    current_sample = self.buffer_start_sample + len(self.audio_buffer)
                    self._extract_and_send_segment(current_sample, {'start': int(self.speech_start_time * self.sample_rate / 1000)})
                    self.speech_start_time = current_time  # Сброс таймера

            self.last_speech_time = current_time

        except Exception as e:
            logger.error(f"Error handling VAD result: {e}")

    def _extract_and_send_segment(self, speech_end_sample: int, vad_result: dict):
        """Извлекает и отправляет сегмент речи."""
        # Вычисляем границы сегмента в буфере
        start_in_buffer = max(0, vad_result.get('start', 0) - self.buffer_start_sample) if 'start' in vad_result else 0
        end_in_buffer = min(len(self.audio_buffer), speech_end_sample - self.buffer_start_sample)

        if end_in_buffer > start_in_buffer:
            # Извлекаем сегмент
            speech_segment = np.array(self.audio_buffer[start_in_buffer:end_in_buffer])

            # Проверяем длительность
            duration_ms = (len(speech_segment) / self.sample_rate) * 1000

            if duration_ms >= self.min_speech_duration_ms:
                logger.info(f"Extracted speech segment: {duration_ms:.0f}ms, {len(speech_segment)} samples")

                # Добавляем в очередь готовых сегментов
                try:
                    self.ready_segments.put_nowait(speech_segment)
                except asyncio.QueueFull:
                    logger.warning("Ready segments queue is full, dropping oldest segment")
                    try:
                        self.ready_segments.get_nowait()
                        self.ready_segments.put_nowait(speech_segment)
                    except asyncio.QueueEmpty:
                        pass
            else:
                logger.debug(f"Speech segment too short ({duration_ms:.0f}ms), skipping")

            # Очищаем обработанную часть буфера
            self._trim_buffer(end_in_buffer)

    def _trim_buffer(self, trim_to_index: int):
        """Очищает буфер до указанного индекса, оставляя небольшой overlap."""
        try:
            # Оставляем небольшой overlap для плавности обработки
            overlap_samples = self.sample_rate // 4  # 250ms overlap
            keep_from_index = max(0, trim_to_index - overlap_samples)

            if keep_from_index > 0:
                # Обрезаем буфер
                self.audio_buffer = self.audio_buffer[keep_from_index:]
                # Обновляем стартовую позицию буфера
                self.buffer_start_sample += keep_from_index

                logger.debug(f"Trimmed buffer, new size: {len(self.audio_buffer)} samples")

        except Exception as e:
            logger.error(f"Error trimming buffer: {e}")

    async def get_ready_segment(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Получает готовый сегмент аудио из очереди."""
        try:
            segment = await asyncio.wait_for(
                self.ready_segments.get(),
                timeout=timeout
            )
            return segment
        except asyncio.TimeoutError:
            return None
        except Exception as e:
            logger.error(f"Error getting ready segment: {e}")
            return None

    def flush(self):
        """Принудительно завершает текущий сегмент."""
        with self.lock:
            # Отправляем в VAD пустой массив для принудительного завершения
            if len(self.audio_buffer) > 0:
                # Если есть активная речь, принудительно завершаем её
                if self.speech_start_time is not None:
                    logger.info("Forcing end of speech segment during flush")
                    current_sample = self.buffer_start_sample + len(self.audio_buffer)
                    self._extract_and_send_segment(current_sample, {
                        'start': int(self.speech_start_time * self.sample_rate / 1000)
                    })
                    self.speech_start_time = None

                # Добавляем тишину для завершения любых остаточных сегментов
                silence = np.zeros(int(self.sample_rate * 1.0), dtype=np.float32)  # 1 секунда тишины
                vad_result = self.vad_iterator(silence)

                if vad_result is not None and 'end' in vad_result:
                    self._handle_vad_result(vad_result, self.buffer_start_sample + len(self.audio_buffer))

    def clear(self):
        """Очищает буфер и сбрасывает состояние VAD."""
        with self.lock:
            self.audio_buffer = []
            self.buffer_start_sample = 0
            self.vad_iterator.reset_states()

            # Очищаем очередь готовых сегментов
            while not self.ready_segments.empty():
                try:
                    self.ready_segments.get_nowait()
                except asyncio.QueueEmpty:
                    break

            logger.debug("Audio buffer cleared")
