import numpy as np
import torch


# VAD iterator classes from silero-vad
class VADIterator:
    def __init__(self,
                 model,
                 threshold: float = 0.8,
                 sampling_rate: int = 16000,
                 min_silence_duration_ms: int = 100,
                 speech_pad_ms: int = 30
                 ):
        self.model = model
        self.threshold = threshold
        self.sampling_rate = sampling_rate

        if sampling_rate not in [8000, 16000]:
            raise ValueError('VADIterator does not support sampling rates other than [8000, 16000]')

        self.min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
        self.speech_pad_samples = sampling_rate * speech_pad_ms / 1000
        self.reset_states()

    def reset_states(self):  # noqa: D102
        self.model.reset_states()
        self.triggered = False
        self.temp_end = 0
        self.current_sample = 0

    @torch.no_grad()
    def __call__(self, x, return_seconds=False, time_resolution: int = 1):  # noqa: D102
        if not torch.is_tensor(x):
            try:
                x = torch.Tensor(x)
            except:  # noqa: E722
                raise TypeError("Audio cannot be casted to tensor. Cast it manually")  # noqa: B904

        window_size_samples = len(x[0]) if x.dim() == 2 else len(x)
        self.current_sample += window_size_samples

        speech_prob = self.model(x, self.sampling_rate).item()

        if (speech_prob >= self.threshold) and self.temp_end:
            self.temp_end = 0

        if (speech_prob >= self.threshold) and not self.triggered:
            self.triggered = True
            speech_start = max(0, self.current_sample - self.speech_pad_samples - window_size_samples)
            return {'start': int(speech_start) if not return_seconds else round(speech_start / self.sampling_rate, time_resolution)}

        if (speech_prob < self.threshold - 0.25) and self.triggered:  # Увеличен гистерезис для стабильности
            if not self.temp_end:
                self.temp_end = self.current_sample
            if self.current_sample - self.temp_end < self.min_silence_samples:
                return None
            else:
                speech_end = self.temp_end + self.speech_pad_samples - window_size_samples
                self.temp_end = 0
                self.triggered = False
                return {'end': int(speech_end) if not return_seconds else round(speech_end / self.sampling_rate, time_resolution)}

        return None


class FixedVADIterator(VADIterator):
    """Fixes VADIterator by allowing to process any audio length, not only exactly 512 frames at once."""

    def __init__(self, *args, chunk_size: int = 256, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunk_size = chunk_size  # Меньший размер чанка для быстрого отклика

    def reset_states(self):  # noqa: D102
        super().reset_states()
        self.buffer = np.array([], dtype=np.float32)

    def __call__(self, x, return_seconds=False):  # noqa: D102
        self.buffer = np.append(self.buffer, x)
        ret = None

        # Обрабатываем меньшими чанками для быстрого отклика
        while len(self.buffer) >= self.chunk_size:
            # Если буфера достаточно для полного окна VAD (512 сэмплов)
            if len(self.buffer) >= 512:
                r = super().__call__(self.buffer[:512], return_seconds=return_seconds)
                self.buffer = self.buffer[512:]
                if ret is None:
                    ret = r
                elif r is not None:
                    if 'end' in r:
                        ret['end'] = r['end']  # the latter end
                    if 'start' in r and 'end' in ret:  # there is an earlier start.
                        # Remove end, merging this segment with the previous one.
                        del ret['end']
            else:
                # Если недостаточно для полного окна, выходим
                break

        return ret if ret != {} else None
