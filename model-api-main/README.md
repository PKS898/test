# TTS/STT API для якутского языка

API для синтеза речи (TTS) и распознавания речи (STT) на якутском языке с поддержкой gRPC и REST интерфейсов.

## Возможности

- **TTS (Text-to-Speech)**: Синтез речи на якутском языке с выбором голоса (мужской, женский, детский)
- **STT (Speech-to-Text)**: Распознавание якутской речи с использованием Whisper
- **VAD (Voice Activity Detection)**: Встроенная детекция голосовой активности
- **Dual API**: Поддержка REST и gRPC интерфейсов
- **Гибкая загрузка моделей**: Поддержка загрузки из S3 или HuggingFace

## Требования

- Python 3.8+
- CUDA (опционально, для GPU ускорения)
- ffmpeg

## Установка

```bash
# Клонирование репозитория
git clone <repository-url>
cd model-api

# Установка Poetry (если не установлен)
curl -sSL https://install.python-poetry.org | python3 -

# Установка зависимостей
poetry install

```

## Конфигурация

### Переменные окружения

#### Основные настройки
- `API_PORT` - порт для REST API (по умолчанию: 5000)
- `GRPC_PORT` - порт для gRPC сервера (по умолчанию: 50051)
- `CORS_ORIGINS` - разрешенные источники для CORS (по умолчанию: *)

#### Выбор источника моделей
- `USE_S3` - использовать S3 для загрузки моделей (по умолчанию: true)
- `HF_TOKEN` - токен HuggingFace (обязателен)

#### Настройки моделей
- `TTS_MODEL_NAME` - название TTS модели (по умолчанию: lab-ii/coqui-xttsv2-sah)
- `STT_MODEL_NAME` - название STT модели (по умолчанию: lab-ii/whisper-large-v3-ctranslate2)
- `TTS_MODEL_DIR` - директория для TTS модели (по умолчанию: tts_model)
- `STT_MODEL_DIR` - директория для STT модели (по умолчанию: stt_model)
- `SPEAKER_SAMPLES_DIR` - директория с образцами голосов (по умолчанию: speaker_samples)

#### Настройки S3 (если USE_S3=true)
- `S3_ACCESS_KEY` - ключ доступа S3
- `S3_SECRET_KEY` - секретный ключ S3
- `S3_ENDPOINT_URL` - URL эндпоинта S3
- `S3_REGION` - регион S3 (по умолчанию: ru-1)
- `S3_USE_SSL` - использовать SSL для S3 (по умолчанию: false)

## Запуск

### Запуск с HuggingFace (локальная разработка)

```bash
# Настройка переменных окружения
export USE_S3=false
export HF_TOKEN=your_huggingface_token

# Опционально: указать кастомные модели
export TTS_MODEL_NAME="username/your-tts-model"
export STT_MODEL_NAME="username/your-stt-model"

# Запуск сервера
poetry run python api/run_servers.py
```

### Запуск с S3 (production)

```bash
# Настройка переменных окружения
export USE_S3=true
export S3_ACCESS_KEY=your_access_key
export S3_SECRET_KEY=your_secret_key
export S3_ENDPOINT_URL=your_s3_endpoint
export HF_TOKEN=your_huggingface_token

# Запуск сервера
poetry run python api/run_servers.py
```

### Запуск с Docker

```bash
# Сборка образа
docker build -t tts-stt-api .

# Запуск контейнера
docker run -p 5000:5000 -p 50051:50051 \
  -e USE_S3=false \
  -e HF_TOKEN=your_token \
  tts-stt-api
```

## API Endpoints

### REST API

#### Синтез речи (TTS)
```bash
POST /v1/tts
Content-Type: application/json

{
  "text": "Текст для синтеза",
  "speaker": "woman"  # Опции: "men", "woman", "kid"
}

# Ответ: аудиофайл WAV
```

#### Распознавание речи (STT)
```bash
POST /v1/stt
Content-Type: multipart/form-data

# Form data:
# audio: файл аудио (WAV, MP3, etc.)

# Ответ:
{
  "text": "Распознанный текст",
  "language": "sah"
}
```

### gRPC API

Сервис поддерживает потоковую передачу аудио через gRPC. См. proto файлы в директории `proto/`.

## Структура проекта

```
model-api/
├── api/
│   ├── core/           # Конфигурация и базовые компоненты
│   ├── services/       # Сервисы TTS/STT
│   ├── grpc_server/    # gRPC сервер
│   └── s3.py           # Загрузка моделей
├── proto/              # Protobuf определения
├── speaker_samples/    # Образцы голосов
├── pyproject.toml     # Конфигурация Poetry и зависимости
└── poetry.lock        # Зафиксированные версии зависимостей
```

## Модели

Проект использует следующие модели:
- **TTS**: XTTS v2 для якутского языка
- **STT**: Whisper Large v3 (CTranslate2 версия) для якутского языка

При первом запуске модели будут автоматически загружены из выбранного источника (S3 или HuggingFace).

## Производительность

- Поддержка GPU ускорения (CUDA)
- Оптимизированные модели (CTranslate2 для Whisper)
- Кеширование загруженных моделей
- Многопроцессорная обработка с синхронизацией загрузки

## Лицензия

[Укажите лицензию]

## Авторы

[Укажите авторов]