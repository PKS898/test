import asyncio
import contextlib
import time
from typing import AsyncIterator

import torch

import grpc
import yandex.stt_pb2 as stt_pb2
import yandex.stt_pb2_grpc as stt_pb2_grpc

from ..core.dependencies import get_model_service
from ..logger import logger
from .buffer import AudioBuffer

# Import VAD
try:
    model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                  model='silero_vad',
                                  force_reload=False,
                                  onnx=False)
    VAD_AVAILABLE = True
except Exception as e:
    logger.warning(f"VAD not available: {e}")
    VAD_AVAILABLE = False


class SttServiceServicer(stt_pb2_grpc.SttServiceServicer):
    """gRPC service implementation for STT based on Yandex Cloud API."""

    def __init__(self):
        self.model_service = get_model_service()
        self.active_streams = {}
        self.vad_model = model if VAD_AVAILABLE else None

    async def _process_audio_segments(self, stream_id: str, audio_buffer: AudioBuffer, results_queue: asyncio.Queue):
        """Background task to process ready audio segments."""
        logger.info(f"Starting audio segment processing for stream {stream_id}")
        try:
            while stream_id in self.active_streams:
                try:
                    segment = await audio_buffer.get_ready_segment(timeout=0.1)
                    if segment is not None:
                        logger.info(f"Processing audio segment for stream {stream_id}, size: {len(segment) if hasattr(segment, '__len__') else 'unknown'}")

                        # Process the segment
                        try:
                            result = await self.model_service.speech_to_text(segment)
                            logger.info(f"Model returned result for stream {stream_id}: {result}")

                            if result and result.get('text'):
                                # Add to results queue
                                queue_item = {
                                    'text': result['text'],
                                    'confidence': result.get('confidence', 0.95),
                                    'final': True
                                }
                                logger.info(f"Adding result to queue for stream {stream_id}: {queue_item}")
                                try:
                                    await asyncio.wait_for(results_queue.put(queue_item), timeout=1.0)
                                except asyncio.TimeoutError:
                                    logger.warning(f"Timeout adding result to queue for stream {stream_id}")
                                    break
                            else:
                                logger.warning(f"Empty or invalid result from model for stream {stream_id}: {result}")
                        except Exception as e:
                            logger.error(f"Error processing audio segment for stream {stream_id}: {e}", exc_info=True)

                    await asyncio.sleep(0.01)  # Small delay to prevent busy loop

                except asyncio.CancelledError:
                    logger.info(f"Audio processing cancelled for stream {stream_id}")
                    break
                except Exception as e:
                    logger.error(f"Unexpected error in audio processing loop for stream {stream_id}: {e}", exc_info=True)
                    break

        except Exception as e:
            logger.error(f"Error in _process_audio_segments for stream {stream_id}: {e}", exc_info=True)
        finally:
            logger.info(f"Ending audio segment processing for stream {stream_id}")

    async def StreamingRecognize(  # noqa: N802
        self,
        request_iterator: AsyncIterator[stt_pb2.StreamingRecognitionRequest],
        context: grpc.aio.ServicerContext
    ) -> AsyncIterator[stt_pb2.StreamingRecognitionResponse]:
        """Handle streaming speech recognition requests."""
        stream_id = None
        config = None
        audio_buffer = None
        process_task = None
        results_queue = asyncio.Queue()

        async def process_requests():
            """Process incoming requests."""
            nonlocal stream_id, config, audio_buffer, process_task
            try:
                async for request in request_iterator:
                    # Check if client disconnected
                    if context.cancelled():
                        logger.info("Client disconnected during request processing")
                        break

                    # Check request type
                    if request.HasField("config"):
                        # First request - initialize with config
                        stream_id = f"grpc_stream_{id(context)}"
                        config = request.config

                        logger.info(f"Initializing gRPC STT stream: {stream_id}")
                        logger.info(f"Config: language={config.specification.language_code}, "
                                  f"model={config.specification.model}, "
                                  f"sample_rate={config.specification.sample_rate_hertz}")

                        # Initialize audio buffer with VAD
                        if VAD_AVAILABLE and self.vad_model:
                            audio_buffer = AudioBuffer(
                                self.vad_model,
                                sample_rate=config.specification.sample_rate_hertz or 16000
                            )

                            # Start background task to process ready segments
                            process_task = asyncio.create_task(
                                self._process_audio_segments(stream_id, audio_buffer, results_queue)
                            )
                        else:
                            logger.error("VAD not available - cannot process streaming audio")
                            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "VAD not available")

                        self.active_streams[stream_id] = {
                            'config': config,
                            'start_time': time.time(),
                            'audio_buffer': audio_buffer,
                            'process_task': process_task
                        }

                    elif request.HasField("audio_content"):
                        # Audio data request
                        if not stream_id or stream_id not in self.active_streams:
                            logger.error("Audio data received without initialization")
                            return

                        # Add audio to buffer
                        audio_bytes = request.audio_content
                        logger.debug(f"Received {len(audio_bytes)} bytes for stream {stream_id}")

                        stream = self.active_streams[stream_id]

                        if stream['audio_buffer'] is not None:
                            # Use AudioBuffer with VAD
                            success = stream['audio_buffer'].add_chunk(audio_bytes)
                            if not success:
                                logger.error(f"Failed to add audio chunk for stream {stream_id}")
                        else:
                            logger.error(f"Audio buffer not initialized for stream {stream_id}")

                    else:
                        logger.error("Unknown request type")
                        return

                # Process any remaining audio when stream ends
                if stream_id and stream_id in self.active_streams:
                    logger.info(f"Processing remaining audio for stream {stream_id}")
                    stream = self.active_streams[stream_id]

                    if stream['audio_buffer'] is not None:
                        # Flush the audio buffer to get any remaining segments
                        logger.info(f"Flushing audio buffer for stream {stream_id}")
                        stream['audio_buffer'].flush()
                        # Give some time for the background task to process
                        await asyncio.sleep(0.5)  # Increased wait time

                # Signal end of processing
                logger.info(f"Sending end signal to results queue for stream {stream_id}")
                try:
                    await asyncio.wait_for(results_queue.put(None), timeout=1.0)
                except asyncio.TimeoutError:
                    logger.warning(f"Timeout sending end signal for stream {stream_id}")

            except asyncio.CancelledError:
                logger.info(f"Request processing cancelled for stream {stream_id}")
            except Exception as e:
                logger.error(f"Error processing requests: {e}", exc_info=True)
            finally:
                # Always signal end
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(results_queue.put(None), timeout=0.1)

        # Start request processing task
        request_task = asyncio.create_task(process_requests())

        try:
            # Yield results as they become available
            while True:
                try:
                    result = await asyncio.wait_for(results_queue.get(), timeout=1.0)

                    if result is None:  # End signal
                        logger.info(f"Received end signal for stream {stream_id}")
                        break

                    # Check if client is still connected
                    if context.cancelled():
                        logger.info(f"Client disconnected for stream {stream_id}")
                        break

                    # Create response
                    response = stt_pb2.StreamingRecognitionResponse()
                    chunk = response.chunks.add()
                    chunk.final = result['final']
                    chunk.end_of_utterance = result.get('final', False)

                    alternative = chunk.alternatives.add()
                    alternative.text = result['text']
                    alternative.confidence = result['confidence']

                    logger.info(f"Yielding result for stream {stream_id}: '{result['text']}' (final={result['final']}, confidence={result['confidence']})")

                    try:
                        yield response
                    except Exception as e:
                        logger.error(f"Error yielding response for stream {stream_id}: {e}")
                        break

                except asyncio.TimeoutError:
                    # Check if client is still connected and request task is running
                    if context.cancelled():
                        logger.info(f"Client disconnected during timeout for stream {stream_id}")
                        break
                    if request_task.done():
                        logger.info(f"Request task done for stream {stream_id}, breaking")
                        break
                    # Continue waiting for more results
                    continue

        except Exception as e:
            logger.error(f"Error in StreamingRecognize: {e}", exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, f"Internal error: {e!s}")

        finally:
            # Cleanup
            logger.info(f"Cleaning up stream {stream_id}")

            # Cancel request processing task
            if not request_task.done():
                request_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await request_task

            # Clean up stream resources
            if stream_id and stream_id in self.active_streams:
                stream = self.active_streams[stream_id]

                # Cancel background processing task
                if stream.get('process_task') and not stream['process_task'].done():
                    stream['process_task'].cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stream['process_task']

                # Clear audio buffer
                if stream.get('audio_buffer'):
                    stream['audio_buffer'].clear()

                # Remove from active streams
                logger.info(f"Closing stream {stream_id}")
                del self.active_streams[stream_id]


async def create_grpc_server(port: int = 50051) -> grpc.aio.Server:
    """Create and configure gRPC server."""
    server = grpc.aio.server()

    # Add STT service
    stt_servicer = SttServiceServicer()
    stt_pb2_grpc.add_SttServiceServicer_to_server(stt_servicer, server)

    # Configure server
    listen_addr = f"[::]:{port}"
    server.add_insecure_port(listen_addr)

    logger.info(f"gRPC server configured on {listen_addr}")
    return server
