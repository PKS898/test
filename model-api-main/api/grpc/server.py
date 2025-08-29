import asyncio

from ..core.config import settings
from ..logger import logger
from .stt_service import create_grpc_server


class GrpcServer:
    """Manages gRPC server lifecycle."""

    def __init__(self, port: int = 50051):
        self.port = port
        self.server = None
        self._stop_event = asyncio.Event()

    async def start(self):
        """Start the gRPC server."""
        try:
            self.server = await create_grpc_server(self.port)
            await self.server.start()
            logger.info(f"gRPC server started on port {self.port}")

            # Wait for stop signal
            await self._stop_event.wait()

        except Exception as e:
            logger.error(f"Failed to start gRPC server: {e}")
            raise

    async def stop(self):
        """Stop the gRPC server gracefully."""
        if self.server:
            logger.info("Stopping gRPC server...")
            self._stop_event.set()
            await self.server.stop(grace=5.0)
            logger.info("gRPC server stopped")


# Global instance
grpc_server = GrpcServer(port=settings.GRPC_PORT)


async def run_grpc_server():
    """Run gRPC server in asyncio context."""
    await grpc_server.start()
