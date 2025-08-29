import asyncio
import signal
import sys

import uvicorn
from uvicorn import Config, Server

from .core.config import settings
from .grpc.server import grpc_server
from .logger import logger
from .main import app


class UvicornServer:
    """Uvicorn server with graceful shutdown support."""

    def __init__(self, config: Config):
        self.config = config
        self.server = Server(config)

    async def serve(self):  # noqa: D102
        await self.server.serve()

    async def shutdown(self):  # noqa: D102
        self.server.should_exit = True


async def run_servers():
    """Run both FastAPI and gRPC servers concurrently."""
    # Configure Uvicorn
    config = Config(
        app=app,
        host="0.0.0.0",
        port=settings.API_PORT,
        log_level="info",
        access_log=True
    )

    uvicorn_server = UvicornServer(config)

    # Define shutdown handler
    async def shutdown_handler():
        logger.info("Shutting down servers...")
        await asyncio.gather(
            uvicorn_server.shutdown(),
            grpc_server.stop()
        )

    # Setup signal handlers
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(
            sig, lambda: asyncio.create_task(shutdown_handler())
        )

    try:
        # Start both servers
        logger.info("Starting FastAPI and gRPC servers...")

        # Run servers concurrently
        await asyncio.gather(
            uvicorn_server.serve(),
            grpc_server.start()
        )

    except KeyboardInterrupt:
        logger.info("Servers interrupted by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        raise
    finally:
        # Cleanup
        await shutdown_handler()


def main():
    """Entry point for running both servers."""
    try:
        asyncio.run(run_servers())
    except KeyboardInterrupt:
        logger.info("Servers stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
