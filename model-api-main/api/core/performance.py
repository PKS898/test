"""Утилиты для мониторинга производительности."""

import functools
import time
from typing import Callable

from ..logger import logger


def measure_time(operation_name: str):
    """Декоратор для измерения времени выполнения операций."""
    def decorator(func: Callable):
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                execution_time = time.time() - start_time
                logger.info(f"⏱️ {operation_name}: {execution_time:.2f}с")
                return result
            except Exception as e:
                execution_time = time.time() - start_time
                logger.error(f"❌ {operation_name} failed after {execution_time:.2f}с: {e}")
                raise

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                execution_time = time.time() - start_time
                logger.info(f"⏱️ {operation_name}: {execution_time:.2f}с")
                return result
            except Exception as e:
                execution_time = time.time() - start_time
                logger.error(f"❌ {operation_name} failed after {execution_time:.2f}с: {e}")
                raise

        # Возвращаем правильный wrapper в зависимости от типа функции
        if hasattr(func, '__code__') and func.__code__.co_flags & 0x80:  # CO_COROUTINE
            return async_wrapper
        else:
            return sync_wrapper

    return decorator
