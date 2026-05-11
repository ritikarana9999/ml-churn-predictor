"""
Centralised logging configuration using Loguru.
Import `logger` from this module throughout the project.
"""
import sys
from loguru import logger
from app.core.config import LOG_LEVEL, APP_ENV


def setup_logger() -> None:
    """Configure Loguru with appropriate sinks and format."""
    logger.remove()  # Remove default handler

    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    # Console sink
    logger.add(
        sys.stdout,
        format=log_format,
        level=LOG_LEVEL,
        colorize=True,
        enqueue=True,
    )

    # File sink (only in non-test environments)
    if APP_ENV != "test":
        logger.add(
            "logs/app_{time:YYYY-MM-DD}.log",
            format=log_format,
            level="DEBUG",
            rotation="1 day",
            retention="7 days",
            compression="zip",
            enqueue=True,
        )

    logger.info(f"Logger initialised | env={APP_ENV} | level={LOG_LEVEL}")


setup_logger()

__all__ = ["logger"]
