"""Logging utilities."""

import pathlib
from logging import FileHandler, Formatter, Logger, StreamHandler, getLogger

from . import config


def get_logger(name: str) -> Logger:
    """Get a logger with the given parameters.

    Args:
        name: logger name.

    Returns:
        Configured logger.
    """
    logger = getLogger(name)
    logger.setLevel(config.LEVEL)
    logger.propagate = False
    if logger.handlers:
        return logger
    formatter = Formatter(config.FORMAT)
    handler = StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    pathlib.Path(config.LOGS_PATH).mkdir(exist_ok=True, parents=True)

    file_handler = FileHandler(config.LOGS_FILE_PATH)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
