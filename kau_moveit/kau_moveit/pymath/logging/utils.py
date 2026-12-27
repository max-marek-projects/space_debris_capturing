"""Дополнительный функционал для логирования."""

import pathlib
from logging import FileHandler, Formatter, Logger, StreamHandler, getLogger

from . import config


def get_logger(name: str) -> Logger:
    """Получить логгер с заданными параметрами.

    Args:
        name: название логгера.

    Returns:
        Объект созданного логгера.
    """
    logger = getLogger(name)
    logger.setLevel(config.LEVEL)
    formatter = Formatter(config.FORMAT)
    handler = StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    pathlib.Path(config.LOGS_PATH).mkdir(exist_ok=True, parents=True)

    file_handler = FileHandler(config.LOGS_FILE_PATH)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
