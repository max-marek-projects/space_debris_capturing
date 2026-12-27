"""Logging configuration."""

from datetime import UTC, datetime
from enum import IntEnum
from logging import DEBUG, ERROR, INFO, WARNING

FORMAT = '%(name)s %(asctime)s %(levelname)s %(message)s'
LOGS_PATH = './Logs'
LOGS_FILE_PATH = f'{LOGS_PATH}/{datetime.now(UTC).strftime("%y.%m.%d %H.%M.%S")}.log'


class Levels(IntEnum):
    """Log levels."""

    INFO = INFO
    DEBUG = DEBUG
    WARNING = WARNING
    ERROR = ERROR


LEVEL = Levels.INFO
