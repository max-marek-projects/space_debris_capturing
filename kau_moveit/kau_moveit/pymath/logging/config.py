"""Настройка логирования."""

from datetime import datetime
from enum import IntEnum
from logging import DEBUG, ERROR, INFO, WARNING

FORMAT = '%(name)s %(asctime)s %(levelname)s %(message)s'
LOGS_PATH = './Logs'
LOGS_FILE_PATH = f'{LOGS_PATH}/{datetime.now().strftime("%y.%m.%d %H.%M.%S")}.log'


class Levels(IntEnum):
    """Уровни логирования."""

    INFO = INFO
    DEBUG = DEBUG
    WARNING = WARNING
    ERROR = ERROR


LEVEL = Levels.INFO
