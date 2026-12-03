__all__ = [
    'oasis_log',
    'read_log_config',
    'set_rotating_logger',
    'TIMING_LOGGER_NAME',
    'TimingLevelFilter',
]

"""
Logging utils.
"""
import inspect
import logging
import os
import time

from functools import wraps
from logging.handlers import RotatingFileHandler

# The "COMPLETED: <function> in <n>s" lines oasis_log writes for calls taking over 10ms go to this
# logger. Its level is fixed at INFO, so the timings are kept whatever level 'oasislmf' (or the root
# logger) is set to; set this logger's own level to WARNING to silence them.
TIMING_LOGGER_NAME = 'oasislmf.timing'
logging.getLogger(TIMING_LOGGER_NAME).setLevel(logging.INFO)


class TimingLevelFilter(logging.Filter):
    """A handler filter that keeps records at ``level`` or above, plus the oasis_log timings.

    Use it on a handler in place of ``handler.setLevel(level)`` to keep the run's timings in a log
    written at WARNING or ERROR (e.g. the OasisPlatform task logs).
    """

    def __init__(self, level):
        super().__init__()
        self.level = level if isinstance(level, int) else logging.getLevelName(level)

    def filter(self, record):
        return record.levelno >= self.level or record.name == TIMING_LOGGER_NAME


def getargspec(func):
    if hasattr(inspect, 'getfullargspec'):
        return inspect.getfullargspec(func)
    else:
        return inspect.getargspec(func)


def set_rotating_logger(
    log_file_path=inspect.stack()[1][1],
    log_level=logging.INFO,
    max_file_size=10**7,
    max_backups=5
):
    _log_fp = log_file_path
    if not os.path.isabs(_log_fp):
        _log_fp = os.path.abspath(_log_fp)

    log_dir = os.path.dirname(_log_fp)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger('oasislmf')
    for handler in list(logger.handlers):
        if handler.name == 'oasislmf':
            logger.removeHandler(handler)
            break
    handler = RotatingFileHandler(
        _log_fp,
        maxBytes=max_file_size,
        backupCount=max_backups
    )
    handler.name = 'oasislmf'
    logging.getLogger('oasislmf').setLevel(log_level)
    logging.getLogger('oasislmf').addHandler(handler)
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s")

    handler.setFormatter(formatter)


def read_log_config(config_parser):
    """Read an Oasis standard logging config"""
    log_file = config_parser['LOG_FILE']
    log_level = config_parser['LOG_LEVEL']
    log_max_size_in_bytes = int(config_parser['LOG_MAX_SIZE_IN_BYTES'])
    log_backup_count = int(config_parser['LOG_BACKUP_COUNT'])

    log_dir = os.path.dirname(log_file)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger('oasislmf')
    for handler in list(logger.handlers):
        if handler.name == 'oasislmf':
            logger.removeHandler(handler)
            break
    handler = RotatingFileHandler(
        log_file, maxBytes=log_max_size_in_bytes,
        backupCount=log_backup_count)
    handler.name = 'oasislmf'
    logging.getLogger('oasislmf').setLevel(log_level)
    logging.getLogger('oasislmf').addHandler(handler)
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)


def oasis_log(*args, **kwargs):
    """Decorator that logs the entry, exit and execution time."""
    logger = logging.getLogger('oasislmf')

    def actual_oasis_log(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            func_name = func.__name__
            caller_module_name = func.__globals__.get('__name__')

            if func_name == '__init__':
                logger.debug("RUNNING: {}.{}".format(
                    caller_module_name, func_name))
            else:
                logger.info("RUNNING: {}.{}".format(
                    caller_module_name, func_name))

            args_name = getargspec(func)[0]
            args_dict = dict(zip(args_name, args))

            # isEnabledFor, not logger.level: an unconfigured logger has level 0 (NOTSET), which
            # passes a level check while debug is off, and formatting a DataFrame argument costs
            # more than many of the calls it decorates.
            if logger.isEnabledFor(logging.DEBUG):
                for key, value in args_dict.items():
                    if key == "self":
                        continue
                    logger.debug("    {} == {}".format(key, value))

                if len(args) > len(args_name):
                    for i in range(len(args_name), len(args)):
                        logger.debug("    {}".format(args[i]))
                for key, value in kwargs.items():
                    logger.debug("    {} == {}".format(key, value))

            start = time.time()
            result = func(*args, **kwargs)
            end = time.time()

            # Only log timestamps on functions which took longer than 10ms; those go to the timing
            # logger, which is kept whatever level 'oasislmf' is set to
            if (end - start) > 0.01:
                logging.getLogger(TIMING_LOGGER_NAME).info(
                    "COMPLETED: {}.{} in {}s".format(
                        caller_module_name, func_name, round(end - start, 2)))
            else:
                logger.debug(
                    "COMPLETED: {}.{} in {}s".format(
                        caller_module_name, func_name, round(end - start, 2)))
            return result
        return wrapper

    if len(args) == 1 and callable(args[0]):
        return actual_oasis_log(args[0])
    else:
        return actual_oasis_log


class LoggingContext:
    def __init__(self, logger, level=None, handler=None, close=True):
        self.logger = logger
        self.level = level
        self.handler = handler
        self.close = close

    def __enter__(self):
        if self.level is not None:
            self.old_level = self.logger.level
            self.logger.setLevel(self.level)
        if self.handler:
            self.logger.addHandler(self.handler)

    def __exit__(self, et, ev, tb):
        if self.level is not None:
            self.logger.setLevel(self.old_level)
        if self.handler:
            self.logger.removeHandler(self.handler)
        if self.handler and self.close:
            self.handler.close()
        # implicit return of None => don't swallow exceptions
