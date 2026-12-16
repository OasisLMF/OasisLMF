import logging
import tempfile
from logging.handlers import RotatingFileHandler
import os.path
from random import random
from unittest import TestCase

from hypothesis import given
from hypothesis.strategies import sampled_from
from mock import Mock, patch

from oasislmf.utils.log import (
    TIMING_LOGGER_NAME,
    TimingLevelFilter,
    oasis_log,
    read_log_config,
    set_rotating_logger,
)


class MockLogger(object):
    def __init__(self):
        self.level = logging.DEBUG
        self.debug = Mock()
        self.info = Mock()

    def isEnabledFor(self, level):
        return level >= self.level


def create_callable(result=None):
    def _callable(*args, **kwargs):
        if not hasattr(_callable, 'calls'):
            _callable.calls = []

        _callable.calls.append({'args': args, 'kwargs': kwargs})
        return result

    return _callable


class OasisLog(TestCase):
    def test_function_is_wrapped_without_arg_list___return_value_is_correct(self):
        expected = random()
        callable = create_callable(result=expected)

        wrapped = oasis_log(callable)
        res = wrapped()

        self.assertEqual(expected, res)

    def test_function_is_wrapped_with_arg_list___return_value_is_correct(self):
        expected = random()
        callable = create_callable(result=expected)

        wrapped = oasis_log()(callable)
        res = wrapped()

        self.assertEqual(expected, res)

    def test_function_is_wrapped_without_arg_list___callable_is_called_once_with_the_correct_args(self):
        callable = create_callable()

        wrapped = oasis_log(callable)
        wrapped('first', second='second')

        self.assertEqual(1, len(callable.calls))
        self.assertEqual(('first', ), callable.calls[0]['args'])
        self.assertEqual({'second': 'second'}, callable.calls[0]['kwargs'])

    def test_function_is_wrapped_with_arg_list___callable_is_called_once_with_the_correct_args(self):
        callable = create_callable()

        wrapped = oasis_log()(callable)
        wrapped('first', second='second')

        self.assertEqual(1, len(callable.calls))
        self.assertEqual(('first', ), callable.calls[0]['args'])
        self.assertEqual({'second': 'second'}, callable.calls[0]['kwargs'])

    def test_wrapped_function_is_called___info_logging_is_called(self):
        logger_mock = MockLogger()

        with patch('oasislmf.utils.log.logging.getLogger', Mock(return_value=logger_mock)):
            callable = create_callable()

            wrapped = oasis_log(callable)
            wrapped('first', second='second')

            self.assertGreater(logger_mock.info.call_count, 0)

            # self.assertGreater(logger_mock.debug.call_count, 0)
            # self.assertEqual(logger_mock.info.call_count, 0)

    def test_wrapped_function_is_called___args_and_kwargs_are_logged_to_debug_excluding_self(self):
        logger_mock = MockLogger()

        with patch('oasislmf.utils.log.logging.getLogger', Mock(return_value=logger_mock)):
            class FakeObj(object):
                @oasis_log
                def method(self, first, second=None):
                    pass

            FakeObj().method('a', second='b')

            logger_mock.debug.assert_any_call("    first == a")
            logger_mock.debug.assert_any_call("    second == b")

            for args in logger_mock.debug.call_args_list:
                if 'self' in args[0][0]:
                    self.fail('"self" was logged')

    def test_debug_off_on_an_unconfigured_logger___args_are_not_formatted(self):
        # An unset level (NOTSET) defers to the root logger, where debug is off; the arguments, often
        # whole DataFrames, must not be turned into strings for a message nobody sees.
        formatted = []

        class Expensive(object):
            def __str__(self):
                formatted.append(1)
                return 'expensive'

        logger = logging.getLogger('oasislmf')
        saved = logger.level, logging.getLogger().level
        logger.setLevel(logging.NOTSET)
        logging.getLogger().setLevel(logging.WARNING)
        try:
            oasis_log(create_callable())(Expensive(), second=Expensive())
        finally:
            logger.setLevel(saved[0])
            logging.getLogger().setLevel(saved[1])

        self.assertEqual([], formatted)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


class TimingLogs(TestCase):
    """The COMPLETED timing lines are kept whatever level the package is logging at (OasisPlatform#1537)."""

    def setUp(self):
        self.handler = _ListHandler()
        self.oasislmf = logging.getLogger('oasislmf')
        saved = self.oasislmf.level, logging.getLogger().level
        self.oasislmf.addHandler(self.handler)
        self.oasislmf.setLevel(logging.WARNING)
        logging.getLogger().setLevel(logging.ERROR)

        def restore():
            self.oasislmf.removeHandler(self.handler)
            self.oasislmf.setLevel(saved[0])
            logging.getLogger().setLevel(saved[1])
        self.addCleanup(restore)

    def messages(self):
        return [(r.name, r.levelname, r.getMessage()) for r in self.handler.records]

    def test_slow_call_timing_is_logged_with_package_at_warning(self):
        with patch('oasislmf.utils.log.time', Mock(time=Mock(side_effect=[100.0, 101.5]))):
            oasis_log(create_callable())()
        self.assertEqual(len(self.messages()), 1)
        name, level, message = self.messages()[0]
        self.assertEqual((name, level), (TIMING_LOGGER_NAME, 'INFO'))
        self.assertRegex(message, r'^COMPLETED: .*\._callable in 1\.5s$')

    def test_fast_call_timing_stays_at_debug(self):
        with patch('oasislmf.utils.log.time', Mock(time=Mock(side_effect=[100.0, 100.001]))):
            oasis_log(create_callable())()
        self.assertEqual(self.messages(), [])

    def test_timing_logger_can_be_silenced(self):
        timing = logging.getLogger(TIMING_LOGGER_NAME)
        timing.setLevel(logging.WARNING)
        self.addCleanup(timing.setLevel, logging.INFO)
        with patch('oasislmf.utils.log.time', Mock(time=Mock(side_effect=[100.0, 101.5]))):
            oasis_log(create_callable())()
        self.assertEqual(self.messages(), [])

    def test_timing_level_filter_keeps_timings_and_records_at_its_level(self):
        for level in (logging.WARNING, 'WARNING'):
            with self.subTest(level=level):
                handler = _ListHandler()
                handler.addFilter(TimingLevelFilter(level))
                self.oasislmf.addHandler(handler)
                self.oasislmf.setLevel(logging.DEBUG)
                try:
                    self.oasislmf.info('ordinary info')
                    self.oasislmf.warning('a warning')
                    logging.getLogger(TIMING_LOGGER_NAME).info('COMPLETED: step in 2.0s')
                finally:
                    self.oasislmf.removeHandler(handler)
                self.assertEqual([r.getMessage() for r in handler.records], ['a warning', 'COMPLETED: step in 2.0s'])


class ReadLogConfig(TestCase):
    @given(sampled_from([logging.CRITICAL, logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG]))
    def test_log_config_is_loaded___logger_is_updated(self, level):
        with tempfile.NamedTemporaryFile() as log_file, patch('logging.root', logging.RootLogger(logging.NOTSET)):
            log_file_path = log_file.name
            read_log_config({
                'LOG_FILE': log_file_path,
                'LOG_LEVEL': level,
                'LOG_MAX_SIZE_IN_BYTES': 100,
                'LOG_BACKUP_COUNT': 10,
            })

            logger = logging.getLogger('oasislmf')

            self.assertEqual(level, logger.level)

            self.assertEqual(1, len(logger.handlers))
            handler = logger.handlers[0]
            self.assertIsInstance(handler, RotatingFileHandler)
            self.assertEqual(log_file_path, handler.baseFilename)
            self.assertEqual(100, handler.maxBytes)
            self.assertEqual(10, handler.backupCount)


class SetRotatingLogger(TestCase):
    @given(
        level=sampled_from([logging.CRITICAL, logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG])
    )
    def test_rotating_log_config_is_loaded___logger_is_set(self, level):
        with tempfile.NamedTemporaryFile() as log_file, patch('logging.root', logging.RootLogger(logging.NOTSET)):
            log_file_path = log_file.name
            set_rotating_logger(log_file_path=log_file_path, log_level=level, max_file_size=100, max_backups=10)

            logger = logging.getLogger('oasislmf')

            self.assertEqual(level, logger.level)

            self.assertEqual(1, len(logger.handlers))
            handler = logger.handlers[0]
            self.assertIsInstance(handler, RotatingFileHandler)
            self.assertEqual(log_file_path, handler.baseFilename)
            self.assertEqual(100, handler.maxBytes)
            self.assertEqual(10, handler.backupCount)
