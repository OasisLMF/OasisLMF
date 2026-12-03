"""Tests of the orchestrator's progress reporting (``orchestrator/progress.py``)."""
import logging

import pytest

from oasislmf.execution.orchestrator.progress import ProgressReporter, platform_totals


def test_progress_reporter_pings_new_events_and_retries_failures():
    sent = []
    answers = iter([False, True, True, True])

    def ping(data):
        sent.append(dict(data))
        return next(answers)

    reporter = ProgressReporter(analysis_pk=7, interval=3600, ping=ping)
    reporter.update(5)
    assert not reporter._send()
    reporter.update(8)
    reporter.update(6)
    assert reporter._send()
    assert reporter._send()
    reporter.update(10)
    reporter.close()
    assert sent == [{'events_complete': 5, 'analysis_pk': 7}, {'events_complete': 8, 'analysis_pk': 7},
                    {'events_complete': 2, 'analysis_pk': 7}]
    assert reporter.sent == 10


def test_progress_reporter_sends_milestones_in_order_after_the_events_and_retries_them():
    sent = []
    answers = iter([True, False, True, True, True])

    def ping(data):
        sent.append(dict(data))
        return next(answers)

    reporter = ProgressReporter(analysis_pk=7, interval=3600, ping=ping)
    reporter.milestone('gul_ready')
    reporter.update(4)
    reporter.milestone('outputs_complete')
    assert not reporter._send()
    reporter.close()
    assert sent == [{'events_complete': 4, 'analysis_pk': 7}, {'gul_ready': 1, 'analysis_pk': 7},
                    {'gul_ready': 1, 'analysis_pk': 7}, {'outputs_complete': 1, 'analysis_pk': 7}]


def test_progress_reporter_ignores_milestones_without_analysis_pk():
    calls = []
    with ProgressReporter(ping=calls.append) as reporter:
        reporter.milestone('gul_ready')
    assert calls == []


@pytest.mark.parametrize('mode, expected', [('all', {'gul_processes': 1, 'outputs_total': 3}), ('analysis', {'gul_processes': 1}),
                                            ('outputs', {'outputs_total': 3})])
def test_progress_totals_of_an_orchestrated_run(mode, expected):
    assert platform_totals(mode, 3) == expected


def test_progress_reporter_bar_or_nothing_without_analysis_pk(capsys):
    calls = []
    with ProgressReporter(bar_total=4, ping=lambda data: calls.append(data)) as reporter:
        reporter.update(2)
        reporter.update(4)
    assert 'Gul events completed' in capsys.readouterr().err
    with ProgressReporter(ping=lambda data: calls.append(data)) as reporter:
        reporter.update(3)
    assert calls == [] and capsys.readouterr().err == ''


def test_progress_reporter_retries_a_ping_that_raises(caplog):
    answers = iter([ConnectionError('server gone'), True])
    sent = []

    def ping(data):
        sent.append(dict(data))
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    reporter = ProgressReporter(analysis_pk=3, interval=3600, ping=ping)
    reporter.update(4)
    with caplog.at_level(logging.WARNING, logger='oasislmf.execution.orchestrator.progress'):
        assert not reporter._send()
    assert 'progress ping failed: server gone' in caplog.text
    assert reporter.sent == 0
    assert reporter._send()
    assert sent == [{'events_complete': 4, 'analysis_pk': 3}] * 2 and reporter.sent == 4
    reporter.close()
