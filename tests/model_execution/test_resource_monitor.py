import os
import types
from collections import defaultdict
from unittest import TestCase

import numpy as np
import psutil
import pytest

from oasislmf.execution import resource_monitor
from oasislmf.execution.resource_monitor import _plot_cpu_time, monitored_tool, process_memory


class _StubAxes:
    def __init__(self):
        self.lines = {}
        self.yaxis = self

    def plot(self, x, y, label=None, **kwargs):
        self.lines[label] = (list(x), list(y))

    def __getattr__(self, name):
        # set_xlabel, legend, grid, set_major_formatter, ...
        return lambda *args, **kwargs: None


class _StubFigure:
    def tight_layout(self):
        pass

    def savefig(self, path, **kwargs):
        pass


class _StubPlt:
    """Minimal stand-in for matplotlib.pyplot that records plotted series."""

    def __init__(self):
        self.ax = _StubAxes()

    def subplots(self, **kwargs):
        return _StubFigure(), self.ax

    def close(self, *args):
        pass


class _StubTicker:
    @staticmethod
    def FuncFormatter(func):
        return func


def _make_rows(n_ts, pids_per_tool, tools=("gulmc", "fmpy", "summarypy")):
    rows = []
    for ts in range(n_ts):
        for tool in tools:
            for pid in range(pids_per_tool):
                # Some processes exit part way through, so the high-water mark
                # must carry their final CPU time forward.
                if pid % 3 == 0 and ts > n_ts // 2:
                    continue
                rows.append({
                    "ts": 1000.0 + ts,
                    "tool": tool,
                    "pid": f"{tool}-{pid}",
                    "cpu_user": ts * 0.5 + pid,
                    "cpu_sys": ts * 0.1,
                })
    return rows


def _expected_series(rows):
    """Reference implementation: per timestamp, the sum of every process's CPU time high-water mark so far."""
    t0 = min(r["ts"] for r in rows)
    rows_by_ts = defaultdict(list)
    for r in rows:
        rows_by_ts[r["ts"]].append(r)
    tool_ts_map = defaultdict(list)
    tool_pid_hwm = defaultdict(dict)
    for ts in sorted(rows_by_ts):
        for r in rows_by_ts[ts]:
            cpu_total = r["cpu_user"] + r["cpu_sys"]
            if cpu_total > tool_pid_hwm[r["tool"]].get(r["pid"], 0):
                tool_pid_hwm[r["tool"]][r["pid"]] = cpu_total
        for tool, pid_hwm in tool_pid_hwm.items():
            tool_ts_map[tool].append((ts - t0, sum(pid_hwm.values())))
    return {tool: ([s[0] for s in series], [s[1] for s in series]) for tool, series in tool_ts_map.items()}


class PlotCpuTimeTests(TestCase):
    def test_series_match_reference(self):
        rows = _make_rows(n_ts=40, pids_per_tool=6)
        plt = _StubPlt()

        _plot_cpu_time(rows, "/tmp", plt, _StubTicker)

        self.assertEqual(plt.ax.lines, _expected_series(rows))

    def test_series_match_reference_on_an_hour_of_samples(self):
        # ~1 hour of 1s samples (~200k rows), the size at which per-timestamp rescans of every row stalled the report
        rows = _make_rows(n_ts=3600, pids_per_tool=20)
        plt = _StubPlt()

        _plot_cpu_time(rows, "/tmp", plt, _StubTicker)

        expected = _expected_series(rows)
        self.assertEqual(set(plt.ax.lines), set(expected))
        for tool, (xs, ys) in expected.items():
            self.assertEqual(plt.ax.lines[tool][0], xs)
            np.testing.assert_allclose(plt.ax.lines[tool][1], ys, rtol=1e-12)


def test_monitored_tool_from_command_line():
    assert monitored_tool(['/usr/bin/python3', '/home/u/.local/bin/fmpy', '-a2']) == 'fmpy'
    assert monitored_tool(['python', '-m', 'oasislmf.execution.orchestrator.worker']) == 'orchestrator'
    assert monitored_tool(['python', '-m', 'oasislmf.execution.orchestrator.cli']) is None
    assert monitored_tool(['bash', 'run_kernel.sh']) is None


def test_process_memory_falls_back_to_rss_when_uss_is_denied_on_macos_only(monkeypatch):
    proc = psutil.Process(os.getpid())
    mem, uss_kb = process_memory(proc)
    assert uss_kb == mem.uss // 1024

    def denied(self):
        raise psutil.AccessDenied(self.pid)

    monkeypatch.setattr(psutil.Process, 'memory_full_info', denied)
    monkeypatch.setattr(resource_monitor, 'sys', types.SimpleNamespace(platform='linux'))
    with pytest.raises(psutil.AccessDenied):
        process_memory(proc)
    monkeypatch.setattr(resource_monitor, 'sys', types.SimpleNamespace(platform='darwin'))
    mem, uss_kb = process_memory(proc)
    assert mem.rss > 0 and uss_kb == mem.rss // 1024
