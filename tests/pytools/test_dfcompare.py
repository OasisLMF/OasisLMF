import sys

import pandas as pd
import pytest

from oasislmf.pytools import dfcompare


def run_dfcompare(monkeypatch, tmp_path, df1, df2):
    """Write `df1` and `df2` to csv, run `dfcompare` on them and return its exit code."""
    file1 = tmp_path / "file1.csv"
    file2 = tmp_path / "file2.csv"
    df1.to_csv(file1, index=False)
    df2.to_csv(file2, index=False)
    monkeypatch.setattr(sys, "argv", ["dfcompare", str(file1), str(file2)])
    with pytest.raises(SystemExit) as excinfo:
        dfcompare.main()
    return excinfo.value.code


def test_identical_files_exit_0(monkeypatch, tmp_path):
    df = pd.DataFrame({"event_id": [1, 2, 3], "loss": [10.5, 20.25, 0.0]})
    assert run_dfcompare(monkeypatch, tmp_path, df, df) == 0


def test_missing_numeric_values_in_both_files_exit_0(monkeypatch, tmp_path):
    df = pd.DataFrame({"event_id": [1, 2, 3], "loss": [10.5, None, 0.0]})
    assert run_dfcompare(monkeypatch, tmp_path, df, df) == 0


def test_numeric_difference_beyond_tolerance_exits_1(monkeypatch, tmp_path, capsys):
    df1 = pd.DataFrame({"event_id": [1, 2, 3], "loss": [10.5, 20.25, 0.0]})
    df2 = pd.DataFrame({"event_id": [1, 2, 3], "loss": [10.5, 20.5, 0.0]})
    assert run_dfcompare(monkeypatch, tmp_path, df1, df2) == 1
    assert "loss" in capsys.readouterr().out


def test_numeric_difference_within_tolerance_exits_0(monkeypatch, tmp_path):
    df1 = pd.DataFrame({"event_id": [1, 2, 3], "loss": [10.5, 20.25, 0.0]})
    df2 = pd.DataFrame({"event_id": [1, 2, 3], "loss": [10.5, 20.25 * (1 + 1e-9), 0.0]})
    assert run_dfcompare(monkeypatch, tmp_path, df1, df2) == 0


def test_different_column_count_exits_1(monkeypatch, tmp_path, capsys):
    df1 = pd.DataFrame({"event_id": [1, 2], "loss": [10.5, 20.25]})
    df2 = pd.DataFrame({"event_id": [1, 2], "loss": [10.5, 20.25], "sidx": [1, 1]})
    assert run_dfcompare(monkeypatch, tmp_path, df1, df2) == 1
    assert "sidx" in capsys.readouterr().out


def test_text_column_difference_exits_1(monkeypatch, tmp_path, capsys):
    df1 = pd.DataFrame({"PortNumber": ["P1", "P2"], "loss": [10.5, 20.25]})
    df2 = pd.DataFrame({"PortNumber": ["P1", "P3"], "loss": [10.5, 20.25]})
    assert run_dfcompare(monkeypatch, tmp_path, df1, df2) == 1
    assert "PortNumber" in capsys.readouterr().out


def test_equal_text_columns_exit_0(monkeypatch, tmp_path):
    df = pd.DataFrame({"PortNumber": ["P1", None, "P3"], "loss": [10.5, 20.25, 0.0]})
    assert run_dfcompare(monkeypatch, tmp_path, df, df) == 0
