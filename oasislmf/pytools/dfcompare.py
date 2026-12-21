#!/usr/bin/env python

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from oasislmf.pytools.utils import assert_allclose

parser = argparse.ArgumentParser(
    usage='use "%(prog)s --help" for more information',
    formatter_class=argparse.RawTextHelpFormatter  # for multi-line help text
)

# arguments in alphabetical order (lower-case, then upper-case, then long arguments)
parser.add_argument(help='filenames of the csv files to compare, e.g., file1.csv file2.csv', nargs='+', dest='files')
parser.add_argument('--col', help='column to compare. If not provided, all columns are compared.', default='', type=str, dest='col')
parser.add_argument('--rtol', help='relative tolerance. Default: 1e-6', default=1e-6, type=float, dest='rtol')
parser.add_argument('--atol', help='absolute tolerance. Default: 1e-8', default=1e-8, type=float, dest='atol')


def assert_equal(x, y, x_name="x", y_name="y"):
    """Exact counterpart of `assert_allclose` for non-numeric columns. Missing values match each other.

    Args:
        x (pd.Series): first column to compare.
        y (pd.Series): second column to compare.
        x_name (str, optional): header to print for x if x and y do not match. Defaults to "x".
        y_name (str, optional): header to print for y if x and y do not match. Defaults to "y".

    Raises:
        AssertionError: if x and y shapes do not match.
        AssertionError: if x and y data do not match.
    """
    if x.shape != y.shape:
        raise AssertionError("Shape mismatch: %s vs %s" % (str(x.shape), str(y.shape)))

    d = (x.to_numpy() != y.to_numpy()) & ~(x.isna().to_numpy() & y.isna().to_numpy())

    if np.any(d):
        miss = np.where(d)[0]
        raise AssertionError(f"Mismatch of {len(miss):d} elements ({len(miss) / x.size * 100:g} %),\n"
                             f"{repr(miss)}\n"
                             f"x: {x_name}\n{str(x[d])}\n\n"
                             f"y: {y_name}\n{str(y[d])}")


def main():
    """Compare two csv files column by column, print every mismatch and exit 1 if there are any, 0 otherwise."""
    kwargs = vars(parser.parse_args())

    f1, f2 = kwargs['files']
    f1 = Path(f1)
    f2 = Path(f2)

    rtol = kwargs['rtol']
    atol = kwargs['atol']

    if f1.suffix == '.csv':
        df1 = pd.read_csv(f1)
    else:
        raise NotImplementedError(f"Cannot read file {f1} with extension {f1.suffix}.")

    if f2.suffix == '.csv':
        df2 = pd.read_csv(f2)
    else:
        raise NotImplementedError(f"Cannot read file {f2} with extension {f2.suffix}.")

    failures = []
    if list(df1.columns) != list(df2.columns):
        failures.append(f"Expect {f1} and {f2} to have same columns, got {list(df1.columns)} and {list(df2.columns)}.")

    user_col = kwargs['col']
    if user_col:
        if user_col not in df1.columns:
            raise ValueError(f"Column '{user_col}' does not exist. Available columns are: {', '.join(list(df1.columns))}.")

        compare_cols = [user_col]
    else:
        compare_cols = df1.columns

    for col in compare_cols:
        if col not in df2.columns:
            continue
        try:
            if pd.api.types.is_numeric_dtype(df1[col]) and pd.api.types.is_numeric_dtype(df2[col]):
                assert_allclose(df1[col], df2[col], rtol=rtol, atol=atol, x_name=f1, y_name=f2, equal_nan=True)
            else:
                assert_equal(df1[col], df2[col], x_name=f1, y_name=f2)
        except AssertionError as e:
            failures.append(f"Column '{col}': {e}")

    for failure in failures:
        print(failure)
        print()

    sys.exit(1 if failures else 0)


if __name__ == '__main__':

    main()
