import copy
import io
import json
import os
import string
import time
from collections import OrderedDict
from datetime import datetime
from unittest import TestCase, skipUnless
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
import pytz
from hypothesis import example, given, settings
from hypothesis.strategies import (datetimes, fixed_dictionaries, floats,
                                   integers, just, lists, sampled_from, text as _text)
from pandas.testing import assert_frame_equal as pd_assert_frame_equal
from tempfile import NamedTemporaryFile
from ods_tools.oed import OedExposure

from oasislmf.utils.data import (PANDAS_DEFAULT_NULL_VALUES, assign_risk_ids, factorize_array,
                                 factorize_ndarray, fast_zip_arrays,
                                 get_dataframe, get_timestamp,
                                 get_utctimestamp, prepare_location_df, structured_dtype_to_pandas,
                                 validate_analysis_oed_fields,
                                 validate_vuln_csv_contents, validate_vulnerability_replacements)
from oasislmf.utils.defaults import get_run_analysis_settings_fp
from oasislmf.utils.exceptions import OasisException


# Excluded all "nan" Strings as it breaks the testing
#
#  This is a workaround for fragile tests, these are generally not very good or meaningful and should be
#  removed or rewritten.
text = lambda *args, **kwargs: _text(*args, **kwargs).filter(lambda e: e not in PANDAS_DEFAULT_NULL_VALUES)


def arrays_are_identical(expected, result):
    try:
        np.testing.assert_array_equal(expected, result)
    except AssertionError:
        raise

    return True


def assert_frame_equal(result, expected):
    """ Override expected NaN values in expected string columns
        this is to prevent 'NaN' != NaN
    """
    for string_col in ['STR_COL', 'str_col']:
        if string_col in expected.columns:
            expected[string_col] = expected[string_col].map(lambda x: np.nan if x in PANDAS_DEFAULT_NULL_VALUES else x)

    pd_assert_frame_equal(result, expected)


class TestFactorizeArrays(TestCase):

    @settings(max_examples=10, deadline=None)
    @given(
        num_chars=integers(min_value=2, max_value=len(string.ascii_lowercase + string.digits)),
        str_len=integers(min_value=2, max_value=100),
        num_strs=integers(min_value=10, max_value=100)
    )
    def test_factorize_1darray(self, num_chars, str_len, num_strs):
        alphabet = np.random.choice(list(string.ascii_lowercase + string.digits), size=num_chars)
        strings = [''.join([np.random.choice(alphabet) for i in range(str_len)]) for j in range(num_strs)]

        expected_groups = list(OrderedDict({s: s for s in strings}))
        expected_enum = np.array([expected_groups.index(s) + 1 for s in strings])

        result_enum, result_groups = factorize_array(strings)

        self.assertTrue(arrays_are_identical(expected_groups, result_groups))
        self.assertTrue(arrays_are_identical(expected_enum, result_enum))

    @settings(max_examples=1, deadline=None)
    @given(
        num_chars=integers(min_value=2, max_value=len(string.ascii_lowercase + string.digits)),
        str_len=integers(min_value=2, max_value=100),
        rows=integers(min_value=10, max_value=100),
        cols=integers(min_value=10, max_value=100)
    )
    def test_factorize_ndarray__no_row_or_col_indices_provided__raises_oasis_exception(self, num_chars, str_len, rows, cols):
        alphabet = np.random.choice(list(string.ascii_lowercase + string.digits), size=num_chars)
        strings = [''.join([np.random.choice(alphabet) for i in range(str_len)]) for j in range(rows * cols)]

        ndarr = np.random.choice(strings, (rows, cols))

        with self.assertRaises(OasisException):
            factorize_ndarray(ndarr)

    @settings(max_examples=10, deadline=None)
    @given(
        num_chars=integers(min_value=2, max_value=len(string.ascii_lowercase + string.digits)),
        str_len=integers(min_value=2, max_value=100),
        rows=integers(min_value=10, max_value=100),
        cols=integers(min_value=10, max_value=100),
        num_row_idxs=integers(min_value=2, max_value=10)
    )
    def test_factorize_ndarray__by_row_idxs(self, num_chars, str_len, rows, cols, num_row_idxs):
        alphabet = np.random.choice(list(string.ascii_lowercase + string.digits), size=num_chars)
        strings = [''.join([np.random.choice(alphabet) for i in range(str_len)]) for j in range(rows * cols)]

        ndarr = np.random.choice(strings, (rows, cols))

        row_idxs = np.random.choice(range(rows), num_row_idxs, replace=False).tolist()

        zipped = list(zip(*(ndarr[i, :] for i in row_idxs)))
        groups = list(OrderedDict({x: x for x in zipped}))
        expected_groups = np.empty(len(groups), dtype=object)
        expected_groups[:] = groups
        expected_enum = np.array([groups.index(x) + 1 for x in zipped])

        result_enum, result_groups = factorize_ndarray(ndarr, row_idxs=row_idxs)

        self.assertTrue(arrays_are_identical(expected_groups, result_groups))
        self.assertTrue(arrays_are_identical(expected_enum, result_enum))

    @settings(max_examples=10, deadline=None)
    @given(
        num_chars=integers(min_value=2, max_value=len(string.ascii_lowercase + string.digits)),
        str_len=integers(min_value=2, max_value=100),
        rows=integers(min_value=10, max_value=100),
        cols=integers(min_value=10, max_value=100),
        num_col_idxs=integers(min_value=2, max_value=10)
    )
    def test_factorize_ndarray__by_col_idxs(self, num_chars, str_len, rows, cols, num_col_idxs):
        alphabet = np.random.choice(list(string.ascii_lowercase + string.digits), size=num_chars)
        strings = [''.join([np.random.choice(alphabet) for i in range(str_len)]) for j in range(rows * cols)]

        ndarr = np.random.choice(strings, (rows, cols))

        col_idxs = np.random.choice(range(cols), num_col_idxs, replace=False).tolist()

        zipped = list(zip(*(ndarr[:, i] for i in col_idxs)))
        groups = list(OrderedDict({x: x for x in zipped}))
        expected_groups = np.empty(len(groups), dtype=object)
        expected_groups[:] = groups
        expected_enum = np.array([groups.index(x) + 1 for x in zipped])

        result_enum, result_groups = factorize_ndarray(ndarr, col_idxs=col_idxs)

        self.assertTrue(arrays_are_identical(expected_groups, result_groups))
        self.assertTrue(arrays_are_identical(expected_enum, result_enum))


class TestFastZipArrays(TestCase):

    @settings(max_examples=10, deadline=None)
    @given(
        array_len=integers(min_value=10, max_value=100),
        num_arrays=integers(2, 100)
    )
    def test_fast_zip_arrays(self, array_len, num_arrays):
        arrays = np.random.randint(1, 10**6, (num_arrays, array_len))

        li = list(zip(*arrays))
        zipped = np.empty(len(li), dtype=object)
        zipped[:] = li

        result = fast_zip_arrays(*arrays)

        self.assertTrue(arrays_are_identical(zipped, result))


class TestGetDataframe(TestCase):

    def test_get_dataframe__no_src_fp_or_buf_or_data_provided__oasis_exception_is_raised(self):
        with self.assertRaises(OasisException):
            get_dataframe(src_fp=None, src_buf=None, src_data=None)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file__use_default_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            result = get_dataframe(src_fp=fp.name)
            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__use_default_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(src_fp=fp.name)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        dtypes=fixed_dictionaries({
            'int_col': sampled_from(['int32', 'int64']),
            'float_col': sampled_from(['float32', 'float64'])
        })
    )
    def test_get_dataframe__from_csv_file__set_col_dtypes_option_and_use_defaults_for_all_other_options(self, data, dtypes):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            for col, dtype in dtypes.items():
                df[col] = df[col].astype(dtype)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = pd.read_csv(fp.name, dtype=dtypes)

            result = get_dataframe(src_fp=fp.name, col_dtypes=dtypes)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'INT_COL': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        dtypes=fixed_dictionaries({
            'INT_COL': sampled_from(['int32', 'int64']),
            'FloatCol': sampled_from(['float32', 'float64'])
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_col_dtypes_option_and_use_defaults_for_all_other_options(self, data, dtypes):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            for col, dtype in dtypes.items():
                df[col] = df[col].astype(dtype)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = pd.read_csv(fp.name, dtype=dtypes)
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(src_fp=fp.name, col_dtypes=dtypes)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(empty_data_err_msg=text(min_size=1, max_size=10, alphabet=string.ascii_lowercase))
    def test_get_dataframe__from_empty_csv_file__set_empty_data_err_msg_and_defaults_for_all_other_options__oasis_exception_is_raised_with_empty_data_err_msg(self, empty_data_err_msg):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame()
            df.to_csv(path_or_buf=fp)
            fp.close()

            with self.assertRaises(OasisException):
                try:
                    get_dataframe(src_fp=fp.name, empty_data_error_msg=empty_data_err_msg)
                except OasisException as e:
                    self.assertEqual(str(e), empty_data_err_msg)
                    raise e
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        required=just(
            np.random.choice(
                ['str_col', 'int_col', 'float_col', 'bool_col', 'null_col'],
                np.random.choice(range(1, 6)),
                replace=False
            ).tolist()
        )
    )
    def test_get_dataframe__from_csv_file__set_required_cols_option_and_use_defaults_for_all_other_options(self, data, required):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)

            result = get_dataframe(
                src_fp=fp.name,
                required_cols=required
            )

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        required=just(
            np.random.choice(
                ['STR_COL', 'int_col', 'FloatCol', 'boolCol', 'null_col'],
                np.random.choice(range(1, 6)),
                replace=False
            ).tolist()
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_required_cols_option_and_use_defaults_for_all_other_options(self, data, required):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(
                src_fp=fp.name,
                required_cols=required
            )

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        missing_cols=just(
            np.random.choice(
                ['str_col', 'int_col', 'float_col', 'bool_col', 'null_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        )
    )
    def test_get_dataframe__from_csv_file_missing_some_required_cols__set_required_cols_option_and_use_defaults_for_all_other_options__oasis_exception_is_raised(self, data, missing_cols):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.drop(missing_cols, axis=1).to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            with self.assertRaises(OasisException):
                get_dataframe(
                    src_fp=fp.name,
                    required_cols=df.columns.tolist()
                )
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        missing=just(
            np.random.choice(
                ['STR_COL', 'int_col', 'FloatCol', 'boolCol', 'null_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols_and_missing_some_required_cols__set_required_cols_option_and_use_defaults_for_all_other_options__oasis_exception_is_raised(self, data, missing):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.drop(missing, axis=1).to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            with self.assertRaises(OasisException):
                get_dataframe(
                    src_fp=fp.name,
                    required_cols=df.columns.tolist()
                )
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        defaults=fixed_dictionaries({
            'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_uppercase),
            'int_col': integers(min_value=0, max_value=10),
            'float_col': floats(min_value=1.0, allow_infinity=False)
        })
    )
    def test_get_dataframe__from_csv_file__set_col_defaults_option_and_use_defaults_for_all_other_options(self, data, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            for col, default in defaults.items():
                expected.loc[:, col].fillna(defaults[col], inplace=True)

            result = get_dataframe(src_fp=fp.name, col_defaults=defaults)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        defaults=fixed_dictionaries({
            'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_uppercase),
            'int_col': integers(min_value=0, max_value=10),
            'FloatCol': floats(min_value=1.0, allow_infinity=False)
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_col_defaults_option_and_use_defaults_for_all_other_options(self, data, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            expected.columns = expected.columns.str.lower()

            for col, default in defaults.items():
                expected.loc[:, col.lower()].fillna(defaults[col], inplace=True)

            result = get_dataframe(src_fp=fp.name, col_defaults=defaults)
            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=10, max_size=15, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False])
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_nulls_in_some_columns__set_non_na_cols_option_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            data[-1]['int_col'] = np.nan
            data[-2]['str_col'] = np.nan
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            non_na_cols = ['int_col', 'str_col']
            expected = df.dropna(subset=non_na_cols, axis=0)
            result = get_dataframe(src_fp=fp.name, non_na_cols=non_na_cols)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False])
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols_and_nulls_in_some_columns__set_non_na_cols_option_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            data[-1]['int_col'] = np.nan
            data[-2]['STR_COL'] = np.nan
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            non_na_cols = ['int_col', 'STR_COL']
            expected = df.dropna(subset=non_na_cols, axis=0)
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(src_fp=fp.name, non_na_cols=non_na_cols)
            pd.testing.assert_frame_equal(result, expected)

        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file__set_sort_cols_option_on_single_col_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            int_col = list(range(len(data)))
            np.random.shuffle(int_col)
            data = [{k: (v if k != 'int_col' else int_col[row_i]) for k, v in it.items()} for row_i, it in enumerate(data)]
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            sort_cols = ['int_col']
            expected = df.sort_values(sort_cols, axis=0, kind='stable')

            result = get_dataframe(src_fp=fp.name, sort_cols=sort_cols)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_sort_cols_option_on_single_col_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            int_col = list(range(len(data)))
            np.random.shuffle(int_col)
            data = [{k: (v if k != 'IntCol' else int_col[row_i]) for k, v in it.items()} for row_i, it in enumerate(data)]
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            sort_cols = ['IntCol']
            expected = df.sort_values(sort_cols, axis=0, kind='stable')
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(src_fp=fp.name, sort_cols=sort_cols)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file__set_sort_cols_option_on_two_cols_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            data = [
                {k: (v if k not in ('int_col', 'str_col') else (np.random.choice(range(10)) if k ==
                                                                'int_col' else np.random.choice(list(string.ascii_lowercase)))) for k, v in it.items()}
                for it in data
            ]
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            sort_cols = ['int_col', 'str_col']
            expected = df.sort_values(sort_cols, axis=0)

            result = get_dataframe(src_fp=fp.name, sort_cols=sort_cols)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_sort_cols_option_on_two_cols_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            data = [
                {k: (v if k not in ('IntCol', 'STR_COL') else (np.random.choice(range(10)) if k ==
                                                               'IntCol' else np.random.choice(list(string.ascii_lowercase)))) for k, v in it.items()}
                for it in data
            ]
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            sort_cols = ['IntCol', 'STR_COL']
            expected = df.sort_values(sort_cols, axis=0)
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(src_fp=fp.name, sort_cols=sort_cols)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=0, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        required=just(
            np.random.choice(
                ['str_col', 'int_col', 'float_col', 'bool_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        ),
        defaults=fixed_dictionaries({
            'str_col': just('s'),
            'int_col': just(1),
            'float_col': just(1.0),
            'bool_col': just(False)
        })
    )
    def test_get_dataframe__from_csv_file__set_required_cols_and_col_defaults_options_and_use_defaults_for_all_other_options(self, data, required, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            for col, default in defaults.items():
                expected.loc[:, col].fillna(defaults[col], inplace=True)

            result = get_dataframe(src_fp=fp.name, required_cols=required, col_defaults=defaults)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=0, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        required=just(
            np.random.choice(
                ['STR_COL', 'IntCol', 'float_col', 'boolCol'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        ),
        defaults=fixed_dictionaries({
            'STR_COL': just('s'),
            'IntCol': just(1),
            'float_col': just(1.0),
            'boolCol': just(False)
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_required_cols_and_col_defaults_options_and_use_defaults_for_all_other_options(self, data, required, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            for col, default in defaults.items():
                expected.loc[:, col].fillna(defaults[col], inplace=True)
            expected.columns = expected.columns.str.lower()

            result = get_dataframe(src_fp=fp.name, required_cols=required, col_defaults=defaults)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=0, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        missing=just(
            np.random.choice(
                ['str_col', 'int_col', 'float_col', 'bool_col', 'null_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        ),
        defaults=fixed_dictionaries({
            'str_col': just('s'),
            'int_col': just(1),
            'float_col': just(1.0),
            'bool_col': just(False)
        })
    )
    def test_get_dataframe__from_csv_file_missing_some_required_cols__set_required_cols_and_col_defaults_options_and_use_defaults_for_all_other_options__oasis_exception_is_raised(self, data, missing, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.drop(missing, axis=1).to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            with self.assertRaises(OasisException):
                get_dataframe(src_fp=fp.name, required_cols=list(df.columns), col_defaults=defaults)

        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=0, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        missing=just(
            np.random.choice(
                ['STR_COL', 'int_col', 'FloatCol', 'boolCol', 'null_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        ),
        defaults=fixed_dictionaries({
            'STR_COL': just('s'),
            'int_col': just(1),
            'FloatCol': just(1.0),
            'boolCol': just(False)
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols_and_missing_some_required_cols__set_required_cols_and_col_defaults_options_and_use_defaults_for_all_other_options__oasis_exception_is_raised(self, data, missing, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.drop(missing, axis=1).to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            with self.assertRaises(OasisException):
                get_dataframe(src_fp=fp.name, required_cols=list(df.columns), col_defaults=defaults)

        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'Float_Col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'NullCol': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_columns___set_lowercase_cols_option_to_false_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)

            result = get_dataframe(src_fp=fp.name, lowercase_cols=False)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'Int_Col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'NullCol': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        dtypes=fixed_dictionaries({
            'Int_Col': sampled_from(['int32', 'int64']),
            'FloatCol': sampled_from(['float32', 'float64'])
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_columns__set_lowercase_col_option_to_false_and_col_dtypes_option_and_use_defaults_for_all_other_options(self, data, dtypes):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            for col, dtype in dtypes.items():
                df[col] = df[col].astype(dtype)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = pd.read_csv(fp.name, dtype=dtypes)

            result = get_dataframe(src_fp=fp.name, col_dtypes=dtypes, lowercase_cols=False)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        required=just(
            np.random.choice(
                ['STR_COL', 'int_col', 'FloatCol', 'boolCol', 'null_col'],
                np.random.choice(range(1, 6)),
                replace=False
            ).tolist()
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_lowercase_cols_option_to_false_and_required_cols_option_and_use_defaults_for_all_other_options(self, data, required):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)

            result = get_dataframe(
                src_fp=fp.name,
                required_cols=required,
                lowercase_cols=False
            )

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        missing=just(
            np.random.choice(
                ['STR_COL', 'int_col', 'FloatCol', 'boolCol', 'null_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols_and_missing_some_required_cols__set_lowercase_cols_option_to_false_and_required_cols_option_and_use_defaults_for_all_other_options__oasis_exception_is_raised(self, data, missing):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.drop(missing, axis=1).to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            with self.assertRaises(OasisException):
                get_dataframe(
                    src_fp=fp.name,
                    required_cols=df.columns.tolist(),
                    lowercase_cols=False
                )
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        defaults=fixed_dictionaries({
            'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_uppercase),
            'int_col': integers(min_value=0, max_value=10),
            'FloatCol': floats(min_value=1.0, allow_infinity=False)
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_lowercase_cols_option_to_false_and_col_defaults_option_and_use_defaults_for_all_other_options(self, data, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            for col, default in defaults.items():
                expected.loc[:, col].fillna(defaults[col], inplace=True)

            result = get_dataframe(src_fp=fp.name, col_defaults=defaults, lowercase_cols=False)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @example(data=[{'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'nan', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True},
                   {'STR_COL': 'a', 'int_col': 1, 'FloatCol': 0.0, 'boolCol': True}]
             )
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'int_col': integers(min_value=1, max_value=10),
                'FloatCol': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False])
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols_and_nulls_in_some_columns__set_lowercase_cols_option_to_false_and_non_na_cols_option_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            data[-1]['int_col'] = np.nan
            data[-2]['STR_COL'] = np.nan
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            df['STR_COL'] = df['STR_COL'].map(lambda x: np.nan if x in PANDAS_DEFAULT_NULL_VALUES else x)
            fp.close()

            non_na_cols = ['int_col', 'STR_COL']
            expected = df.dropna(subset=non_na_cols, axis=0)

            result = get_dataframe(src_fp=fp.name, non_na_cols=non_na_cols, lowercase_cols=False)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'str_col': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_lowercase_cols_option_to_false_and_sort_cols_option_on_single_col_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            int_col = list(range(len(data)))
            np.random.shuffle(int_col)
            data = [{k: (v if k != 'IntCol' else int_col[row_i]) for k, v in it.items()} for row_i, it in enumerate(data)]
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            sort_cols = ['IntCol']
            expected = df.sort_values(sort_cols, axis=0, kind='stable')

            result = get_dataframe(src_fp=fp.name, sort_cols=sort_cols, lowercase_cols=False)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=1, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'bool_col': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        )
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_lowercase_cols_option_to_false_and_sort_cols_option_on_two_cols_and_use_defaults_for_all_other_options(self, data):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            data = [
                {k: (v if k not in ('IntCol', 'STR_COL') else (np.random.choice(range(10)) if k ==
                                                               'IntCol' else np.random.choice(list(string.ascii_lowercase)))) for k, v in it.items()}
                for it in data
            ]
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, columns=df.columns, encoding='utf-8', index=False)
            fp.close()

            sort_cols = ['IntCol', 'STR_COL']
            expected = df.sort_values(sort_cols, axis=0)

            result = get_dataframe(src_fp=fp.name, sort_cols=sort_cols, lowercase_cols=False)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=0, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        required=just(
            np.random.choice(
                ['STR_COL', 'IntCol', 'float_col', 'boolCol'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        ),
        defaults=fixed_dictionaries({
            'STR_COL': just('s'),
            'IntCol': just(1),
            'float_col': just(1.0),
            'boolCol': just(False)
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols__set_lowercase_cols_option_to_false__set_required_cols_and_col_defaults_options_and_use_defaults_for_all_other_options(self, data, required, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            expected = df.copy(deep=True)
            for col, default in defaults.items():
                expected.loc[:, col].fillna(defaults[col], inplace=True)

            result = get_dataframe(src_fp=fp.name, lowercase_cols=False, required_cols=required, col_defaults=defaults)

            pd.testing.assert_frame_equal(result, expected)
        finally:
            os.remove(fp.name)

    @settings(max_examples=10, deadline=None)
    @given(
        data=lists(
            fixed_dictionaries({
                'STR_COL': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
                'IntCol': integers(min_value=0, max_value=10),
                'float_col': floats(min_value=0.0, max_value=10.0),
                'boolCol': sampled_from([True, False]),
                'null_col': just(np.nan)
            }),
            min_size=10,
            max_size=10
        ),
        missing=just(
            np.random.choice(
                ['STR_COL', 'IntCol', 'float_col', 'boolCol', 'null_col'],
                np.random.choice(range(1, 5)),
                replace=False
            ).tolist()
        ),
        defaults=fixed_dictionaries({
            'STR_COL': just('s'),
            'IntCol': just(1),
            'float_col': just(1.0),
            'boolCol': just(False)
        })
    )
    def test_get_dataframe__from_csv_file_with_mixed_case_cols_and_missing_some_required_cols__set_lowercase_cols_option_to_false__set_required_cols_and_col_defaults_options_and_use_defaults_for_all_other_options__oasis_exception_is_raised(self, data, missing, defaults):
        fp = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            df = pd.DataFrame(data)
            df.drop(missing, axis=1).to_csv(path_or_buf=fp, encoding='utf-8', index=False)
            fp.close()

            with self.assertRaises(OasisException):
                get_dataframe(src_fp=fp.name, required_cols=list(df.columns), col_defaults=defaults)

        finally:
            os.remove(fp.name)

    def test_get_dataframe__from_non_utf8_csv_file(self):
        fp = os.path.join(os.path.dirname(__file__), "bad_encoding_utf8.csv")
        col_dtypes = {'FlexiLocZZZ': 'category'}

        # can read df with no error
        get_dataframe(src_fp=fp, col_dtypes=col_dtypes)


class TestGetJson(TestCase):

    @settings(max_examples=10, deadline=None)
    @given(
        data=fixed_dictionaries({
            'str': text(min_size=1, max_size=10, alphabet=string.ascii_lowercase),
            'int': integers(min_value=1, max_value=10),
            'float': floats(min_value=0.0, max_value=10.0),
            'bool': sampled_from([True, False]),
            'null': just(None),
            'list': lists(integers(min_value=1, max_value=10), min_size=1, max_size=10),
            'subdict': fixed_dictionaries({
                'str': text(min_size=1, max_size=1, alphabet=string.ascii_lowercase),
                'int': integers(min_value=1, max_value=10),
                'float': floats(min_value=0.0, max_value=10.0),
                'bool': sampled_from([True, False]),
                'list': lists(integers(min_value=1, max_value=10), min_size=1, max_size=10),
                'null': just(None)
            })
        })
    )
    def test_get_json__with_nesting_depth_of_1(self, data):
        expected = copy.deepcopy(data)
        f1 = NamedTemporaryFile('w', delete=False, prefix='data')
        try:
            f1.write(json.dumps(expected, indent=4, sort_keys=True))
            f1.close()

            with io.open(f1.name, 'r', encoding='utf-8') as f2:
                result = json.load(f2)
                self.assertEqual(result, expected)
        finally:
            os.remove(f1.name)


class TestGetTimestamp(TestCase):

    @settings(max_examples=10, deadline=None)
    @given(
        dt=datetimes(min_value=datetime.now()),
        fmt=just('%Y%m%d%H%M%S')
    )
    def test_get_timestamp(self, dt, fmt):
        expected = dt.strftime(fmt)
        result = get_timestamp(dt, fmt=fmt)

        self.assertEqual(result, expected)


class TestGetUtctimestamp(TestCase):
    """Semantic tests for ``get_utctimestamp`` (issue #1936).

    The previous test in this file asserted
    ``get_utctimestamp(dt) == dt.astimezone(pytz.utc).strftime(fmt)``,
    which is exactly the function body — so both sides shared the same
    bug and the test passed for all the wrong reasons. These tests assert
    the user-visible contract instead: the function returns a UTC
    wall-clock string for the passed datetime, regardless of the local
    timezone of the process.
    """

    # A known wall-clock: 2026-03-05 00:30:00 UTC == 01:30:00 Europe/Zurich
    # (CET, UTC+1, still in standard time). Chosen so that a timezone
    # handling bug flips both the hour AND the date, which is exactly the
    # symptom reported in issue #1936.
    _SAMPLE_UTC = datetime(2026, 3, 5, 0, 30, 0, tzinfo=pytz.utc)
    _SAMPLE_ZURICH = _SAMPLE_UTC.astimezone(pytz.timezone('Europe/Zurich'))
    _RUN_DIR_FMT = '%Y%m%d%H%M%S'

    def test_utc_aware_input_returns_utc_wallclock(self):
        # A tz-aware UTC datetime must be rendered with its own wall-clock,
        # not shifted by the process's local offset.
        result = get_utctimestamp(self._SAMPLE_UTC, fmt=self._RUN_DIR_FMT)
        self.assertEqual(result, '20260305003000')

    def test_non_utc_aware_input_is_converted(self):
        # Passing the same instant as a tz-aware Europe/Zurich datetime
        # must produce the same UTC wall-clock string.
        result = get_utctimestamp(self._SAMPLE_ZURICH, fmt=self._RUN_DIR_FMT)
        self.assertEqual(result, '20260305003000')

    def test_default_fmt_produces_human_readable_utc(self):
        # The function's default ``fmt`` is ``'%Y-%b-%d %H:%M:%S'``. This
        # test pins the full default-fmt output so a change to either the
        # fmt default or the rendering path is caught. Also covers the
        # default-fmt path that the previous hypothesis test used to
        # exercise with random datetimes.
        result = get_utctimestamp(self._SAMPLE_UTC)
        self.assertEqual(result, '2026-Mar-05 00:30:00')

    def test_default_now_is_resolved_at_call_time(self):
        # When called with no ``thedate`` argument, the current UTC time
        # must be evaluated on each call rather than once at import time.
        # The previous signature used a mutable default
        # (``thedate=datetime.utcnow()``) which only ran at import — this
        # test guards against that regression. We patch the module's
        # ``datetime`` and assert the call-time ``now()`` is used.
        fake_now = datetime(2030, 1, 2, 3, 4, 5, tzinfo=pytz.utc)
        with patch('oasislmf.utils.data.datetime') as mock_datetime:
            mock_datetime.now.return_value = fake_now
            result = get_utctimestamp(fmt=self._RUN_DIR_FMT)
        self.assertEqual(result, '20300102030405')

    @skipUnless(
        hasattr(time, 'tzset'),
        'Flipping TZ mid-process requires POSIX time.tzset()')
    def test_naive_input_is_treated_as_utc(self):
        # The function's name says ``utctimestamp`` — a naive datetime
        # must be interpreted as a UTC wall-clock, NOT as local time.
        # CPython's ``naive.astimezone()`` treats naive datetimes as
        # local, and that's precisely what made the default-argument
        # path of the previous implementation wrong on any non-UTC box
        # (issue #1936). This test pins the desired contract so a
        # well-meaning future edit can't silently reintroduce the
        # off-by-local-offset bug. Skipped on non-POSIX platforms
        # because flipping ``os.environ['TZ']`` without ``tzset()`` has
        # no effect on the process's local-time view.
        original_tz = os.environ.get('TZ')
        try:
            for tz_name in ('UTC', 'Europe/Zurich', 'Pacific/Auckland'):
                os.environ['TZ'] = tz_name
                time.tzset()
                naive = datetime(2026, 3, 5, 0, 30, 0)
                result = get_utctimestamp(naive, fmt=self._RUN_DIR_FMT)
                self.assertEqual(
                    result, '20260305003000',
                    f'naive input drifted under TZ={tz_name!r}')
        finally:
            if original_tz is None:
                os.environ.pop('TZ', None)
            else:
                os.environ['TZ'] = original_tz
            time.tzset()

    @skipUnless(
        hasattr(time, 'tzset'),
        'Flipping TZ mid-process requires POSIX time.tzset()')
    def test_output_is_stable_across_process_timezone(self):
        # Regression guard: the run-directory timestamp must not depend
        # on the TZ env var of the process, even for tz-aware inputs.
        # This is a forward guard — if a future edit reintroduces a
        # local-time conversion step, this test catches it under any
        # non-UTC TZ. Skipped on non-POSIX platforms for the same reason
        # as ``test_naive_input_is_treated_as_utc``.
        original_tz = os.environ.get('TZ')
        try:
            for tz_name in ('UTC', 'Europe/Zurich', 'Pacific/Auckland'):
                os.environ['TZ'] = tz_name
                time.tzset()
                result = get_utctimestamp(
                    self._SAMPLE_UTC, fmt=self._RUN_DIR_FMT)
                self.assertEqual(
                    result, '20260305003000',
                    f'timestamp drifted under TZ={tz_name!r}')
        finally:
            if original_tz is None:
                os.environ.pop('TZ', None)
            else:
                os.environ['TZ'] = original_tz
            time.tzset()


class TestValidateVulnerabilityReplacements(TestCase):

    def setUp(self):
        # Mock logger
        self.logger_patch = patch('oasislmf.utils.data.logger')
        self.mock_logger = self.logger_patch.start()

    def tearDown(self):
        self.logger_patch.stop()

    def test_no_vulnerability_replacements(self):
        with patch('oasislmf.utils.data.analysis_settings_loader', return_value={}):
            result = validate_vulnerability_replacements('dummy_path')
            self.assertFalse(result)

    def test_valid_dict_vulnerability_replacements(self):
        with patch('oasislmf.utils.data.analysis_settings_loader', return_value={'vulnerability_adjustments': {
            'replace_data': {'2': [[1, 1, 0.5]]}}
        }):
            result = validate_vulnerability_replacements('dummy_path')
            self.assertTrue(result)
            self.mock_logger.info.assert_called_with('Vulnerability replacements are specified in the analysis settings file')

    def test_valid_csv_file_vulnerability_replacements(self):
        # Mock pandas read_csv to return a valid dataframe
        mock_df = pd.DataFrame({'vulnerability_id': [2], 'intensity_bin_id': [1], 'damage_bin_id': [1], 'probability': [0.5]})
        with patch('pandas.read_csv', return_value=mock_df):
            with patch('oasislmf.utils.data.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                    'replace_file': 'valid_path.csv'}}):
                with patch('os.path.isfile', return_value=True):
                    result = validate_vulnerability_replacements('dummy_path')
                    # Check that the log contains the expected substrings
                    self.assertTrue(result)
                    message_found = any('Vulnerability replacements found in file:' in args[0] and 'valid_path.csv' in args[0]
                                        for args, _ in self.mock_logger.info.call_args_list)
                    self.assertTrue(message_found, "Expected log message not found")

    def test_invalid_csv_file_path_vulnerability_replacements(self):
        with patch('oasislmf.utils.data.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                'replace_file': 'invalid_path.csv'}}):
            with patch('os.path.isfile', return_value=False):
                result = validate_vulnerability_replacements('dummy_path')
                self.assertFalse(result)
                message_found = any('Vulnerability replacements file does not exist:' in args[0] and 'invalid_path.csv' in args[0]
                                    for args, _ in self.mock_logger.warning.call_args_list)
                self.assertTrue(message_found, "Expected log message not found")

    def test_invalid_csv_file_columns_vulnerability_replacements(self):
        # Mock invalid CSV contents
        mock_invalid_df = pd.DataFrame({'vulnerability_id': 3, 'wrong_field': "content", 'intensity_bin_id': [1],
                                        'damage_bin_id': [1], 'probability': [0.5]})
        with patch('pandas.read_csv', return_value=mock_invalid_df):
            with patch('oasislmf.utils.data.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                    'replace_file': 'invalid_contents.csv'}}):
                with patch('os.path.isfile', return_value=True):
                    validate_vulnerability_replacements('dummy_path')
                    message_found = any('does not have the expected columns.' in args[0] and 'invalid_contents.csv' in args[0]
                                        for args, _ in self.mock_logger.warning.call_args_list)
                    self.assertTrue(message_found, "Expected log message not found")

    def test_invalid_csv_file_contents_int_vulnerability_replacements(self):
        # Mock invalid CSV contents
        mock_invalid_df = pd.DataFrame({'vulnerability_id': 3, 'intensity_bin_id': ['O'], 'damage_bin_id': [1], 'probability': [1.5]})
        with patch('pandas.read_csv', return_value=mock_invalid_df):
            with patch('oasislmf.utils.data.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                    'replace_file': 'invalid_contents.csv'}}):
                with patch('os.path.isfile', return_value=True):
                    validate_vulnerability_replacements('dummy_path')
                    message_found = any('Vulnerability replacements file is not valid' in args[0] and 'invalid_contents.csv' in args[0]
                                        for args, _ in self.mock_logger.warning.call_args_list)
                    self.assertTrue(message_found, "Expected log message not found")

    def test_invalid_csv_file_contents_vulnerability_replacements(self):
        # Mock invalid CSV contents
        mock_invalid_df = pd.DataFrame({'vulnerability_id': 3, 'intensity_bin_id': [1], 'damage_bin_id': [1], 'probability': [1.5]})
        with patch('pandas.read_csv', return_value=mock_invalid_df):
            with patch('oasislmf.utils.data.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                    'replace_file': 'invalid_contents.csv'}}):
                with patch('os.path.isfile', return_value=True):
                    validate_vulnerability_replacements('dummy_path')
                    message_found = any('Vulnerability replacements file is not valid' in args[0] and 'invalid_contents.csv' in args[0]
                                        for args, _ in self.mock_logger.warning.call_args_list)
                    self.assertTrue(message_found, "Expected log message not found")


class TestValidateVulnCsvProbabilityDtype(TestCase):
    """The probability dtype branch of validate_vuln_csv_contents.

    Its reject path is reached by no other test in this file: every fixture uses a float64
    probability column, so only the accept branch ever runs.
    """

    def setUp(self):
        self.logger_patch = patch('oasislmf.utils.data.logger')
        self.mock_logger = self.logger_patch.start()

    def tearDown(self):
        self.logger_patch.stop()

    def _validate(self, probability):
        rows = len(probability)
        vuln_df = pd.DataFrame({
            'vulnerability_id': [2] * rows, 'intensity_bin_id': [1] * rows,
            'damage_bin_id': [1] * rows, 'probability': probability,
        })
        with patch('pandas.read_csv', return_value=vuln_df):
            return validate_vuln_csv_contents('any_path.csv')

    def test_float_probability_is_accepted(self):
        self.assertTrue(self._validate([0.5, 1.0, 0.0]))

    def test_integer_probability_is_accepted(self):
        # 0 and 1 are legal probabilities, and such a column reads back from a csv as int64
        self.assertTrue(self._validate([0, 1]))

    def test_probability_outside_the_unit_interval_is_rejected(self):
        self.assertFalse(self._validate([1.5]))

    def test_boolean_probability_is_rejected(self):
        """A True/False column compares inside [0, 1] but is not a probability column.

        The per-value ``isinstance(x, (int, float))`` check this replaced accepted it, because
        bool is a subclass of int, so True passed as the probability 1.
        """
        self.assertFalse(self._validate([True, False]))

    def test_object_probability_is_rejected(self):
        """An object column is rejected even when every value in it is a python number.

        ``Series.apply`` unboxes to python scalars, so the check this replaced saw plain floats
        here and accepted them. pd.read_csv cannot produce this, but the tests in this file mock
        read_csv and inject frames directly, so it is reachable from a fixture.
        """
        self.assertFalse(self._validate(pd.Series([0.5, 0.25], dtype=object)))

    def test_non_numeric_probability_is_rejected(self):
        """The rejection must be reported as such whatever dtype the strings arrive as.

        pandas is moving to a dedicated string dtype, and np.issubdtype cannot interpret one --
        it raises, and the outer except turns a plain 'this column is not numeric' into an
        internal error message, which is not what a file validator should tell a user.
        """
        for dtype in [None, 'object', 'string']:
            with self.subTest(dtype=dtype):
                self.assertFalse(self._validate(pd.Series(['most of it'], dtype=dtype)))
                self.mock_logger.warning.assert_called_with(
                    'probability column must contain numeric values.')

    def test_nullable_extension_dtype_probability_is_accepted(self):
        """A nullable Float64 column is a numeric probability column like any other."""
        self.assertTrue(self._validate(pd.array([0.5, 0.25], dtype='Float64')))
        self.assertFalse(self._validate(pd.array([0.5, 1.25], dtype='Float64')))
        self.mock_logger.warning.assert_called_with('probability column must contain values between 0 and 1.')

    def test_missing_probability_is_rejected(self):
        """A missing value is not a probability in [0, 1], whichever dtype carries it.

        ``between`` yields False for a float64 NaN but pd.NA for a nullable one, and ``all()``
        skips NA by default, so the same missing value was rejected in a float64 column and
        accepted in a nullable one.
        """
        for probability in [pd.array([0.5, None], dtype='Float64'),
                            pd.array([1, None], dtype='Int64'),
                            [0.5, float('nan')]]:
            with self.subTest(dtype=getattr(probability, 'dtype', 'float64')):
                self.assertFalse(self._validate(probability))
                self.mock_logger.warning.assert_called_with(
                    'probability column must contain values between 0 and 1.')


class TestValidateAnalysisOedFields(TestCase):
    def setUp(self):
        self.logger_patch = patch('oasislmf.utils.data.logger')
        self.mock_logger = self.logger_patch.start()

    def tearDown(self):
        self.logger_patch.stop()

    def test_none_analysis_settings_returns_empty_sets(self):
        exposure_data = MagicMock()
        valid, invalid = validate_analysis_oed_fields(None, exposure_data, "gul")
        self.assertEqual(valid, set())
        self.assertEqual(invalid, set())

    def test_no_summaries_key(self):
        with patch('oasislmf.utils.data.analysis_settings_loader', return_value={}):
            exposure_data = MagicMock()
            valid, invalid = validate_analysis_oed_fields("dummy_path", exposure_data, "gul")
            self.assertEqual(valid, set())
            self.assertEqual(invalid, set())

    def test_summary_without_oed_fields_is_skipped(self):
        with patch('oasislmf.utils.data.analysis_settings_loader',
                   return_value={"gul_summaries": [{"randomKey": "randomValue"}]}):
            exposure_data = MagicMock()
            valid, invalid = validate_analysis_oed_fields("dummy_path", exposure_data, "gul")
            self.assertEqual(valid, set())
            self.assertEqual(invalid, set())

    def test_valid_oed_fields(self):
        with patch('oasislmf.utils.data.analysis_settings_loader',
                   return_value={"gul_summaries": [{"oed_fields": ["A", "B"]}]}):
            exposure_data = MagicMock()
            exposure_data.get_input_fields.side_effect = (
                lambda part: ["A", "B"] if part == "Loc" else ["A"]
            )

            with patch('oasislmf.utils.data.OedSchema.column_to_field') as mock_ctf:
                mock_ctf.side_effect = [
                    {"A": "x", "B": "y"},  # Return for "Loc"
                    {"A": "z"},            # Return for "Acc"
                ]

                valid, invalid = validate_analysis_oed_fields("dummy_path", exposure_data, "gul")

                self.assertEqual(valid, {"A", "B"})
                self.assertEqual(invalid, set())

    def test_invalid_fields_detected(self):
        with patch('oasislmf.utils.data.analysis_settings_loader',
                   return_value={"gul_summaries": [{"oed_fields": ["A", "XX"]}]}):
            exposure_data = MagicMock()
            exposure_data.get_input_fields.side_effect = (
                lambda part: ["A"] if part == "Loc" else []
            )

            with patch('oasislmf.utils.data.OedSchema.column_to_field') as mock_ctf:
                mock_ctf.side_effect = [
                    {"A": "ok"},  # Return for Loc
                    {},           # Return for Acc
                ]

                valid, invalid = validate_analysis_oed_fields("dummy_path", exposure_data, "gul")

                self.assertEqual(valid, {"A"})
                self.assertEqual(invalid, {"XX"})

    def test_multiple_summaries_aggregate(self):
        with patch('oasislmf.utils.data.analysis_settings_loader',
                   return_value={"gul_summaries": [
                       {"oed_fields": ["A", "B"]},
                       {"oed_fields": ["B", "C", "X"]},
                   ]}):
            exposure_data = MagicMock()
            exposure_data.get_input_fields.side_effect = (
                lambda part: ["A", "B", "C"] if part == "Loc" else []
            )

            with patch('oasislmf.utils.data.OedSchema.column_to_field') as mock_ctf:
                mock_ctf.side_effect = [
                    {"A": "ok", "B": "ok"}, {},  # Return for summary 1 (Loc, Acc)
                    {"B": "ok", "C": "ok"}, {},  # Return for summary 2 (Loc, Acc)
                ]

                valid, invalid = validate_analysis_oed_fields("dummy", exposure_data, "gul")

                self.assertEqual(valid, {"A", "B", "C"})
                self.assertEqual(invalid, {"X"})


class TestOedDataTypes(TestCase):

    def setUp(self):
        # Set vaild types
        self.valid_str_types = (
            str,
            pd.Categorical,
        )
        self.valid_int_types = (
            int,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        )
        self.valid_float_types = (
            float,
            np.single,
            np.double,
            np.longdouble,
            np.float32,
            np.float64
        )

    @settings(max_examples=10, deadline=None)
    @given(
        data=fixed_dictionaries({
            "PortNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocGroup": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CorrelationGroup": sampled_from([np.nan, str(1), int(1), float(1)]),
            "IsPrimary": sampled_from([np.nan, str(1), int(1), float(1)]),
            "IsTenant": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingID": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocInceptionDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocExpiryDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PercentComplete": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CompletionDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CountryCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Latitude": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Longitude": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StreetAddress": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PostalCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "City": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AreaCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AreaName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogScheme1": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogName1": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogScheme2": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogName2": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogScheme3": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogName3": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogScheme4": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogName4": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogScheme5": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeogName5": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AddressMatch": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GeocodeQuality": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Geocoder": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OrgOccupancyScheme": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OrgOccupancyCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OrgConstructionScheme": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OrgConstructionCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OccupancyCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ConstructionCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "YearBuilt": sampled_from([np.nan, str(1), int(1), float(1)]),
            "NumberOfStoreys": sampled_from([np.nan, str(1), int(1), float(1)]),
            "NumberOfBuildings": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloorArea": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloorAreaUnit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocUserDef1": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocUserDef2": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocUserDef3": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocUserDef4": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocUserDef5": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FlexiLocZZZ": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FlexiLocTEST": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocPerilsCovered": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingTIV": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OtherTIV": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ContentsTIV": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BITIV": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BIPOI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocCurrency": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocGrossPremium": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocTax": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocBrokerage": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocNetPremium": sampled_from([np.nan, str(1), int(1), float(1)]),
            "NonCatGroundUpLoss": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocParticipation": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PayoutBasis": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsTag": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondPriority": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMinDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMaxDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMinDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMaxDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMinDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMaxDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMinDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMaxDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMinDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMaxDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDedType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMinDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocMaxDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimit1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimit2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimit3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimit4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimit5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimitType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocLimit6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BIWaitingPeriod": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocPeril": sampled_from([np.nan, str(1), int(1), float(1)]),
            "YearUpgraded": sampled_from([np.nan, str(1), int(1), float(1)]),
            "SurgeLeakage": sampled_from([np.nan, str(1), int(1), float(1)]),
            "SprinklerType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PercentSprinklered": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofCover": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofYearBuilt": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofGeometry": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofEquipment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofFrame": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofMaintenance": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingCondition": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofAttachedStructures": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofDeck": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofPitch": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofAnchorage": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofDeckAttachment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RoofCoverAttachment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GlassType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LatticeType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloodZone": sampled_from([np.nan, str(1), int(1), float(1)]),
            "SoftStory": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Basement": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BasementLevelCount": sampled_from([np.nan, str(1), int(1), float(1)]),
            "WindowProtection": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FoundationType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "WallAttachedStructure": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AppurtenantStructure": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ConstructionQuality": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GroundEquipment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "EquipmentBracing": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Flashing": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingShape": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ShapeIrregularity": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Pounding": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Ornamentation": sampled_from([np.nan, str(1), int(1), float(1)]),
            "SpecialEQConstruction": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Retrofit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CrippleWall": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FoundationConnection": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ShortColumn": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Fatigue": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Cladding": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BIPreparedness": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BIRedundancy": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FirstFloorHeight": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FirstFloorHeightUnit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Datum": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GroundElevation": sampled_from([np.nan, str(1), int(1), float(1)]),
            "GroundElevationUnit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Tank": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Redundancy": sampled_from([np.nan, str(1), int(1), float(1)]),
            "InternalPartition": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ExternalDoors": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Torsion": sampled_from([np.nan, str(1), int(1), float(1)]),
            "MechanicalEquipmentSide": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ContentsWindVuln": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ContentsFloodVuln": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ContentsQuakeVuln": sampled_from([np.nan, str(1), int(1), float(1)]),
            "SmallDebris": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloorsOccupied": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloodDefenseHeight": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloodDefenseHeightUnit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FloodDebrisResilience": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BaseFloodElevation": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BaseFloodElevationUnit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingHeight": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingHeightUnit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingValuation": sampled_from([np.nan, str(1), int(1), float(1)]),
            "TreeExposure": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Chimney": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Packaging": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Protection": sampled_from([np.nan, str(1), int(1), float(1)]),
            "SalvageProtection": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ValuablesStorage": sampled_from([np.nan, str(1), int(1), float(1)]),
            "DaysHeld": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BrickVeneer": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FEMACompliance": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CustomFloodSOP": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CustomFloodZone": sampled_from([np.nan, str(1), int(1), float(1)]),
            "MultiStoryHall": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BuildingExteriorOpening": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ServiceEquipmentProtection": sampled_from([np.nan, str(1), int(1), float(1)]),
            "TallOneStory": sampled_from([np.nan, str(1), int(1), float(1)]),
            "TerrainRoughness": sampled_from([np.nan, str(1), int(1), float(1)]),
            "NumberOfEmployees": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Payroll": sampled_from([np.nan, str(1), int(1), float(1)]),
        })
    )
    def test_location_dtypes_loaded_correctly(self, data):
        df = pd.DataFrame(data, index=[0])
        oed_exposure = OedExposure(**{'location': df, 'use_field': True})
        df_result = prepare_location_df(oed_exposure.location.dataframe)

        ods_fields = oed_exposure.get_input_fields(oed_exposure.location.oed_type)
        loc_expected_dtypes = {field_info['Input Field Name']: field_info for field_info in ods_fields.values()}

        for col in df_result.columns:
            if col in loc_expected_dtypes:
                dtype_expected = loc_expected_dtypes[col]['pd_dtype']
                dtype_found = type(df_result[col][0])
                print(f'{col} - Expected: {dtype_expected}, Found: {dtype_found}')
                if dtype_expected == 'str':
                    self.assertTrue(isinstance(df_result[col][0], self.valid_str_types))
                elif dtype_expected == 'int':
                    self.assertTrue(isinstance(df_result[col][0], self.valid_int_types))
                elif dtype_expected == 'float':
                    self.assertTrue(isinstance(df_result[col][0], self.valid_float_types))

            elif col.startswith('FlexiLoc'):
                dtype_expected = loc_expected_dtypes['FlexiLocZZZ']['pd_dtype']
                dtype_found = type(df_result[col][0])
                print(f'{col} - Expected: {dtype_expected}, Found: {dtype_found}')
                self.assertTrue(isinstance(df_result[col][0], self.valid_str_types))

    @pytest.mark.skip(reason='Needs implementing')
    @settings(max_examples=10, deadline=None)
    @given(
        data=fixed_dictionaries({
            "AccCurrency": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccDedType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccGroup": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimit1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimit2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimit3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimit4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimit5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimit6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccLimitType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMaxDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMaxDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMaxDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMaxDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMaxDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMaxDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMinDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMinDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMinDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMinDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMinDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccMinDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccPeril": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccStatus": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccUserDef1": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccUserDef2": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccUserDef3": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccUserDef4": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AccUserDef5": sampled_from([np.nan, str(1), int(1), float(1)]),
            "BranchName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CedantName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondDedType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimit1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimit2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimit3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimit4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimit5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimit6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondLimitType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMaxDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMaxDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMaxDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMaxDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMaxDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMaxDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMinDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMinDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMinDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMinDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMinDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondMinDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CondPeril": sampled_from([np.nan, str(1), int(1), float(1)]),
            "DeductibleBuilding": sampled_from([np.nan, str(1), int(1), float(1)]),
            "DeductibleBuildingContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "DeductibleContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "EndTriggerBuilding": sampled_from([np.nan, str(1), int(1), float(1)]),
            "EndTriggerBuildingContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "EndTriggerContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ExpiringAccNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ExpiringPolNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FlexiAccZZZ": sampled_from([np.nan, str(1), int(1), float(1)]),
            "FlexiPolZZZ": sampled_from([np.nan, str(1), int(1), float(1)]),
            "HoursClause": sampled_from([np.nan, str(1), int(1), float(1)]),
            "IsLimitAtDamage": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LOB": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LayerAttachment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LayerLimit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LayerNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LayerParticipation": sampled_from([np.nan, str(1), int(1), float(1)]),
            "MinimumTIV": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PayOutBuilding": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PayOutBuildingContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PayOutContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolBrokerage": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolDedType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolExpiryDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolGrossPremium": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolInceptionDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimit1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimit2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimit3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimit4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimit5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimit6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitCode1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitCode2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitCode3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitCode4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitCode5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitCode6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitType1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitType2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitType3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitType4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitType5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolLimitType6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMaxDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMaxDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMaxDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMaxDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMaxDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMaxDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMinDed1Building": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMinDed2Other": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMinDed3Contents": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMinDed4BI": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMinDed5PD": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolMinDed6All": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolNetPremium": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolPeril": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolPerilsCovered": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolStatus": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolTax": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolUserDef1": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolUserDef2": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolUserDef3": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolUserDef4": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolUserDef5": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PortName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PortNotes": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PortNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ProducerName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ScaleFactor": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StartTriggerBuilding": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StartTriggerBuildingContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StartTriggerContent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StepFunctionName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StepNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "StepTriggerType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Underwriter": sampled_from([np.nan, str(1), int(1), float(1)]),
        })
    )
    def test_accounts_loaded_correctly(self, data):
        pass

    @pytest.mark.skip(reason='Needs implementing')
    @settings(max_examples=10, deadline=None)
    @given(
        data=fixed_dictionaries({
            "AggAttachment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AggLimit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AggPeriod": sampled_from([np.nan, str(1), int(1), float(1)]),
            "AttachmentBasis": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CededPercent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "DeemedPercentPlaced": sampled_from([np.nan, str(1), int(1), float(1)]),
            "InuringPriority": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OccAttachment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OccFranchiseDed": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OccLimit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "OccReverseFranchise": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PlacedPercent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsCurrency": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsExpiryDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsFXrate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsInceptionDate": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsLayerNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsPeril": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsPremium": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsType": sampled_from([np.nan, str(1), int(1), float(1)]),
            "Reinstatement": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinstatementCharge": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RiskAttachment": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RiskLimit": sampled_from([np.nan, str(1), int(1), float(1)]),
            "TreatyShare": sampled_from([np.nan, str(1), int(1), float(1)]),
            "UseReinsDates": sampled_from([np.nan, str(1), int(1), float(1)]),
        })
    )
    def test_ri_info_loaded_correctly(self, data):
        pass

    @pytest.mark.skip(reason='Needs implementing')
    @settings(max_examples=10, deadline=None)
    @given(
        data=fixed_dictionaries({
            "AccNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CedantName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CededPercent": sampled_from([np.nan, str(1), int(1), float(1)]),
            "CountryCode": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LOB": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocGroup": sampled_from([np.nan, str(1), int(1), float(1)]),
            "LocNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PolNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "PortNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ProducerName": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsNumber": sampled_from([np.nan, str(1), int(1), float(1)]),
            "ReinsTag": sampled_from([np.nan, str(1), int(1), float(1)]),
            "RiskLevel": sampled_from([np.nan, str(1), int(1), float(1)]),
        })
    )
    def test_ri_scope_loaded_correctly(self, data):
        pass


def test_structured_dtype_to_pandas_matches_inline_idiom():
    """structured_dtype_to_pandas reproduces the {col: dtype} map built inline
    from a numpy structured dtype's fields."""
    np_dtype = np.dtype([('item_id', 'i4'), ('coverage_id', 'i4'), ('tiv', 'f8')])
    expected = {col: dtype for col, (dtype, _) in np_dtype.fields.items()}
    assert structured_dtype_to_pandas(np_dtype) == expected
    assert structured_dtype_to_pandas(np_dtype) == {
        'item_id': np.dtype('i4'), 'coverage_id': np.dtype('i4'), 'tiv': np.dtype('f8'),
    }


def test_assign_risk_ids_matches_previous_implementations():
    """assign_risk_ids must reproduce, exactly, the two former inline blocks in
    gul_inputs and il_inputs across aggregate / non-aggregate / zero-count rows."""
    base = pd.DataFrame({
        'building_id': [3, 5, 7, 2, 0],
        'NumberOfBuildings': [3, 0, 7, 0, 4],
        'IsAggregate': [1, 1, 0, 0, 1],
    })

    # Former gul_inputs block (single combined .loc assignment)
    old_gul = base.copy()
    old_gul[['risk_id', 'NumberOfRisks']] = old_gul[['building_id', 'NumberOfBuildings']]
    old_gul.loc[old_gul['IsAggregate'] == 0, ['risk_id', 'NumberOfRisks']] = 1, 1
    old_gul.loc[old_gul['NumberOfRisks'] == 0, 'NumberOfRisks'] = 1

    # Former il_inputs block (two separate .loc assignments)
    old_il = base.copy()
    old_il[['risk_id', 'NumberOfRisks']] = old_il[['building_id', 'NumberOfBuildings']]
    old_il.loc[old_il['IsAggregate'] == 0, 'risk_id'] = 1
    old_il.loc[old_il['IsAggregate'] == 0, 'NumberOfRisks'] = 1
    old_il.loc[old_il['NumberOfRisks'] == 0, 'NumberOfRisks'] = 1

    result = assign_risk_ids(base.copy())

    cols = ['risk_id', 'NumberOfRisks']
    pd_assert_frame_equal(result[cols], old_gul[cols])
    pd_assert_frame_equal(result[cols], old_il[cols])
    # explicit expected values, so the test also guards the semantics themselves
    assert result['risk_id'].tolist() == [3, 5, 1, 1, 0]
    assert result['NumberOfRisks'].tolist() == [3, 1, 1, 1, 4]


@pytest.mark.parametrize('files, expected', [
    (['input/analysis_settings.json'], 'input/analysis_settings.json'),
    (['analysis_settings.json'], 'analysis_settings.json'),
    (['input/analysis_settings.json', 'analysis_settings.json'], 'input/analysis_settings.json'),
    ([], None),
])
def test_get_run_analysis_settings_fp(tmp_path, files, expected):
    (tmp_path / 'input').mkdir()
    for name in files:
        (tmp_path / name).write_text('{}')
    result = get_run_analysis_settings_fp(str(tmp_path))
    assert result == (None if expected is None else os.path.join(str(tmp_path), expected))
