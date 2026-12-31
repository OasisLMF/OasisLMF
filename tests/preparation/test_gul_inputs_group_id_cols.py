"""Cover how process_group_id_cols filters the requested group id columns against the exposure."""

import warnings

import pytest

from oasislmf.preparation.gul_inputs import PERIL_CORRELATION_GROUP_COL, process_group_id_cols
from oasislmf.utils.defaults import DAMAGE_GROUP_ID_COLS

EXPOSURE_COLUMNS = ['loc_id', 'PortNumber', 'AccNumber', 'LocNumber']


def test_adjacent_missing_columns_are_all_removed_with_a_warning_each():
    with pytest.warns(UserWarning) as record:
        result = process_group_id_cols(['PortNumber', 'GeogName1', 'GeogName2', 'LocNumber'],
                                       EXPOSURE_COLUMNS, has_correlation_groups=False)

    assert result == ['PortNumber', 'LocNumber']
    messages = [str(warning.message) for warning in record]
    assert sum('GeogName1' in message for message in messages) == 1
    assert sum('GeogName2' in message for message in messages) == 1


@pytest.mark.parametrize('has_correlation_groups', [False, True])
def test_input_list_is_left_unchanged(has_correlation_groups):
    group_id_cols = ['PortNumber', 'GeogName1', 'GeogName2', 'LocNumber']

    with pytest.warns(UserWarning):
        process_group_id_cols(group_id_cols, EXPOSURE_COLUMNS, has_correlation_groups=has_correlation_groups)

    assert group_id_cols == ['PortNumber', 'GeogName1', 'GeogName2', 'LocNumber']


@pytest.mark.parametrize('group_id_cols', [['PortNumber', 'LocNumber'],
                                           ['PortNumber', PERIL_CORRELATION_GROUP_COL, 'LocNumber']])
def test_correlation_groups_add_the_peril_correlation_group_column_once(group_id_cols):
    result = process_group_id_cols(group_id_cols, EXPOSURE_COLUMNS, has_correlation_groups=True)

    assert result.count(PERIL_CORRELATION_GROUP_COL) == 1
    assert [col for col in result if col != PERIL_CORRELATION_GROUP_COL] == ['PortNumber', 'LocNumber']


@pytest.mark.parametrize('has_correlation_groups, expected', [
    (False, list(DAMAGE_GROUP_ID_COLS)),
    (True, DAMAGE_GROUP_ID_COLS + [PERIL_CORRELATION_GROUP_COL]),
])
def test_every_column_missing_falls_back_to_the_default_columns(has_correlation_groups, expected):
    """With correlations on, peril_correlation_group alone would group the whole portfolio together."""
    group_id_cols = ['GeogName1', 'GeogName2']
    default_cols = list(DAMAGE_GROUP_ID_COLS)

    with pytest.warns(UserWarning) as record:
        result = process_group_id_cols(group_id_cols, EXPOSURE_COLUMNS, has_correlation_groups=has_correlation_groups)

    assert result == expected
    assert group_id_cols == ['GeogName1', 'GeogName2']
    assert DAMAGE_GROUP_ID_COLS == default_cols
    messages = [str(warning.message) for warning in record]
    assert len(messages) == 3
    assert 'using the default group id columns' in messages[-1]


@pytest.mark.parametrize('has_correlation_groups, expected', [
    (False, list(DAMAGE_GROUP_ID_COLS)),
    (True, DAMAGE_GROUP_ID_COLS + [PERIL_CORRELATION_GROUP_COL]),
])
def test_an_empty_list_uses_the_default_columns_without_a_warning(has_correlation_groups, expected):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = process_group_id_cols([], EXPOSURE_COLUMNS, has_correlation_groups=has_correlation_groups)

    assert result == expected


def test_every_column_missing_uses_the_default_columns_given():
    with pytest.warns(UserWarning):
        result = process_group_id_cols(['GeogName1'], EXPOSURE_COLUMNS, has_correlation_groups=True,
                                       default_group_id_cols=['PortNumber', 'LocNumber'])

    assert result == ['PortNumber', 'LocNumber', PERIL_CORRELATION_GROUP_COL]


@pytest.mark.parametrize('has_correlation_groups, expected', [
    (False, ['PortNumber', 'AccNumber']),
    (True, ['PortNumber', 'AccNumber', PERIL_CORRELATION_GROUP_COL]),
])
def test_default_columns_missing_from_the_exposure_are_left_out(has_correlation_groups, expected):
    """An account-only portfolio, such as cyber, has no LocNumber. The warning names the columns used."""
    with pytest.warns(UserWarning) as record:
        result = process_group_id_cols(['LocNumber'], ['loc_id', 'PortNumber', 'AccNumber'],
                                       has_correlation_groups=has_correlation_groups)

    assert result == expected
    assert "using the default group id columns ['PortNumber', 'AccNumber'] instead" in str(record[-1].message)
