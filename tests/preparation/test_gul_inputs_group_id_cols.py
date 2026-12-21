"""Cover how process_group_id_cols filters the requested group id columns against the exposure."""

import pytest

from oasislmf.preparation.gul_inputs import PERIL_CORRELATION_GROUP_COL, process_group_id_cols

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
