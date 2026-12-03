"""Cover how the keys rows are joined to the locations and reduced to one row per GUL item."""

import logging

import numpy as np
import pandas as pd
import pytest

from oasislmf.pytools.common.data import areaperil_int, items_dtype
from oasislmf.preparation.gul_inputs import get_gul_input_items, prepare_sections_df, write_gul_input_files
from oasislmf.utils.exceptions import OasisException


def make_exposure(num_locations=2):
    return pd.DataFrame({
        'loc_id': range(1, num_locations + 1),
        'PortNumber': '1',
        'AccNumber': '1',
        'LocNumber': [str(loc_id) for loc_id in range(1, num_locations + 1)],
        'BuildingTIV': 1000.,
        'ContentsTIV': 100.,
    })


def make_keys(rows):
    """Keys rows given as (loc_id, coverage_type_id, areaperil_id, vulnerability_id, section_id)."""
    keys = pd.DataFrame(rows, columns=['loc_id', 'coverage_type_id', 'areaperil_id', 'vulnerability_id', 'section_id'])
    keys['peril_id'] = 'WTC'
    keys['status'] = 'success'
    return keys


def sections_of(gul_inputs):
    return sorted(prepare_sections_df(gul_inputs)['section_id'].tolist())


def test_one_row_per_item_keeps_sections_unchanged():
    keys = make_keys([(1, 1, 10, 1, 3), (1, 3, 10, 2, 3), (2, 1, 11, 1, 4), (2, 3, 11, 2, 4)])
    gul_inputs = get_gul_input_items(make_exposure(), keys)

    assert len(gul_inputs) == 4
    assert gul_inputs['section_id'].tolist() == ['3', '3', '4', '4']
    assert sections_of(gul_inputs) == [3, 4]


def test_rows_differing_only_in_section_are_combined(caplog):
    keys = make_keys([
        (1, 1, 10, 1, 5), (1, 1, 10, 1, 2), (1, 1, 10, 1, 5),
        (1, 3, 10, 2, '7;2'), (1, 3, 10, 2, 9),
        (2, 1, 11, 1, 4),
    ])
    with caplog.at_level(logging.WARNING, logger='oasislmf.preparation.gul_inputs'):
        gul_inputs = get_gul_input_items(make_exposure(), keys)

    assert len(gul_inputs) == 3
    assert gul_inputs['section_id'].tolist() == ['2;5', '2;7;9', '4']
    assert sections_of(gul_inputs) == [2, 4, 5, 7, 9]
    assert not caplog.records


def test_rows_differing_in_areaperil_warn_and_keep_the_first(caplog):
    keys = make_keys([(1, 1, 10, 1, 1), (1, 1, 12, 1, 2), (1, 1, 10, 1, 4), (2, 1, 11, 1, 3)])
    with caplog.at_level(logging.WARNING, logger='oasislmf.preparation.gul_inputs'):
        gul_inputs = get_gul_input_items(make_exposure(), keys)

    assert gul_inputs['areaperil_id'].tolist() == [10, 11]
    assert gul_inputs['section_id'].tolist() == ['1;4', '3']
    assert sections_of(gul_inputs) == [1, 3, 4]
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert '1 item(s)' in message
    assert 'loc_id 1 peril WTC coverage type 1 building 1: differing areaperil_id' in message


@pytest.mark.parametrize('bad_section', ['A', float('nan'), '', '2.5', '3;'])
@pytest.mark.parametrize('several_rows', [True, False], ids=['several rows', 'one row'])
def test_invalid_section_raises(bad_section, several_rows):
    keys = make_keys([(1, 1, 10, 1, bad_section)] + [(1, 1, 10, 1, 2)] * several_rows + [(2, 1, 11, 1, 3)])
    with pytest.raises(OasisException, match=r"section_id value\(s\) are missing or not whole numbers, e\.g\. loc_id 1 peril WTC"):
        get_gul_input_items(make_exposure(), keys)


def test_float_sections_are_read_as_whole_numbers():
    # a left join leaves section_id float once a row has none; 3.0 is section 3, not '3.0'
    keys = make_keys([(1, 1, 10, 1, 1.0), (1, 1, 10, 1, 2.0), (2, 1, 11, 1, 3.0)])
    gul_inputs = get_gul_input_items(make_exposure(), keys)

    assert gul_inputs['section_id'].tolist() == ['1;2', '3']
    assert sections_of(gul_inputs) == [1, 2, 3]


def test_keys_columns_are_matched_case_insensitively():
    keys = make_keys([(1, 1, 10, 1, 1), (2, 1, 11, 1, 2)]).rename(columns={
        'loc_id': 'LocID', 'peril_id': 'PerilID', 'coverage_type_id': 'CoverageTypeID',
        'areaperil_id': 'AreaPerilID', 'vulnerability_id': 'VulnerabilityID',
    })
    gul_inputs = get_gul_input_items(make_exposure(), keys)

    assert gul_inputs['loc_id'].tolist() == [1, 2]
    assert gul_inputs['areaperil_id'].tolist() == [10, 11]


@pytest.mark.parametrize('which', ['keys', 'location'])
def test_missing_loc_id_names_the_frame_and_its_columns(which):
    exposure = make_exposure()
    keys = make_keys([(1, 1, 10, 1, 1)])
    if which == 'keys':
        keys = keys.rename(columns={'loc_id': 'locnumber'})
    else:
        exposure = exposure.drop(columns='loc_id')

    with pytest.raises(OasisException, match=f"The {which} dataframe has no 'loc_id' column"):
        get_gul_input_items(exposure, keys)


def test_empty_join_reports_both_sides_loc_ids():
    keys = make_keys([(7, 1, 10, 1, 1), (8, 1, 11, 1, 2)])
    with pytest.raises(OasisException, match=r"matched no row.*keys loc_id values: \[7, 8\].*location loc_id values: \[1, 2\]"):
        get_gul_input_items(make_exposure(), keys)


def test_item_ids_do_not_depend_on_keys_row_order():
    """item_id and coverage_id follow (loc_id, peril_id, coverage_type_id, building_id), not the
    keys row order - which depends on the lookup, e.g. on how many chunks a multiprocessed lookup
    split the locations into (#2211)."""
    exposure = make_exposure(num_locations=3)
    exposure['NumberOfBuildings'] = [1, 2, 1]
    keys = pd.DataFrame(
        [(loc_id, peril_id, cov_type, 10 * loc_id, cov_type)
         for cov_type in (1, 3) for peril_id in ('WTC', 'WSS') for loc_id in (3, 1, 2)],
        columns=['loc_id', 'peril_id', 'coverage_type_id', 'areaperil_id', 'vulnerability_id'])
    keys['status'] = 'success'

    expected = get_gul_input_items(exposure.copy(), keys.copy())
    item_key = ['loc_id', 'peril_id', 'coverage_type_id', 'building_id']
    assert expected[item_key].apply(tuple, axis=1).is_monotonic_increasing
    assert expected['item_id'].tolist() == list(range(1, len(expected) + 1))

    cols = item_key + ['item_id', 'coverage_id', 'areaperil_id', 'vulnerability_id', 'tiv', 'group_id']
    for seed in range(5):
        shuffled = keys.sample(frac=1, random_state=seed).reset_index(drop=True)
        pd.testing.assert_frame_equal(get_gul_input_items(exposure.copy(), shuffled)[cols], expected[cols])


def test_coverages_bin_follows_coverage_id_when_first_peril_lacks_a_coverage(tmp_path):
    """coverage_id is numbered by (loc_id, coverage_type_id, building_id), so it need not follow
    item_id order: here the first peril (WSS) only carries contents. coverages.bin is positional,
    so it must still hold the TIVs in coverage_id order."""
    keys = pd.DataFrame(
        [(1, 'WSS', 3, 10, 3), (1, 'WTC', 1, 10, 1), (1, 'WTC', 3, 10, 3)],
        columns=['loc_id', 'peril_id', 'coverage_type_id', 'areaperil_id', 'vulnerability_id'])
    keys['status'] = 'success'
    gul_inputs = get_gul_input_items(make_exposure(num_locations=1), keys)
    assert gul_inputs[['coverage_type_id', 'coverage_id']].drop_duplicates().values.tolist() == [[3, 2], [1, 1]]

    write_gul_input_files(gul_inputs, str(tmp_path), None, str(tmp_path))
    assert np.fromfile(tmp_path / 'coverages.bin', dtype='f4').tolist() == [1000., 100.]


def test_complex_model_keys_write_items_with_placeholder_ids(tmp_path):
    """Complex model keys carry model_data instead of areaperil and vulnerability ids. The
    placeholder areaperil_id must fit areaperil_int, or the range check on items.bin rejects it (#2197)."""
    keys = pd.DataFrame({'loc_id': [1, 2], 'peril_id': 'WTC', 'coverage_type_id': 1,
                         'model_data': ['{"a": 1}', '{"a": 2}'], 'status': 'success'})
    gul_inputs = get_gul_input_items(make_exposure(), keys)

    write_gul_input_files(gul_inputs, str(tmp_path), None, str(tmp_path))

    items = np.fromfile(tmp_path / 'items.bin', dtype=items_dtype)
    assert items['areaperil_id'].tolist() == [np.iinfo(areaperil_int).max] * 2
    assert items['vulnerability_id'].tolist() == [-1, -1]
