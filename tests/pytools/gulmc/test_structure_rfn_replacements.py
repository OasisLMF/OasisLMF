"""gulmc structure: append_fields and left_join_unique must give the same arrays as the rfn calls they replaced."""
import numpy as np
import numpy.lib.recfunctions as rfn
import pytest

from oasislmf.pytools.common.data import building_count_dtype, oasis_int
from oasislmf.pytools.gulmc.structure import append_fields, left_join_unique


def _items(n):
    rng = np.random.default_rng(0)
    items = np.empty(n, dtype=[('item_id', np.int32), ('coverage_id', np.int32), ('areaperil_id', np.uint64),
                               ('vulnerability_id', np.int32), ('group_id', np.int32),
                               ('damage_correlation_value', np.float32)])
    for name in items.dtype.names:
        items[name] = rng.integers(0, 1_000_000, n)
    return items


def test_append_fields_matches_merge_arrays():
    items = _items(1000)
    fields = [('vulnerability_idx', oasis_int), ('areaperil_agg_vuln_idx', oasis_int),
              ('packed_buildings', building_count_dtype)]

    expected = rfn.merge_arrays((items, np.empty(items.shape, dtype=fields)), flatten=True)
    result = append_fields(items, fields)

    assert result.dtype == expected.dtype
    for name in items.dtype.names:
        np.testing.assert_array_equal(result[name], expected[name])


def test_append_fields_new_fields_are_writable_and_original_untouched():
    items = _items(10)
    original = items.copy()

    result = append_fields(items, [('group_seq_id', np.int32), ('hazard_group_seq_id', np.int32)])
    result['group_seq_id'] = np.arange(10)
    result['item_id'] = -1

    np.testing.assert_array_equal(result['group_seq_id'], np.arange(10))
    np.testing.assert_array_equal(items, original)


def test_append_fields_empty():
    result = append_fields(_items(0), [('group_seq_id', np.int32)])
    assert result.shape == (0,)
    assert result.dtype.names[-1] == 'group_seq_id'


CORR_DEFAULTS = {'peril_correlation_group': 0, 'damage_correlation_value': 0., 'hazard_group_id': 0}


def _correlations(item_ids, key_dtype=np.int32):
    rng = np.random.default_rng(1)
    corr = np.empty(len(item_ids), dtype=[('item_id', key_dtype), ('peril_correlation_group', np.int32),
                                          ('damage_correlation_value', np.float32), ('hazard_group_id', np.int32)])
    corr['item_id'] = item_ids
    corr['peril_correlation_group'] = rng.integers(1, 10, len(item_ids))
    corr['damage_correlation_value'] = rng.random(len(item_ids))
    corr['hazard_group_id'] = rng.integers(1, 1000, len(item_ids))
    return corr


def _shuffled_items(n):
    items = _items(n)
    items['item_id'] = np.random.default_rng(2).permutation(n) + 1
    return items


def _assert_same_as_join_by(left, right, defaults):
    expected = rfn.join_by('item_id', left, right, jointype='leftouter', usemask=False, defaults=defaults)
    result = left_join_unique('item_id', left, right, defaults)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('right_ids', [
    pytest.param(lambda n: np.arange(n, 0, -1), id='all matched, reverse order'),
    pytest.param(lambda n: np.arange(1, n + 1)[::3], id='some left rows unmatched'),
    pytest.param(lambda n: np.arange(1, 2 * n + 1), id='extra right rows dropped'),
    pytest.param(lambda n: np.arange(n + 1, 2 * n + 1), id='nothing matched'),
])
def test_left_join_unique_matches_join_by(right_ids):
    items = _shuffled_items(500)
    _assert_same_as_join_by(items, _correlations(right_ids(500)), CORR_DEFAULTS)


def test_left_join_unique_wider_right_key():
    items = _shuffled_items(100)
    _assert_same_as_join_by(items, _correlations(np.arange(1, 101), key_dtype=np.int64), CORR_DEFAULTS)


@pytest.mark.parametrize('left, right, defaults', [
    pytest.param(_shuffled_items(50), _correlations(np.r_[1:26, 1:26]), CORR_DEFAULTS, id='duplicate right key'),
    pytest.param(_shuffled_items(50), _correlations(np.arange(1, 51))[['item_id', 'damage_correlation_value']],
                 {}, id='no default, all matched'),
    pytest.param(_shuffled_items(50), _correlations(np.arange(1, 11)), {'peril_correlation_group': 0},
                 id='no default, unmatched rows'),
    pytest.param(_shuffled_items(0), _correlations(np.arange(1, 11)), CORR_DEFAULTS, id='empty left'),
    pytest.param(_shuffled_items(10), _correlations(np.arange(0)), CORR_DEFAULTS, id='empty right'),
])
def test_left_join_unique_edge_cases_match_join_by(left, right, defaults):
    _assert_same_as_join_by(left, right, defaults)


def test_left_join_unique_name_collision_falls_back_to_join_by():
    items = _shuffled_items(20)
    right = np.zeros(20, dtype=[('item_id', np.int32), ('group_id', np.int32)])
    right['item_id'] = np.arange(1, 21)
    _assert_same_as_join_by(items, right, {'group_id': 0})
