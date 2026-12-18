"""Blended areaperils, end to end through gulmc's and gulpy's run entry points.

Every model here is test_model_1 with its items rewritten: one item per (location, building,
coverage), all on vulnerability 8, and the locations named in gul_summary_map. A blended item is
checked against the same item placed directly on each of its positions: those runs draw the same
random numbers, so a blended sample must equal, exactly, the loss of the position it was placed on.

The two cells are both in test_model_1's footprint and give different losses under vulnerability 8:
``A`` (154) has hazard in every event, ``B`` (101) has none in event 1. ``make_dynamic`` puts them in
two sections of a dynamic footprint, with return periods either side of the items' protection.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oasis_data_manager.filestore.backends.local import LocalStorage
from oasislmf.pytools.common.blended_areaperil import (WEIGHT_COUNT, WEIGHT_EQUAL, WEIGHT_FLOAT, blend_table_dtype,
                                                       build_placement_guide, read_bin, read_csv, select_placement,
                                                       select_placement_guided, validate, write_bin)
from oasislmf.pytools.common.data import correlations_dtype
from oasislmf.pytools.common.event_stream import MEAN_IDX, STD_DEV_IDX
from oasislmf.pytools.getmodel.common import FootprintHeader
from oasislmf.pytools.getmodel.structure import build_structures as build_getmodel_structures
from oasislmf.pytools.converters.bintocsv.manager import bintocsv
from oasislmf.pytools.converters.csvtobin.manager import csvtobin
from oasislmf.pytools.gulmc import items as gulmc_items
from oasislmf.pytools.gulmc import manager as gulmc_manager
from oasislmf.pytools.gulmc.common import GROUP_AREAPERIL_INDEX_TYPE_ENV
from oasislmf.pytools.gulmc.manager import run as run_gulmc
from oasislmf.pytools.gulmc.structure import STRUCTURE_DIR, create_gulmc_structure
from oasislmf.utils.exceptions import OasisException
from oasislmf.validation.model_check.report import CheckReport
from oasislmf.validation.model_check.runner import run_model_check
from tests.pytools.utils import copy_test_model, read_gul_stream, set_coverage_buildings, write_correlations

A, B = 154, 101
OUTSIDE = 999_999  # an areaperil the footprint has no hazard on
BLENDED, BLENDED_2 = 9001, 9002
VULNERABILITY = 8
SAMPLES = 100

THREE_LOCATIONS = [  # item_id, coverage_id, areaperil_id, location, building_id: one building each
    (1, 1, BLENDED, 1, 1),
    (2, 2, BLENDED, 2, 1),
    (3, 3, BLENDED, 3, 1),
]


def blend_rows(positions, blended_id=BLENDED, scheme=1, placement_ids=None):
    """Blend table rows for ``positions``, a list of (weight, areaperil_id); weight None for equal weights.

    The placements are numbered 0, 1, 2... unless ``placement_ids`` gives their ids.
    """
    rows = pd.DataFrame({
        'blended_areaperil_id': blended_id,
        'placement_scheme_id': scheme,
        'placement_id': range(len(positions)) if placement_ids is None else placement_ids,
        'weight': [w for w, _ in positions],
        'areaperil_id': [ap for _, ap in positions],
    })
    return rows.drop(columns='weight') if rows['weight'].isna().all() else rows


def write_model(dst, items, blend=None, dependent_to_source=None, location_ids=None):
    """test_model_1 at ``dst`` with ``items`` and, if given, the blend table ``blend``.

    ``dependent_to_source`` maps a dependent item_id to its source item_id. ``location_ids`` maps a
    location to its LocNumber, which by default is the location's number.
    """
    run_dir = copy_test_model(dst)
    for name in ('items.bin', 'correlations.bin', 'correlations.csv'):
        (run_dir / 'input' / name).unlink(missing_ok=True)
    items = pd.DataFrame(items, columns=['item_id', 'coverage_id', 'areaperil_id', 'location', 'building_id'])
    items['vulnerability_id'] = VULNERABILITY
    items['group_id'] = items['location'] * 1000 + items['building_id']
    items[['item_id', 'coverage_id', 'areaperil_id', 'vulnerability_id', 'group_id']].to_csv(
        run_dir / 'input' / 'items.csv', index=False)
    location_ids = location_ids or {}
    pd.DataFrame({
        'item_id': items['item_id'],
        'PortNumber': '1',
        'AccNumber': 'ACC1',
        'LocNumber': [str(location_ids.get(loc, loc)) for loc in items['location']],
        'building_id': items['building_id'],
    }).to_csv(run_dir / 'input' / 'gul_summary_map.csv', index=False)
    dependent_to_source = dependent_to_source or {}
    write_correlations(run_dir / 'input', items['item_id'].to_numpy(), 0.,
                       source_item_id=[dependent_to_source.get(i, 0) for i in items['item_id']])
    if blend is not None:
        pd.concat(blend if isinstance(blend, list) else [blend]).to_csv(run_dir / 'static' / 'blended_areaperil_id.csv', index=False)
    return run_dir


def placed_on(items, areaperil_id):
    """The items with each blended one placed directly on ``areaperil_id``."""
    return [(i, c, areaperil_id if ap in (BLENDED, BLENDED_2) else ap, loc, b) for i, c, ap, loc, b in items]


def gul_losses(run_dir, sample_size=SAMPLES, effective_damageability=False, alloc_rule=0, loss_threshold=0., debug=0,
               **kwargs):
    """Run gulmc on ``run_dir`` and return its losses indexed by (event_id, item_id, sidx)."""
    out = run_dir / 'gul.bin'
    run_gulmc(run_dir=run_dir, ignore_file_type=set(), file_in=run_dir / 'input' / 'events.bin', file_out=out,
              sample_size=sample_size, loss_threshold=loss_threshold, alloc_rule=alloc_rule, debug=debug, random_generator=2,
              ignore_correlation=False, effective_damageability=effective_damageability, **kwargs)
    return read_gul_stream(out)[2].set_index(['event_id', 'item_id', 'sidx'])['loss']


def sampled(losses):
    return losses[losses.index.get_level_values('sidx') > 0]


def means(losses):
    return losses.xs(MEAN_IDX, level='sidx')


def placements(blended, references):
    """Position of every (item, sample) of a blended run, read from the per-position runs ``references``.

    Asserts that each (item, sample) takes, in every event, the loss of one and the same position.
    Returns a frame indexed by (item_id, sidx): ``position`` (the first that fits) and ``known``,
    False where more than one position fits every event (they all lose nothing, say).
    """
    blended = sampled(blended)
    fits = pd.DataFrame({
        k: (blended == sampled(ref).reindex(blended.index, fill_value=0.)).groupby(level=['item_id', 'sidx']).all()
        for k, ref in enumerate(references)
    })
    unplaced = ~fits.any(axis=1)
    assert not unplaced.any(), f"(item, sample) with no single position behind their losses:\n{fits[unplaced].head()}"
    return pd.DataFrame({'position': fits.to_numpy().argmax(axis=1), 'known': fits.sum(axis=1).to_numpy() == 1},
                        index=fits.index)


# --------------------------------------------------------------------------------------------------
# gulmc
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('weight', [None, 7, 1.], ids=['equal', 'count', 'float'])
@pytest.mark.parametrize('sample_size', [0, 10])
@pytest.mark.parametrize('effective_damageability', [False, True], ids=['eff=False', 'eff=True'])
def test_a_single_position_blend_is_its_areaperil(tmp_path, weight, sample_size, effective_damageability):
    """A blended areaperil of one certain position is the base case: the whole stream is identical."""
    blended = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(weight, A)]))
    direct = write_model(tmp_path / 'direct', placed_on(THREE_LOCATIONS, A))
    gul_losses(blended, sample_size, effective_damageability)
    gul_losses(direct, sample_size, effective_damageability)
    assert (blended / 'gul.bin').read_bytes() == (direct / 'gul.bin').read_bytes()


@pytest.mark.parametrize('weights', [
    [0.2, 0.3, 0.1],                   # float, summing short of 1: some samples unplaced
    [0.25, 0.25, 0.25, 0.25],          # float, summing to 1, on the slices' edges
    [3., 0., 0., 5., 1., 0.],          # counts, with zero weights never selected
    [1.] * 7,                          # equal
    list(np.random.default_rng(0).integers(0, 4, 1000).astype(float)),
], ids=['float_short', 'float_edges', 'counts_zeros', 'equal', 'many'])
def test_guided_placement_selection_is_the_binary_search(weights):
    """The guided lookup gives select_placement's position for every uniform, slice boundaries and u = 1 included."""
    cumulative = np.cumsum(weights)
    guide = np.empty(len(cumulative), dtype=np.int64)
    build_placement_guide(cumulative, guide)
    n = len(cumulative)
    uniforms = np.concatenate([np.random.default_rng(1).random(20_000), np.arange(n + 1) / n,
                               np.nextafter(np.arange(1, n + 1) / n, 0), [1.0, np.nextafter(1.0, 0)]])
    assert [select_placement_guided(cumulative, guide, u) for u in uniforms] == \
        [select_placement(cumulative, u) for u in uniforms]


def test_each_sample_takes_one_position_for_every_event(tmp_path):
    """Each building stands at one position per sample, the same for every event, chosen by weight."""
    blend = blend_rows([(3, A), (1, B)])
    losses = gul_losses(write_model(tmp_path / 'blended', THREE_LOCATIONS, blend))
    at = [gul_losses(write_model(tmp_path / f'at_{ap}', placed_on(THREE_LOCATIONS, ap))) for ap in (A, B)]

    placed = placements(losses, at)
    assert placed['known'].all()
    share_on_a = (placed['position'] == 0).groupby(level='item_id').mean()
    np.testing.assert_allclose(share_on_a, 0.75, atol=0.05)


def test_items_of_a_building_share_its_placement(tmp_path):
    """Coverages and perils of one building read the same position, each through its own areaperil.

    Item 2 is another peril of item 1's building: its blended areaperil names the same scheme, with
    the cells the other way round, so the position that puts item 1 on A puts item 2 on B.
    """
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED_2, 1, 1), (3, 3, BLENDED, 1, 1)]
    blend = [blend_rows([(1, A), (1, B)]), blend_rows([(1, B), (1, A)], blended_id=BLENDED_2)]
    losses = gul_losses(write_model(tmp_path / 'blended', items, blend))
    at_a, at_b = (gul_losses(write_model(tmp_path / f'at_{ap}', placed_on(items, ap))) for ap in (A, B))

    def item_2_from(first, second):
        return pd.concat([first.drop(2, level='item_id'), second.xs(2, level='item_id', drop_level=False)])

    position = placements(losses, [item_2_from(at_a, at_b), item_2_from(at_b, at_a)])['position'].unstack('item_id')
    assert (position[1] == position[2]).all() and (position[1] == position[3]).all()
    assert 0 < (position[1] == 0).mean() < 1


def test_buildings_and_locations_are_placed_independently(tmp_path):
    """Two buildings of one location, and the same building number at another location, each get their own draw."""
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED, 1, 2), (3, 3, BLENDED, 2, 1)]
    blend = blend_rows([(1, A), (1, B)])
    losses = gul_losses(write_model(tmp_path / 'blended', items, blend))
    at = [gul_losses(write_model(tmp_path / f'at_{ap}', placed_on(items, ap))) for ap in (A, B)]

    position = placements(losses, at)['position'].unstack('item_id')
    assert (position[1] != position[2]).any()
    assert (position[1] != position[3]).any()


def test_placement_follows_the_location_not_the_item(tmp_path):
    """Renumbering the items and adding a location leaves each location's placements, and so its losses, unchanged."""
    blend = blend_rows([(3, A), (1, B)])
    first = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED, 2, 1)]
    second = [(1, 3, BLENDED, 3, 1), (2, 2, BLENDED, 2, 1), (3, 1, BLENDED, 1, 1)]

    def by_location(items, name):
        losses = gul_losses(write_model(tmp_path / name, items, blend, location_ids={1: 'L-001', 2: 'L-002', 3: 'L-003'}))
        location = {i: loc for i, _, _, loc, _ in items}
        frame = losses.reset_index()
        frame['location'] = frame['item_id'].map(location)
        return frame.set_index(['location', 'event_id', 'sidx'])['loss'].sort_index()

    before, after = by_location(first, 'first'), by_location(second, 'second')
    pd.testing.assert_series_equal(before, after.loc[[1, 2]])


@pytest.mark.parametrize('positions, shares', [
    ([(None, A), (None, B)], [0.5, 0.5]),
    ([(3, A), (1, B)], [0.75, 0.25]),
    ([(0.6, A), (0.3, B)], [0.6, 0.3]),
    ([(0.6, A)], [0.6, 0.]),
    ([(3, A), (1, 0)], [0.75, 0.]),
], ids=['equal', 'count', 'float with shortfall', 'single float', 'count with not-at-risk position'])
@pytest.mark.parametrize('effective_damageability', [False, True], ids=['eff=False', 'eff=True'])
def test_analytic_mean_is_the_weighted_mixture_of_the_positions(tmp_path, positions, shares, effective_damageability):
    """The mean loss is each position's mean by its share; a shortfall or areaperil 0 adds nothing."""
    losses = gul_losses(write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows(positions)),
                        effective_damageability=effective_damageability)
    at_a, at_b = (means(gul_losses(write_model(tmp_path / f'at_{ap}', placed_on(THREE_LOCATIONS, ap)),
                                   effective_damageability=effective_damageability)) for ap in (A, B))
    expected = shares[0] * at_a + shares[1] * at_b.reindex(at_a.index, fill_value=0.)
    np.testing.assert_allclose(means(losses).reindex(expected.index), expected, rtol=1e-5)


def test_effective_damageability_samples_the_mixture_without_placing_the_building(tmp_path):
    """Under effective damageability a sample is drawn from the mixed cdf, not from one position's.

    The runs placed on A and on B draw the same damage random numbers, and a quantile of the mixture
    lies between the two positions' quantiles: every blended sample is between the two losses, and
    some are strictly between, which no sample of a placed building can be.
    """
    blend = blend_rows([(1, A), (1, B)])
    losses = sampled(gul_losses(write_model(tmp_path / 'blended', THREE_LOCATIONS, blend), effective_damageability=True))
    at_a, at_b = (sampled(gul_losses(write_model(tmp_path / f'at_{ap}', placed_on(THREE_LOCATIONS, ap)),
                                     effective_damageability=True)).reindex(losses.index, fill_value=0.) for ap in (A, B))
    low, high = np.minimum(at_a, at_b), np.maximum(at_a, at_b)
    tolerance = 1e-4 * high.max()
    assert ((losses >= low - tolerance) & (losses <= high + tolerance)).all()
    assert ((losses > low + tolerance) & (losses < high - tolerance)).any()


AGGREGATE = 900
OTHER_VULNERABILITY = 1


def with_aggregate_vulnerability(run_dir, member_at):
    """Put every item on aggregate vulnerability ``AGGREGATE`` of VULNERABILITY and OTHER_VULNERABILITY.

    Its weights are per cell: ``member_at`` maps an areaperil to the one member it uses there.
    """
    static = run_dir / 'static'
    pd.DataFrame({'aggregate_vulnerability_id': AGGREGATE, 'vulnerability_id': [VULNERABILITY, OTHER_VULNERABILITY]}).to_csv(
        static / 'aggregate_vulnerability.csv', index=False)
    pd.DataFrame([(ap, v, int(v == member)) for ap, member in member_at.items() for v in (VULNERABILITY, OTHER_VULNERABILITY)],
                 columns=['areaperil_id', 'vulnerability_id', 'weight']).to_csv(static / 'weights.csv', index=False)
    items = pd.read_csv(run_dir / 'input' / 'items.csv')
    items['vulnerability_id'] = AGGREGATE
    items.to_csv(run_dir / 'input' / 'items.csv', index=False)
    return run_dir


@pytest.mark.parametrize('effective_damageability', [False, True], ids=['eff=False', 'eff=True'])
def test_an_aggregate_vulnerability_is_weighted_at_each_position(tmp_path, effective_damageability):
    """Aggregate vulnerability weights are per cell, and each position of a blended item uses its own.

    At A the aggregate is all VULNERABILITY, at B all OTHER_VULNERABILITY. Only blended items read
    B: an item placed directly on B would be computed first and could fill B's cached cdfs for them.
    """
    items = THREE_LOCATIONS
    member_at = {A: VULNERABILITY, B: OTHER_VULNERABILITY}

    def losses_of(name, model_items, member_at=member_at, blend=None):
        run_dir = with_aggregate_vulnerability(write_model(tmp_path / name, model_items, blend), member_at)
        return gul_losses(run_dir, effective_damageability=effective_damageability)

    blended = losses_of('blended', items, blend=blend_rows([(3, A), (1, B)]))
    at_a, at_b = (losses_of(f'at_{ap}', placed_on(items, ap)) for ap in (A, B))
    # the two members differ at B, so a position read with A's weights would show
    assert not means(losses_of('b_as_a', placed_on(items, B), {A: VULNERABILITY, B: VULNERABILITY})).equals(means(at_b))

    if not effective_damageability:
        assert set(placements(blended, [at_a, at_b])['position']) == {0, 1}
    index = means(at_a).index.union(means(at_b).index)
    expected = 0.75 * means(at_a).reindex(index, fill_value=0.) + 0.25 * means(at_b).reindex(index, fill_value=0.)
    np.testing.assert_allclose(means(blended).reindex(index, fill_value=0.), expected, rtol=1e-5)


@pytest.mark.parametrize('positions, share', [([(0.6, A)], 0.6), ([(3, A), (1, 0)], 0.75)],
                         ids=['float shortfall', 'not-at-risk position'])
def test_a_building_placed_outside_the_hazard_loses_nothing(tmp_path, positions, share):
    """A sample placed in the float shortfall, or on areaperil 0, loses nothing; the others lose as on A."""
    losses = gul_losses(write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows(positions)))
    at_a = gul_losses(write_model(tmp_path / 'at_a', placed_on(THREE_LOCATIONS, A)))
    nothing = sampled(at_a) * 0.

    placed = placements(losses, [at_a, nothing])
    on_a = placed.loc[placed['known'], 'position'] == 0
    np.testing.assert_allclose(on_a.mean(), share, atol=0.05)


def test_a_dependent_coverage_follows_its_source_to_each_position(tmp_path):
    """A dependent coverage is driven by its source at the position the building was placed on.

    The identity conditional vulnerability puts the dependent in its source's damage bin, so on every
    sample both losses are those of the run where the building stands at that position.
    """
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED, 1, 1)]
    blend = blend_rows([(1, A), (1, B)])

    def run(name, items_, blend_=None):
        return gul_losses(with_conditional_dependency(write_model(tmp_path / name, items_, blend_, dependent_to_source={2: 1}), 2))

    losses = run('blended', items, blend)
    at = [run(f'at_{ap}', placed_on(items, ap)) for ap in (A, B)]
    position = placements(losses, at)['position'].unstack('item_id')
    assert (position[1] == position[2]).all()
    assert 0 < (position[1] == 0).mean() < 1


def make_dynamic(run_dir, protection):
    """Turn a ``write_model`` model into a dynamic footprint one, with every item protected to ``protection``.

    A and B are in different sections: every event reaches A at a return period of 20 and B at 200,
    so the protection, between the two, holds at A and not at B.
    """
    static = run_dir / 'static'
    num_intensity_bins = int(np.fromfile(static / 'footprint.bin', dtype=FootprintHeader, count=1)['num_intensity_bins'][0])
    for footprint_file in static.glob('footprint.*'):
        footprint_file.unlink()
    pd.DataFrame({'section_id': [1, 1, 2, 2], 'areaperil_id': [A, A, B, B], 'return_period': [10, 20, 100, 200],
                  'intensity': [40, 45, 50, 55]}).to_parquet(static / 'hazard_case.parquet', index=False)
    event_ids = pd.read_csv(run_dir / 'input' / 'events.csv')['event_id']
    pd.concat([pd.DataFrame({'event_id': event_ids, 'section_id': 1, 'rp_from': 10, 'rp_to': 20, 'interpolation': 1.}),
               pd.DataFrame({'event_id': event_ids, 'section_id': 2, 'rp_from': 100, 'rp_to': 200, 'interpolation': 1.})]
              ).to_parquet(static / 'event_definition.parquet', index=False)
    pd.DataFrame({'peril_id': 'WTC', 'intensity_bin': np.arange(num_intensity_bins + 1),
                  'intensity': np.arange(num_intensity_bins + 1)}).to_csv(static / 'intensity_bin_dict.csv', index=False)
    (static / 'footprint_parquet_meta.json').write_text(
        f'{{"num_intensity_bins": {num_intensity_bins}, "has_intensity_uncertainty": 0}}')
    pd.DataFrame({'section_id': [1, 2]}).to_csv(run_dir / 'input' / 'sections.csv', index=False)
    summary_map = pd.read_csv(run_dir / 'input' / 'gul_summary_map.csv', dtype=str)
    summary_map.assign(peril_id='WTC').to_csv(run_dir / 'input' / 'gul_summary_map.csv', index=False)
    pd.DataFrame({'item_id': pd.read_csv(run_dir / 'input' / 'items.csv')['item_id'], 'intensity_adjustment': 0,
                  'return_period': protection}).to_csv(run_dir / 'input' / 'item_adjustments.csv', index=False)
    return run_dir


def with_conditional_dependency(run_dir, dependent_item_id):
    """Give the dependent item an identity conditional vulnerability: it lands in its source's damage bin."""
    items = pd.read_csv(run_dir / 'input' / 'items.csv')
    items.loc[items['item_id'] == dependent_item_id, 'vulnerability_id'] = 108
    items.to_csv(run_dir / 'input' / 'items.csv', index=False)
    n_bins = len(pd.read_csv(run_dir / 'static' / 'damage_bin_dict.csv'))
    pd.DataFrame({'vulnerability_id': 108, 'source_damage_bin': range(1, n_bins + 1),
                  'damage_bin': range(1, n_bins + 1), 'probability': 1.}).to_csv(
        run_dir / 'static' / 'conditional_vulnerability.csv', index=False)
    return run_dir


@pytest.mark.parametrize('dynamic', [True, False], ids=['dynamic footprint', 'static footprint'])
def test_the_model_data_decides_whether_the_footprint_is_dynamic(tmp_path, monkeypatch, dynamic):
    """The deprecated dynamic_footprint option changes nothing but a warning in gulmc's log: a dynamic model
    run without it is not left without its intensities (it lost nothing), and a static model run with it is
    not refused."""
    def losses(name, option):
        run_dir = write_model(tmp_path / name, [(1, 1, A, 1, 1), (2, 2, A, 1, 1)])
        if dynamic:
            make_dynamic(run_dir, protection=0)
        monkeypatch.chdir(run_dir)
        log_dir = tmp_path / f'{name}_log'
        monkeypatch.delenv('OASIS_PYTEST_REDIRECT_LOGS', raising=False)  # the session's redirect deletes the log
        monkeypatch.setenv('OASIS_PYTOOLS_LOG_DIR', str(log_dir))
        return gul_losses(run_dir, dynamic_footprint=option), ''.join(f.read_text() for f in log_dir.glob('*.log'))

    without_option, log = losses('without', False)
    assert (sampled(without_option) > 0).any()
    assert 'dynamic_footprint is deprecated' not in log
    with_option, log = losses('with', True)
    pd.testing.assert_series_equal(with_option, without_option)
    assert f"this model's footprint is {'' if dynamic else 'not '}dynamic" in log


def test_protection_holds_or_fails_at_each_position(tmp_path, monkeypatch):
    """With a dynamic footprint, standard of protection is judged at the position the building stands
    on, for a dependent coverage as for its source: protected at A, the building loses nothing there,
    and on B it loses as if it stood on B."""
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED, 1, 1), (3, 3, BLENDED, 2, 1)]
    blend = blend_rows([(1, A), (1, B)])

    def run(name, items_, blend_=None):
        run_dir = write_model(tmp_path / name, items_, blend_, dependent_to_source={2: 1})
        make_dynamic(with_conditional_dependency(run_dir, 2), protection=50)
        monkeypatch.chdir(run_dir)
        out = run_dir / 'gul.bin'
        run_gulmc(run_dir=run_dir, ignore_file_type=set(), file_in=run_dir / 'input' / 'events.bin', file_out=out,
                  sample_size=SAMPLES, loss_threshold=0., alloc_rule=0, debug=0, random_generator=2)
        return read_gul_stream(out)[2].set_index(['event_id', 'item_id', 'sidx'])['loss']

    losses = run('blended', items, blend)
    at_a, at_b = (run(f'at_{ap}', placed_on(items, ap)) for ap in (A, B))
    assert (sampled(at_a) == 0).all() and (sampled(at_b) > 0).any()

    placed = placements(losses, [at_a, at_b])
    position = placed['position'].unstack('item_id')
    assert (position[1] == position[2]).all()
    assert 0 < (position[1] == 1).mean() < 1


def test_buildings_of_one_blend_are_each_judged_by_their_own_protection(tmp_path, monkeypatch):
    """Two buildings on the same blended areaperil, one protected at A and one not, each lose exactly
    as they do when every building shares its protection."""
    items = THREE_LOCATIONS[:2]
    blend = blend_rows([(1, A), (1, B)])

    def run(name, protection):
        run_dir = make_dynamic(write_model(tmp_path / name, items, blend), protection=0)
        pd.DataFrame({'item_id': [1, 2], 'intensity_adjustment': 0, 'return_period': protection}).to_csv(
            run_dir / 'input' / 'item_adjustments.csv', index=False)
        monkeypatch.chdir(run_dir)
        out = run_dir / 'gul.bin'
        run_gulmc(run_dir=run_dir, ignore_file_type=set(), file_in=run_dir / 'input' / 'events.bin', file_out=out,
                  sample_size=SAMPLES, loss_threshold=0., alloc_rule=0, debug=0, random_generator=2)
        return read_gul_stream(out)[2].set_index(['event_id', 'item_id', 'sidx'])['loss']

    mixed = run('mixed', [50, 0])
    protected, unprotected = run('protected', [50, 50]), run('unprotected', [0, 0])
    assert not means(protected).xs(2, level='item_id').equals(means(unprotected).xs(2, level='item_id'))

    pd.testing.assert_series_equal(mixed.xs(1, level='item_id'), protected.xs(1, level='item_id'))
    pd.testing.assert_series_equal(mixed.xs(2, level='item_id'), unprotected.xs(2, level='item_id'))


def test_a_dependent_of_a_source_protected_everywhere_loses_nothing(tmp_path, monkeypatch):
    """A source protected at every position the event reaches is skipped whole, and its unprotected
    dependent, driven by the source's damage, loses nothing.

    B is never reached. The first event reaches A at a return period of 20, above the source's
    protection, so the source keeps samples on A, where the dependent's live samples are, before the
    events that reach A at 10, in which it keeps none.
    """
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED, 1, 1)]
    run_dir = write_model(tmp_path / 'blended', items, blend_rows([(1, A), (1, B)]), dependent_to_source={2: 1})
    make_dynamic(with_conditional_dependency(run_dir, 2), protection=0)
    pd.DataFrame({'item_id': [1, 2], 'intensity_adjustment': 0, 'return_period': [15, 0]}).to_csv(
        run_dir / 'input' / 'item_adjustments.csv', index=False)
    event_definition = pd.read_parquet(run_dir / 'static' / 'event_definition.parquet')
    event_definition = event_definition[event_definition['section_id'] == 1]
    first_event = event_definition['event_id'].min()
    event_definition.loc[event_definition['event_id'] != first_event, 'rp_to'] = 10
    event_definition.to_parquet(run_dir / 'static' / 'event_definition.parquet', index=False)
    monkeypatch.chdir(run_dir)

    losses = sampled(gul_losses(run_dir))
    later = losses[losses.index.get_level_values('event_id') != first_event]
    assert (losses.xs((first_event, 1), level=['event_id', 'item_id']) > 0).any()
    assert len(later.xs(2, level='item_id')) > 0
    assert (later == 0).all()


@pytest.mark.parametrize('debug', [1, 2], ids=['hazard random values', 'damage random values'])
def test_a_debug_run_writes_the_random_values_of_every_sample(tmp_path, debug):
    """A debug run writes every sample's random values, which do not depend on where the building
    stands: a sample placed where there is no hazard has them too."""
    blended = gul_losses(write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(None, A), (None, OUTSIDE)])),
                         debug=debug)
    direct = gul_losses(write_model(tmp_path / 'at_a', placed_on(THREE_LOCATIONS, A)), debug=debug)
    pd.testing.assert_series_equal(sampled(blended), sampled(direct))


@pytest.mark.parametrize('effective_damageability', [False, True], ids=['eff=False', 'eff=True'])
def test_blended_cdfs_evicting_each_other_from_the_cache_lose_the_same(tmp_path, monkeypatch, effective_damageability):
    """Buildings that alternate between two blended cdfs lose the same with a cdf cache too small to
    hold both, so that each evicts the other, as with the default cache.

    Items are computed in blended areaperil and vulnerability order, so only items that share both
    can alternate: here, buildings on one blend alternately protected at A and not.
    """
    items = [(i, i, BLENDED, i, 1) for i in (1, 2, 3, 4)]
    blend = blend_rows([(1, A), (1, B)])

    def run(name, **kwargs):
        run_dir = make_dynamic(write_model(tmp_path / name, items, blend), protection=0)
        pd.DataFrame({'item_id': [1, 2, 3, 4], 'intensity_adjustment': 0, 'return_period': [50, 0, 50, 0]}).to_csv(
            run_dir / 'input' / 'item_adjustments.csv', index=False)
        monkeypatch.chdir(run_dir)
        out = run_dir / 'gul.bin'
        run_gulmc(run_dir=run_dir, ignore_file_type=set(), file_in=run_dir / 'input' / 'events.bin', file_out=out,
                  sample_size=SAMPLES, loss_threshold=0., alloc_rule=0, debug=0, random_generator=2,
                  effective_damageability=effective_damageability, **kwargs)
        return read_gul_stream(out)[2].set_index(['event_id', 'item_id', 'sidx'])['loss']

    # room for two cdfs of test_model_1's 12 damage bins: one for the cells, one for the blended cdfs
    two_cdfs_mb = 2 * 12 * 4 / 1024 / 1024
    pd.testing.assert_series_equal(run('small', max_cached_vuln_cdf_size_MB=two_cdfs_mb), run('default'))


@pytest.mark.skipif(os.environ.get("NUMBA_DISABLE_JIT", "0") != "0",
                    reason="statistical test: 2,000 samples per run is hours with the JIT disabled")
def test_a_summed_blended_item_reports_the_spread_of_its_samples(tmp_path):
    """The std_dev a blended item of correlated buildings reports for their sum agrees with its samples.

    The three locations have different tivs and one blended areaperil, so they share its mixture:
    the spread each reports has to be its own, scaled by its own tiv.
    """
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(1, A), (1, B)]))
    write_correlations(run_dir / 'input', [1, 2, 3], 0.7)
    set_coverage_buildings(run_dir / 'input', 16, item_to_coverage=[1, 2, 3])
    losses = gul_losses(run_dir, sample_size=2000)

    event = means(losses).groupby(level='event_id').sum().idxmax()
    for item_id in (1, 2, 3):
        item = losses.xs((event, item_id), level=['event_id', 'item_id'])
        assert item[STD_DEV_IDX] == pytest.approx(item[item.index > 0].std(ddof=0), rel=0.08), f"item {item_id}"


def test_a_dependency_entirely_outside_the_hazard_loses_nothing(tmp_path):
    """A source and dependent whose every position is not at risk run, and lose nothing, beside a location that does."""
    items = [(1, 1, BLENDED_2, 1, 1), (2, 2, BLENDED_2, 1, 1), (3, 3, BLENDED, 2, 1)]
    blend = [blend_rows([(1, A), (1, B)]), blend_rows([(1, 0)], blended_id=BLENDED_2, scheme=2)]
    run_dir = with_conditional_dependency(write_model(tmp_path / 'blended', items, blend, dependent_to_source={2: 1}), 2)
    losses = sampled(gul_losses(run_dir))
    assert (losses.drop(3, level='item_id') == 0).all()
    assert (losses.xs(3, level='item_id') > 0).any()


def test_binary_and_csv_tables_give_the_same_losses(tmp_path):
    blend = blend_rows([(3, A), (1, B)])
    from_csv = write_model(tmp_path / 'csv', THREE_LOCATIONS, blend)
    from_bin = write_model(tmp_path / 'bin', THREE_LOCATIONS, blend)
    static = from_bin / 'static'
    csvtobin(static / 'blended_areaperil_id.csv', static / 'blended_areaperil_id.bin', 'blended_areaperil')
    (static / 'blended_areaperil_id.csv').unlink()
    pd.testing.assert_series_equal(gul_losses(from_csv), gul_losses(from_bin))


# --------------------------------------------------------------------------------------------------
# model check: blended items are checked through their positions' areaperils
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('dynamic', [False, True], ids=['static footprint', 'dynamic footprint'])
@pytest.mark.parametrize('member, hit', [(B, True), (OUTSIDE, False)], ids=['positions hit', 'positions never hit'])
def test_model_check_finds_blended_items_hit_through_their_positions(tmp_path, monkeypatch, dynamic, member, hit):
    """An item on a blended areaperil is hit when one of its positions' areaperils is, as the run reads them.
    A dynamic footprint is read for the portfolio's areaperils, so one never hit has no event rows left at all.

    The check finds a dynamic footprint in the model data, with no option: taken for a static one, its
    intensities below the first bin (bin 0) would be reported out of range."""
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(1, OUTSIDE), (1, member)]))
    if dynamic:
        make_dynamic(run_dir, protection=0)
    monkeypatch.chdir(run_dir)
    report = CheckReport()
    run_model_check(report, str(run_dir), LocalStorage(root_dir=str(run_dir / 'static')), {}, {}, {})
    expected = [] if hit else [('footprint.events_present', 'WARNING')] if dynamic else [('items.hit_by_events', 'ERROR')]
    assert [(f.check, f.level) for f in report.findings if f.check in ('items.hit_by_events', 'footprint.events_present')] == expected
    assert not [f for f in report.findings if f.check in ('footprint.load', 'footprint.intensity_range', 'blended_areaperil.valid')]


# --------------------------------------------------------------------------------------------------
# gulmc structure: placements are drawn once, when the structure is built
# --------------------------------------------------------------------------------------------------

def test_placements_need_the_sample_size_when_the_structure_is_built(tmp_path):
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(3, A), (1, B)]))
    with pytest.raises(OasisException, match='sample size is needed'):
        create_gulmc_structure(run_dir, set(), [], False, 'oasis_data_manager.df_reader.reader.OasisPandasReader')


@pytest.mark.parametrize('built_for', [SAMPLES, SAMPLES + 7, 0], ids=['same sample size', 'other sample size', 'no sample'])
def test_a_prebuilt_structure_gives_the_losses_of_a_fresh_build(tmp_path, built_for):
    """Placements read from a saved structure are those a run draws itself, and a run with another
    sample size than the structure was built for draws its own rather than read past them."""
    blend = blend_rows([(3, A), (1, B)])
    prebuilt = write_model(tmp_path / 'prebuilt', THREE_LOCATIONS, blend)
    create_gulmc_structure(prebuilt, set(), [], False, 'oasis_data_manager.df_reader.reader.OasisPandasReader',
                           sample_size=built_for)
    fresh = write_model(tmp_path / 'fresh', THREE_LOCATIONS, blend)
    pd.testing.assert_series_equal(gul_losses(prebuilt), gul_losses(fresh))


def test_structures_built_by_the_cli_give_the_losses_of_a_fresh_build(tmp_path):
    """``gulmc --create-structures``, as the run scripts call it, draws the placements for the run's sample size."""
    blend = blend_rows([(3, A), (1, B)])
    prebuilt = write_model(tmp_path / 'prebuilt', THREE_LOCATIONS, blend)
    subprocess.run(['gulmc', '--create-structures', f'-S{SAMPLES}', '--run-dir', str(prebuilt)], check=True)
    fresh = write_model(tmp_path / 'fresh', THREE_LOCATIONS, blend)
    pd.testing.assert_series_equal(gul_losses(prebuilt), gul_losses(fresh))


def test_the_cli_needs_the_sample_size_to_build_structures(tmp_path):
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(3, A), (1, B)]))
    result = subprocess.run(['gulmc', '--create-structures', '--run-dir', str(run_dir)], capture_output=True, text=True)
    assert result.returncode != 0 and 'sample size is needed' in result.stderr


@pytest.mark.parametrize('effective_damageability', [False, True], ids=['eff=False', 'eff=True'])
def test_a_run_without_samples_gives_the_mean_of_a_sampled_run(tmp_path, effective_damageability):
    """With no sample to place, no placement is drawn: the mean is still the positions' mixture."""
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(3, A), (1, B)]))
    sampled_means = means(gul_losses(run_dir, effective_damageability=effective_damageability))
    pd.testing.assert_series_equal(means(gul_losses(run_dir, 0, effective_damageability)), sampled_means)


def test_structures_built_with_wide_group_areaperil_positions_give_the_same_losses(tmp_path):
    """OASIS_GROUP_AREAPERIL_INDEX_TYPE=i8 widens the positions among the group areaperils, nothing else: a run
    reads them at the width its structures were built with, whatever its own environment says."""
    blend = blend_rows([(3, A), (1, B)])
    wide = write_model(tmp_path / 'wide', THREE_LOCATIONS, blend)
    subprocess.run(['gulmc', '--create-structures', f'-S{SAMPLES}', '--run-dir', str(wide)], check=True,
                   env={**os.environ, GROUP_AREAPERIL_INDEX_TYPE_ENV: 'i8'})
    assert np.load(os.path.join(wide, 'input', STRUCTURE_DIR, 'item_map_ja_mixed_cdf_group_areaperil_idxs.npy'),
                   mmap_mode='r').dtype == np.int64
    fresh = write_model(tmp_path / 'fresh', THREE_LOCATIONS, blend)
    pd.testing.assert_series_equal(gul_losses(wide), gul_losses(fresh))


def test_more_group_areaperils_than_their_positions_hold_are_refused(monkeypatch):
    """Past the width of group_areaperil_int the build stops, naming the variable that widens it, rather
    than wrapping the offsets round to negative positions."""
    monkeypatch.setattr(gulmc_items, 'group_areaperil_int', np.dtype('i1'))
    groups = np.zeros(2, dtype=gulmc_items.mixed_cdf_group_dtype)
    groups['blended_areaperil_idx'] = [0, 1]
    blend_offsets = np.array([0, 100, 200], dtype=np.int32)  # two blends of 100 areaperils: 200 > 127
    with pytest.raises(OasisException, match=GROUP_AREAPERIL_INDEX_TYPE_ENV):
        gulmc_items.build_mixed_cdf_group_areaperils(groups, blend_offsets, np.arange(1, 201, dtype=np.uint32))


def test_csv_and_parquet_summary_maps_place_buildings_alike(tmp_path):
    """The location identifiers are text: LocNumber '007' read from a csv is not the number 7."""
    blend = blend_rows([(3, A), (1, B)])
    location_ids = {1: '007', 2: '7', 3: '0.10'}
    from_csv = write_model(tmp_path / 'csv', THREE_LOCATIONS, blend, location_ids=location_ids)
    from_parquet = write_model(tmp_path / 'parquet', THREE_LOCATIONS, blend, location_ids=location_ids)
    summary_map = from_parquet / 'input' / 'gul_summary_map.csv'
    pd.read_csv(summary_map, dtype={'PortNumber': str, 'AccNumber': str, 'LocNumber': str}).to_parquet(
        summary_map.with_suffix('.parquet'), index=False)
    summary_map.unlink()
    pd.testing.assert_series_equal(gul_losses(from_csv), gul_losses(from_parquet))


def test_placement_ids_are_identifiers_not_positions(tmp_path):
    """Any distinct placement ids place as 0, 1, 2... would, the positions taken in ascending id order."""
    numbered = write_model(tmp_path / 'numbered', THREE_LOCATIONS, blend_rows([(3, A), (1, B)]))
    any_ids = write_model(tmp_path / 'any_ids', THREE_LOCATIONS,
                          blend_rows([(1, B), (3, A)], placement_ids=[900311, 70412]))
    pd.testing.assert_series_equal(gul_losses(numbered), gul_losses(any_ids))


@pytest.mark.parametrize('prebuilt_for', [None, 0], ids=['built by the run', 'prebuilt without samples'])
@pytest.mark.parametrize('second_weights', [(1, 1), (3, 1)], ids=['other weights', 'same weights'])
def test_a_location_must_place_all_its_items_by_one_scheme(tmp_path, second_weights, prebuilt_for):
    """Two perils of one location in different schemes are refused, even when the weights happen to match,
    and even by a structure that draws no placement for a later run to draw its own."""
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED_2, 1, 1)]
    blend = [blend_rows([(3, A), (1, B)]),
             blend_rows(list(zip(second_weights, (A, B))), blended_id=BLENDED_2, scheme=2, placement_ids=[10, 11])]
    run_dir = write_model(tmp_path / 'blended', items, blend)
    with pytest.raises(OasisException, match='same placement scheme'):
        if prebuilt_for is not None:
            create_gulmc_structure(run_dir, set(), [], False, 'oasis_data_manager.df_reader.reader.OasisPandasReader',
                                   sample_size=prebuilt_for)
        gul_losses(run_dir)


LISTED_A_LITTLE_AT_A_TIME = {
    'summed': {},
    'summed alloc 1': {'alloc_rule': 1},
    'summed loss threshold': {'loss_threshold': 0.01},
    'kept separate': {'separate': True},
    'debug': {'debug': 1, 'separate': True},  # debug keeps every item's buildings separate
    'location 3 from building 2, alloc 1': {'later_building': True, 'alloc_rule': 1},
}


@pytest.mark.parametrize('shared', ['none', 'damage', 'hazard'], ids=['groups per location', 'one damage group',
                                                                      'one hazard group'])
@pytest.mark.parametrize('variant', LISTED_A_LITTLE_AT_A_TIME.values(), ids=LISTED_A_LITTLE_AT_A_TIME.keys())
def test_an_event_listed_a_little_at_a_time_loses_the_same(tmp_path, monkeypatch, shared, variant):
    """An event whose sparse samples are listed in batches and windows writes the same stream as in one.

    A budget of 1 byte makes every segment its own batch, listed a building at a time unless an item
    must be computed whole: one writing its buildings separately, or one not starting at its
    location's first building. Location 1 has a dependent coverage, which must stay with its source.
    Each location has an item placed directly on a cell, of 2 buildings, drawn as full blocks; its
    sparse items' buildings 3 to 5 are drawn as partial blocks, so a damage or hazard group shared by
    every location lists the sparse items of an event in one batch.
    """
    separate = variant.get('separate', False)
    later = variant.get('later_building', False)
    run_options = {'alloc_rule': variant.get('alloc_rule', 0), 'loss_threshold': variant.get('loss_threshold', 0.),
                   'debug': variant.get('debug', 0)}
    building_3 = 2 if later else 1
    items = [(1, 1, BLENDED, 1, 1), (2, 2, BLENDED, 1, 1), (3, 3, A, 1, 1),
             (4, 4, BLENDED, 2, 1), (5, 5, BLENDED_2, 2, 1),
             (6, 6, BLENDED, 3, building_3), (7, 7, B, 3, building_3)]
    blend = [blend_rows([(3, A), (1, B)]), blend_rows([(3, B), (1, A)], blended_id=BLENDED_2)]
    run_dir = with_conditional_dependency(write_model(tmp_path / 'model', items, blend, dependent_to_source={2: 1}), 2)
    # the damage groups are per location (write_model), the hazard groups one (write_correlations)
    if shared == 'damage':
        model_items = pd.read_csv(run_dir / 'input' / 'items.csv')
        model_items['group_id'] = 1
        model_items.to_csv(run_dir / 'input' / 'items.csv', index=False)
    if shared != 'hazard':
        correlations = np.fromfile(run_dir / 'input' / 'correlations.bin', dtype=correlations_dtype)
        correlations['hazard_group_id'] = [location for _, _, _, location, _ in items]
        correlations.tofile(run_dir / 'input' / 'correlations.bin')
        pd.DataFrame({k: correlations[k] for k in correlations.dtype.names}).to_csv(run_dir / 'input' / 'correlations.csv',
                                                                                    index=False)
    sign = -1 if separate else 1
    set_coverage_buildings(run_dir / 'input', [sign * n for n in [5, 5, 2, 5, 5, 5, 2]],
                           item_to_coverage=[1, 2, 3, 4, 5, 6, 7])

    gul_losses(run_dir, **run_options)
    in_one = (run_dir / 'gul.bin').read_bytes()

    prepare = gulmc_manager.prepare_event_samples
    batches = {}  # per event, its batches with sparse items
    windowed = False

    def counted(compute_info, coverages, coverage_ids, compute_depth, coverage_source_id, items_event_data, *args):
        nonlocal windowed
        result = prepare(compute_info, coverages, coverage_ids, compute_depth, coverage_source_id, items_event_data, *args)
        windowed = windowed or compute_info['window_start'] > 0
        for position in range(compute_info['batch_start'], compute_info['coverage_end']):
            coverage = coverages[coverage_ids[position]]
            if (items_event_data[coverage['start_items']: coverage['start_items'] + coverage['cur_items']]['listed'] >= 0).any():
                batches.setdefault(int(compute_info['event_id']), set()).add(int(compute_info['batch_start']))
        return result

    monkeypatch.setattr(gulmc_manager, 'prepare_event_samples', counted)
    monkeypatch.setattr(gulmc_manager, 'SAMPLE_BATCH_BYTES', 1)
    gul_losses(run_dir, **run_options)
    assert (run_dir / 'gul.bin').read_bytes() == in_one
    split = any(len(event_batches) > 1 for event_batches in batches.values())
    assert split == (shared == 'none'), "a location, and an rng group with partial blocks, is listed in one batch"
    assert windowed != separate, "summed items are listed in windows of buildings, separate ones whole"


def test_every_blended_item_needs_its_location(tmp_path):
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(3, A), (1, B)]))
    summary_map = pd.read_csv(run_dir / 'input' / 'gul_summary_map.csv')
    summary_map[summary_map['item_id'] != 2].to_csv(run_dir / 'input' / 'gul_summary_map.csv', index=False)
    with pytest.raises(OasisException, match='missing from gul_summary_map'):
        gul_losses(run_dir)


# --------------------------------------------------------------------------------------------------
# getmodel + gulpy: a blended item's cdf is the mixture of its positions'
# --------------------------------------------------------------------------------------------------

def gulpy_losses(run_dir, sample_size=SAMPLES):
    out = run_dir / 'gulpy.bin'
    subprocess.run(f'evepy 1 1 | modelpy | gulpy -a0 -S{sample_size} -L0 --random-generator=2 > {out}',
                   cwd=run_dir, shell=True, check=True)
    return read_gul_stream(out)[2].set_index(['event_id', 'item_id', 'sidx'])['loss']


def test_gulpy_samples_what_gulmc_samples_under_effective_damageability(tmp_path):
    """getmodel streams a blended item the mixed cdf gulmc computes, so gulpy draws gulmc's losses."""
    run_dir = write_model(tmp_path / 'blended', THREE_LOCATIONS, blend_rows([(0.6, A), (0.3, B)]))
    gulmc = gul_losses(run_dir, effective_damageability=True)
    gulpy = gulpy_losses(run_dir)
    assert (sampled(gulmc) > 0).any()
    pd.testing.assert_series_equal(gulpy.sort_index(), gulmc.sort_index())


def with_loss_in_damage_bin_1(run_dir):
    """Make damage bin 1 [0, 0.05], a bin that loses money, in place of the zero-loss bin."""
    static = run_dir / 'static'
    damage_bins = pd.read_csv(static / 'damage_bin_dict.csv')
    damage_bins.loc[0, ['bin_to', 'interpolation']] = [0.05, 0.025]
    damage_bins.loc[1, ['bin_from', 'interpolation']] = [0.05, 0.075]
    damage_bins.to_csv(static / 'damage_bin_dict.csv', index=False)
    (static / 'damage_bin_dict.bin').unlink(missing_ok=True)
    return run_dir


@pytest.mark.parametrize('engine', ['gulmc', 'getmodel'])
def test_a_blended_model_needs_damage_bin_1_to_be_the_zero_loss_bin(tmp_path, engine):
    """Either engine puts a blended item's share outside every live position on damage bin 1, so a
    blended model whose damage bin 1 loses money is refused; one without blending is not."""
    def build(name, blend):
        run_dir = with_loss_in_damage_bin_1(write_model(tmp_path / name, THREE_LOCATIONS, blend))
        if engine == 'gulmc':
            gul_losses(run_dir, effective_damageability=True)
        else:
            build_getmodel_structures(str(run_dir), set(), None)

    with pytest.raises(OasisException, match="damage bin 1 of the damage_bin_dict"):
        build('blended', blend_rows([(0.5, A), (0.5, OUTSIDE)]))
    build('direct', None)


@pytest.mark.parametrize('engine', ['gulmc', 'getmodel'])
def test_an_inconsistent_blend_stops_a_run_only_if_its_items_read_it(tmp_path, engine):
    """Both engines check the rows of the blends their items read, not the rest of the table."""
    def build(name, items):
        run_dir = write_model(tmp_path / name, items, [
            blend_rows([(3, A), (1, B)]),
            blend_rows([(0, A), (0, B)], blended_id=BLENDED_2, scheme=2)])  # a count total of 0
        if engine == 'gulmc':
            gul_losses(run_dir)
        else:
            build_getmodel_structures(str(run_dir), set(), None)

    build('unread', THREE_LOCATIONS)
    with pytest.raises(OasisException, match='total weight of 0'):
        build('read', THREE_LOCATIONS + [(4, 4, BLENDED_2, 4, 1)])


def test_gulpy_is_unchanged_for_a_model_without_blending(tmp_path):
    """A blend table no item reads changes nothing for gulpy."""
    without = write_model(tmp_path / 'without', placed_on(THREE_LOCATIONS, A))
    unread = write_model(tmp_path / 'unread', placed_on(THREE_LOCATIONS, A), blend_rows([(3, A), (1, B)]))
    gulpy_losses(without)
    gulpy_losses(unread)
    assert (without / 'gulpy.bin').read_bytes() == (unread / 'gulpy.bin').read_bytes()


# --------------------------------------------------------------------------------------------------
# The blend table: validation and the csv <-> bin converters
# --------------------------------------------------------------------------------------------------

def check_table(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'blended_areaperil_id.csv'
        path.write_text(text)
        with open(path) as f:
            return validate(read_csv(f))


HEADER = 'blended_areaperil_id,placement_scheme_id,placement_id,weight,areaperil_id\n'


@pytest.mark.parametrize('rows, match', [
    ('9,1,0,1,1\n9,2,1,1,2\n', 'more than one placement_scheme_id'),
    ('9,1,5,1,1\n9,1,5,1,2\n', 'more than once'),
    ('9,1,0,1,1\n9,1,1,1,2\n8,1,0,1,3\n', 'list different placement_id'),
    ('9,1,0,1,1\n9,1,1,1,2\n8,1,0,1,3\n8,1,7,1,4\n', 'list different placement_id'),
    ('9,1,0,1,1\n9,1,1,1,2\n8,1,0,1,3\n8,1,1,2,4\n', 'different weights'),
    ('9,1,0,-1,1\n9,1,1,2,2\n', 'negative or non-finite'),
    ('9,1,0,0,1\n9,1,1,0,2\n', 'total weight of 0'),
    ('9,1,0,0.7,1\n9,1,1,0.4,2\n', 'sum to more than 1'),
    ('9,1,0,1,1\n9,1,1,1,8\n8,2,0,1,3\n', 'also appear as areaperil_id'),
], ids=['two schemes', 'placement listed twice', 'scheme sizes differ', 'scheme placements differ', 'scheme weights differ', 'negative weight',
        'zero count total', 'float sum over 1', 'blended id used as a cell'])
def test_an_inconsistent_table_is_rejected(rows, match):
    with pytest.raises(OasisException, match=match):
        check_table(HEADER + rows)


def test_a_misspelt_weight_column_is_rejected():
    with pytest.raises(OasisException):
        check_table('blended_areaperil_id,placement_scheme_id,placement_id,wieght,areaperil_id\n9,1,0,1,1\n')


def test_placement_ids_need_not_be_numbered_from_0():
    """Placement ids from a model-wide numbering, with gaps, are accepted and sorted per blended id."""
    table = check_table(HEADER + '9,1,7002,1,1\n9,1,15,1,2\n8,1,15,1,3\n8,1,7002,1,4\n').table
    assert table['placement_id'].tolist() == [15, 7002, 15, 7002]


def binary_table(path, weight_type, weights):
    """Write a binary table of one blended id, a placement per weight, sorted as csvtobin writes it."""
    table = np.zeros(len(weights), dtype=blend_table_dtype)
    table['blended_areaperil_id'] = 9
    table['placement_scheme_id'] = 1
    table['placement_id'] = np.arange(len(weights))
    table['weight'] = weights
    table['areaperil_id'] = np.arange(1, len(weights) + 1)
    with open(path, 'wb') as f:
        write_bin(f, table, weight_type)


@pytest.mark.parametrize('weight_type, weights', [
    (WEIGHT_FLOAT, [1.0, 0.0]),
    (WEIGHT_FLOAT, [0.0, 0.0]),
    (WEIGHT_FLOAT, [0.1, 1 / 3, 0.7000000000000001 - 0.1 - 1 / 3]),
    (WEIGHT_FLOAT, [1e-5, 0.5]),
    (WEIGHT_COUNT, [3, 1]),
    (WEIGHT_EQUAL, [1, 1]),
], ids=['float whole weights', 'float always unplaced', 'float needing 17 digits', 'float small weight', 'count', 'equal'])
def test_a_binary_table_survives_a_round_trip_through_csv(tmp_path, weight_type, weights):
    """bintocsv then csvtobin gives back the same binary: the weight type, which the csv does not
    state, and every float64 weight exactly."""
    binary_table(tmp_path / 'in.bin', weight_type, weights)
    bintocsv(tmp_path / 'in.bin', tmp_path / 'table.csv', 'blended_areaperil')
    csvtobin(tmp_path / 'table.csv', tmp_path / 'out.bin', 'blended_areaperil')
    assert (tmp_path / 'out.bin').read_bytes() == (tmp_path / 'in.bin').read_bytes()


@pytest.mark.parametrize('weight_type', [WEIGHT_FLOAT, WEIGHT_COUNT], ids=['float', 'count'])
def test_an_empty_table_survives_a_round_trip_through_csv(tmp_path, weight_type):
    """A csv with a weight column and no rows reads as an empty table: its weight type cannot be told,
    and changes nothing."""
    binary_table(tmp_path / 'in.bin', weight_type, [])
    bintocsv(tmp_path / 'in.bin', tmp_path / 'table.csv', 'blended_areaperil')
    csvtobin(tmp_path / 'table.csv', tmp_path / 'out.bin', 'blended_areaperil')
    with open(tmp_path / 'out.bin', 'rb') as f:
        assert len(read_bin(f).table) == 0


@pytest.mark.parametrize('weights', [None, [3, 1], [0.6, 0.25]], ids=['equal', 'count', 'float'])
def test_the_table_survives_a_round_trip_through_the_binary_form(tmp_path, weights):
    table = pd.DataFrame({'blended_areaperil_id': [9, 9, 8, 8], 'placement_scheme_id': [1, 1, 1, 1],
                          'placement_id': [7, 41, 7, 41], 'areaperil_id': [1, 2, 3, 4]})
    if weights is not None:
        table.insert(3, 'weight', weights * 2)
    table.to_csv(tmp_path / 'in.csv', index=False)
    csvtobin(tmp_path / 'in.csv', tmp_path / 'table.bin', 'blended_areaperil')
    bintocsv(tmp_path / 'table.bin', tmp_path / 'out.csv', 'blended_areaperil')

    expected = table.sort_values(['blended_areaperil_id', 'placement_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'out.csv'), expected, check_dtype=False)
