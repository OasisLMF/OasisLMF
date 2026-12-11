"""
Return period protection with a dynamic footprint, end to end.

An item whose ``return_period`` in item_adjustments.csv exceeds the event's return period at its
areaperil loses nothing in that event: neither its samples nor its analytic values (mean, standard
deviation, maximum loss). At or below the event's return period, or with no protection (0), it
loses as usual. A dependent of coverage dependency is protected by its own return period, and a
protected source passes "no damage" to its dependents.

The model is ``write_model`` + ``make_dynamic`` (test_blended_areaperil): every event reaches
areaperil A at a return period of 20 and areaperil B at 200, at damaging intensities.
"""
import pandas as pd
import pytest

from oasislmf.pytools.common.event_stream import MAX_LOSS_IDX, MEAN_IDX, STD_DEV_IDX
from oasislmf.pytools.gulmc.manager import run as run_gulmc
from tests.pytools.gulmc.test_blended_areaperil import A, B, make_dynamic, write_model, with_conditional_dependency
from tests.pytools.utils import read_gul_stream

EVENT_RP_AT_A = 20
EVENT_RP_AT_B = 200
SAMPLES = 10


def protected_model(run_dir, items, protection, uncertain_hazard=False, dependent_to_source=None):
    """A dynamic footprint model of ``items`` (item_id, coverage_id, areaperil_id, location, building_id),
    each protected to ``protection[item_id]`` (0: none).

    With ``uncertain_hazard`` every event reaches each areaperil with two intensities of equal
    probability at its return period, so an item's areaperil has several footprint records.
    """
    run_dir = write_model(run_dir, items, dependent_to_source=dependent_to_source)
    for dependent in (dependent_to_source or {}):
        with_conditional_dependency(run_dir, dependent)
    make_dynamic(run_dir, protection=0)
    if uncertain_hazard:
        hazard_case = pd.read_parquet(run_dir / 'static' / 'hazard_case.parquet')
        pd.concat([hazard_case, hazard_case.assign(intensity=hazard_case['intensity'] + 2)]).to_parquet(
            run_dir / 'static' / 'hazard_case.parquet', index=False)
    pd.DataFrame({'item_id': [item[0] for item in items], 'intensity_adjustment': 0,
                  'return_period': [protection.get(item[0], 0) for item in items]}).to_csv(
        run_dir / 'input' / 'item_adjustments.csv', index=False)
    return run_dir


def gul_losses(run_dir, monkeypatch, sample_size):
    """gulmc's losses of every event, indexed by (item_id, sidx)."""
    monkeypatch.chdir(run_dir)
    out = run_dir / 'gul.bin'
    run_gulmc(run_dir=run_dir, ignore_file_type=set(), file_in=run_dir / 'input' / 'events.bin', file_out=out,
              sample_size=sample_size, loss_threshold=0., alloc_rule=0, debug=0, random_generator=2,
              dynamic_footprint=True)
    return read_gul_stream(out)[2].set_index(['item_id', 'sidx'])['loss']


def item_losses(losses, item_id):
    """An item's losses over every event: its samples, and its mean, standard deviation and maximum loss."""
    own = losses.xs(item_id, level='item_id')
    return own[own.index > 0], own[own.index.isin([MEAN_IDX, STD_DEV_IDX, MAX_LOSS_IDX])]


def loses_nothing(losses, item_id):
    samples, analytics = item_losses(losses, item_id)
    return (samples == 0).all() and (analytics == 0).all()


def loses(losses, item_id, sample_size):
    samples, analytics = item_losses(losses, item_id)
    return (sample_size == 0 or (samples > 0).any()) and (analytics.loc[[MEAN_IDX]] > 0).any()


@pytest.mark.parametrize('uncertain_hazard', [False, True], ids=['one-record', 'several-records'])
@pytest.mark.parametrize('sample_size', [0, SAMPLES])
def test_an_item_loses_nothing_where_the_event_is_below_its_protection(tmp_path, monkeypatch, sample_size,
                                                                       uncertain_hazard):
    """Protected above the event's return period at its areaperil, an item loses nothing, samples and
    analytic values alike, whatever the number of hazard records; at it, below it, unprotected, or on
    an areaperil the event reaches at a higher return period, it loses."""
    items = [(1, 1, A, 1, 1), (2, 2, A, 2, 1), (3, 3, A, 3, 1), (4, 4, A, 4, 1), (5, 5, B, 5, 1)]
    protection = {1: EVENT_RP_AT_A + 5, 2: EVENT_RP_AT_A, 3: EVENT_RP_AT_A - 10, 5: EVENT_RP_AT_A + 5}
    losses = gul_losses(protected_model(tmp_path / 'model', items, protection, uncertain_hazard), monkeypatch,
                        sample_size)

    assert loses_nothing(losses, 1), "protected above the event's return period"
    for item_id in (2, 3, 4, 5):
        assert loses(losses, item_id, sample_size), f"item {item_id} is not protected from this event"


def test_a_protected_dependent_loses_nothing_while_its_source_loses(tmp_path, monkeypatch):
    """A dependent is protected by its own return period, though its hazard is its source's damage."""
    items = [(1, 1, A, 1, 1), (2, 2, A, 1, 1)]
    run_dir = protected_model(tmp_path / 'model', items, {2: EVENT_RP_AT_A + 5}, dependent_to_source={2: 1})
    losses = gul_losses(run_dir, monkeypatch, SAMPLES)

    assert loses(losses, 1, SAMPLES)
    assert loses_nothing(losses, 2)


def test_a_protected_source_passes_no_damage_to_its_dependent(tmp_path, monkeypatch):
    """A protected source loses nothing, so its unprotected dependent, which lands in its source's damage
    bin, loses nothing either; unprotected, the same source does damage it."""
    items = [(1, 1, A, 1, 1), (2, 2, A, 1, 1)]
    protected = gul_losses(protected_model(tmp_path / 'protected', items, {1: EVENT_RP_AT_A + 5},
                                           dependent_to_source={2: 1}), monkeypatch, SAMPLES)
    unprotected = gul_losses(protected_model(tmp_path / 'unprotected', items, {}, dependent_to_source={2: 1}),
                             monkeypatch, SAMPLES)

    assert loses_nothing(protected, 1) and loses_nothing(protected, 2)
    assert loses(unprotected, 1, SAMPLES) and loses(unprotected, 2, SAMPLES)
