"""
Tests for sparse and unpartitioned event definition / hazard case files.

The dynamic footprint is generated on the fly from an event definition file and a
hazard case file, either of which may be partitioned by ``section_id``. A section
that is absent from one of those files means "not at risk": no events affect it
(event definition) or the modelled perils leave it unaffected (hazard case).
Neither absence should crash the model.

See https://github.com/OasisLMF/OasisLMF/issues/2090 (sparse files)
and https://github.com/OasisLMF/OasisLMF/issues/2091 (unpartitioned files).
"""
import json
import logging
import shutil
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from oasis_data_manager.filestore.backends.local import LocalStorage

from oasislmf.pytools.getmodel.common import (
    SECTION_MERGE_OPTIONS,
    event_defintion_filename, hazard_case_filename, parquetfootprint_meta_filename)
from oasislmf.pytools.getmodel.footprint import (
    HAZARD_CASE_LAYOUT, Footprint, FootprintParquetDynamic, HazardCaseArrays, OasisFootPrintError, confluence_areaperils, hazard_case_runs,
    sort_hazard_case)
from oasislmf.utils.path import setcwd

# the sections a flat file holds are found by pushing a section_id filter down to the reader,
# so the sparse paths are worth running on every engine, not just the default one
DF_ENGINES = ['oasis_data_manager.df_reader.reader.OasisPandasReader',
              'oasis_data_manager.df_reader.reader.OasisPyarrowReader']


# ---------------------------------------------------------------------------
# Fixture data
#
# Two sections, each with its own areaperils. Event 1 spans both sections,
# event 2 touches section 2 only, event 3 touches section 1 only.
# ---------------------------------------------------------------------------

def make_event_definition(rows=None):
    rows = rows if rows is not None else [
        # event_id, section_id, rp_from, rp_to, interpolation, rp
        (1, 1, 10, 20, 0.5, 15),
        (1, 2, 10, 20, 0.5, 15),
        (2, 2, 10, 20, 0.25, 12),
        (3, 1, 10, 20, 0.75, 17),
    ]
    return pd.DataFrame(rows, columns=['event_id', 'section_id', 'rp_from', 'rp_to', 'interpolation', 'rp']).astype(
        {'event_id': 'int32', 'section_id': 'int32', 'rp_from': 'int32', 'rp_to': 'int32',
         'interpolation': 'float64', 'rp': 'int32'})


def make_hazard_case(rows=None):
    rows = rows if rows is not None else [
        # section_id, areaperil_id, return_period, intensity
        (1, 100, 10, 4),
        (1, 100, 20, 8),
        (1, 101, 10, 6),
        (1, 101, 20, 10),
        (2, 200, 10, 2),
        (2, 200, 20, 6),
    ]
    return pd.DataFrame(rows, columns=['section_id', 'areaperil_id', 'return_period', 'intensity']).astype(
        {'section_id': 'int32', 'areaperil_id': 'uint32', 'return_period': 'int32', 'intensity': 'int32'})


def write_parquet(df, path, partitioned):
    if partitioned:
        df.to_parquet(str(path), partition_cols=['section_id'], index=False)
    else:
        df.to_parquet(str(path), index=False)


def build_model(tmp_path, event_definition=None, hazard_case=None,
                partition_event_definition=True, partition_hazard_case=True,
                sections=None, areaperil_ids=None, meta=None):
    """Lay out a dynamic footprint model on disk, ``meta`` adding keys to its footprint meta file.

    Returns: (LocalStorage, Path) the model (static) storage and the run directory.
    """
    event_definition = make_event_definition() if event_definition is None else event_definition
    hazard_case = make_hazard_case() if hazard_case is None else hazard_case

    static_dir = tmp_path / 'static'
    static_dir.mkdir(parents=True, exist_ok=True)
    input_dir = tmp_path / 'run' / 'input'
    input_dir.mkdir(parents=True, exist_ok=True)

    with open(static_dir / parquetfootprint_meta_filename, 'w') as meta_file:
        json.dump({'num_intensity_bins': 10, 'has_intensity_uncertainty': 0, **(meta or {})}, meta_file)

    write_parquet(event_definition, static_dir / event_defintion_filename, partition_event_definition)
    write_parquet(hazard_case, static_dir / hazard_case_filename, partition_hazard_case)

    if sections is None:
        sections = sorted(set(event_definition['section_id']) | set(hazard_case['section_id']))
    pd.DataFrame({'section_id': np.array(sections, dtype='int32')}).to_csv(input_dir / 'sections.csv', index=False)

    if areaperil_ids is None:
        areaperil_ids = sorted(set(hazard_case['areaperil_id']))
    pd.DataFrame({'AreaPerilID': np.array(areaperil_ids, dtype='uint32')}).to_csv(input_dir / 'keys.csv', index=False)

    return LocalStorage(root_dir=str(static_dir), cache_dir=None), tmp_path / 'run'


@contextmanager
def open_footprint(storage, run_dir, areaperil_ids=None,
                   df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader"):
    """Open a FootprintParquetDynamic with the run directory as cwd, as gulmc does."""
    with setcwd(run_dir):
        with FootprintParquetDynamic(storage, df_engine=df_engine, areaperil_ids=areaperil_ids) as footprint:
            yield footprint


def save_footprint(storage, run_dir, shared_dir):
    """Save the footprint with the run directory as cwd, as create_gulmc_structure does."""
    with setcwd(run_dir):
        return FootprintParquetDynamic.save_shared(storage, str(shared_dir))


def areaperils_of(event_footprint):
    return set() if event_footprint is None else set(event_footprint['areaperil_id'])


def intensity_by_areaperil(event_footprint):
    return {row['areaperil_id']: row['intensity'] for row in event_footprint}


# ---------------------------------------------------------------------------
# Complete data in every layout: the baseline that must keep working, and the
# unpartitioned layouts of issue 2091.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('df_engine', DF_ENGINES)
@pytest.mark.parametrize('partition_event_definition', [True, False])
@pytest.mark.parametrize('partition_hazard_case', [True, False])
def test_every_partitioning_layout_builds_the_same_footprint(tmp_path, df_engine, partition_event_definition,
                                                             partition_hazard_case):
    """Each file is flat or partitioned independently of the other, on any reader engine."""
    storage, run_dir = build_model(tmp_path, partition_event_definition=partition_event_definition,
                                   partition_hazard_case=partition_hazard_case)

    with open_footprint(storage, run_dir, df_engine=df_engine) as footprint:
        assert intensity_by_areaperil(footprint.get_event(1)) == {100: 6, 101: 8, 200: 4}
        assert areaperils_of(footprint.get_event(2)) == {200}
        assert areaperils_of(footprint.get_event(3)) == {100, 101}
        assert footprint.get_event(999) is None


@pytest.mark.parametrize('partition_event_definition', [True, False])
@pytest.mark.parametrize('partition_hazard_case', [True, False])
def test_model_data_is_read_once_per_run(tmp_path, footprint_reads, partition_event_definition, partition_hazard_case):
    """Neither file is re-read per event, whatever its layout.

    Re-reading the hazard case per call would cost a read of every portfolio section each time, and
    re-reading a flat event definition a scan of the whole file: both scale with the events in the
    model rather than once per run.
    """
    storage, run_dir = build_model(tmp_path, partition_event_definition=partition_event_definition,
                                   partition_hazard_case=partition_hazard_case)

    with open_footprint(storage, run_dir) as footprint:
        for event_id in (1, 2, 3, 1, 2, 3):
            footprint.get_event(event_id)

    for filename in (hazard_case_filename, event_defintion_filename):
        reads = [path for path in footprint_reads if path.split('/')[0] == filename]
        assert reads, filename
        assert len(reads) == len(set(reads)), filename


def build_many_section_model(tmp_path, num_sections, sections):
    """Lay out a model with one event touching every section, each section with its own areaperil."""
    model_sections = range(1, num_sections + 1)
    event_definition = make_event_definition([(1, section, 10, 20, 0.5, 15) for section in model_sections])
    hazard_case = make_hazard_case([(section, 1000 + section, return_period, intensity)
                                    for section in model_sections
                                    for return_period, intensity in ((10, 4), (20, 8))])
    return build_model(tmp_path, event_definition=event_definition, hazard_case=hazard_case, sections=sections)


@pytest.mark.parametrize('df_engine', DF_ENGINES)
def test_partitioned_files_read_only_the_portfolio_sections(tmp_path, footprint_reads, monkeypatch, df_engine):
    """A portfolio needing few of a partitioned file's sections reads only their section_id=N/ directories.

    Discovering the whole dataset lists every section of the model before any filter applies,
    which takes minutes on a large model even when the portfolio needs only a few sections.
    """
    storage, run_dir = build_many_section_model(tmp_path, num_sections=16, sections=[1, 99])
    monkeypatch.setattr(FootprintParquetDynamic, 'partition_read_max_share', 1 / 8)  # a few sections of a small model

    with open_footprint(storage, run_dir, df_engine=df_engine) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {1001}
        assert footprint.get_event(2) is None

    assert sorted(footprint_reads) == [f'{event_defintion_filename}/section_id=1', f'{hazard_case_filename}/section_id=1']


@pytest.mark.parametrize('df_engine', DF_ENGINES)
def test_portfolio_needing_most_sections_reads_each_file_once(tmp_path, footprint_reads, monkeypatch, df_engine):
    """Past a small share of the sections, one filtered read beats opening every partition in turn."""
    storage, run_dir = build_many_section_model(tmp_path, num_sections=16, sections=list(range(1, 13)))
    monkeypatch.setattr(FootprintParquetDynamic, 'partition_read_max_share', 1 / 8)  # as above: 12 is past it

    with open_footprint(storage, run_dir, df_engine=df_engine) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {1000 + section for section in range(1, 13)}

    assert sorted(footprint_reads) == [event_defintion_filename, hazard_case_filename]


def test_most_sections_read_in_many_parts_discover_the_file_once(tmp_path, footprint_reads, monkeypatch):
    """Read a section at a time, the hazard case is still discovered once, for a load and for a save.

    Each part filtering the file anew would list every section_id=N/ directory again: on a model
    with tens of thousands of sections, that is the cost of a discovery times the number of parts.
    """
    storage, run_dir = build_many_section_model(tmp_path, num_sections=16, sections=list(range(1, 13)))
    monkeypatch.setattr(FootprintParquetDynamic, 'partition_read_max_share', 1 / 8)  # 12 of 16 is past it
    monkeypatch.setattr(FootprintParquetDynamic, 'hazard_case_part_rows', 1)
    monkeypatch.setattr(FootprintParquetDynamic, 'hazard_case_first_part_sections', 1)

    with open_footprint(storage, run_dir) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {1000 + section for section in range(1, 13)}
    assert sorted(footprint_reads) == [event_defintion_filename, hazard_case_filename]

    footprint_reads.clear()
    assert save_footprint(storage, run_dir, tmp_path / 'shared')
    assert sorted(footprint_reads) == [event_defintion_filename, hazard_case_filename]


def test_a_column_typed_differently_across_parts_is_cast_or_refused():
    """A part is cast to the type of the first part's column when no value is lost, and refused otherwise.

    The type a part comes back with depends on which sections it holds: pandas widens a column read
    from sections of different types, so without a check the same data could be truncated or not
    depending on where the parts fall.
    """
    def part(section, intensity_dtype):
        return make_hazard_case([(section, 100, 10, 4), (section, 100, 20, 8)]).astype({'intensity': intensity_dtype})

    arrays = HazardCaseArrays()
    assert arrays.write(part(1, 'float64')) and arrays.write(part(2, 'int32'))
    arrays.close()
    assert arrays.hazard['intensity'].dtype == np.float64
    assert arrays.hazard['intensity'].tolist() == [4, 8, 4, 8]

    arrays = HazardCaseArrays()
    assert arrays.write(part(1, 'int32'))
    with pytest.raises(OasisFootPrintError, match='intensity is int32 in some sections and float64 in others'):
        arrays.write(part(2, 'float64'))


def test_num_intensity_bins_reads_no_model_data_and_a_save_reads_it_once(tmp_path, footprint_reads):
    """gulmc's structure build needs num_intensity_bins alone, then saves the sections once."""
    storage, run_dir = build_model(tmp_path)

    assert Footprint.get_num_intensity_bins(storage) == 10
    assert footprint_reads == []
    assert save_footprint(storage, run_dir, tmp_path / 'shared')
    assert sorted(footprint_reads) == [event_defintion_filename, hazard_case_filename]


@pytest.mark.parametrize('partition_hazard_case', [True, False])
def test_a_save_in_parts_writes_what_a_save_in_one_part_does(tmp_path, monkeypatch, partition_hazard_case):
    """A save reads the hazard case a few sections at a time, never holding it whole.

    Read one section at a time here, with an areaperil in sections of different parts, it must still
    write the same files as a save reading it in one part: rows in order, the (section, return period)
    runs, and the areaperils lying in several sections.
    """
    hazard_case = make_hazard_case([(section, areaperil_id, return_period, intensity)
                                    for section, areaperil_ids in ((1, (100, 500)), (2, (200,)), (3, (300, 500)))
                                    for areaperil_id in areaperil_ids
                                    for return_period, intensity in ((20, 8), (10, 4))])
    event_definition = make_event_definition([(1, section, 10, 20, 0.5, 15) for section in (1, 2, 3)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, hazard_case=hazard_case,
                                   partition_hazard_case=partition_hazard_case)

    assert save_footprint(storage, run_dir, tmp_path / 'one_part')
    monkeypatch.setattr(FootprintParquetDynamic, 'hazard_case_part_rows', 1)
    monkeypatch.setattr(FootprintParquetDynamic, 'hazard_case_first_part_sections', 1)
    assert save_footprint(storage, run_dir, tmp_path / 'in_parts')

    names = sorted(path.name for path in (tmp_path / 'one_part').iterdir())
    assert names == sorted(path.name for path in (tmp_path / 'in_parts').iterdir())
    for name in names:
        if name.endswith('.npy'):
            assert (tmp_path / 'one_part' / name).read_bytes() == (tmp_path / 'in_parts' / name).read_bytes(), name
    assert json.loads((tmp_path / 'one_part' / 'manifest.json').read_text()) == \
        json.loads((tmp_path / 'in_parts' / 'manifest.json').read_text())
    assert np.load(tmp_path / 'in_parts' / 'confluence_areaperils.npy').tolist() == [500]
    # by section, then return period: each section's rows at 10, then at 20
    assert np.load(tmp_path / 'in_parts' / 'hazard_case_run_sections.npy').tolist() == [1, 1, 2, 2, 3, 3]
    assert np.load(tmp_path / 'in_parts' / 'hazard_case_run_return_periods.npy').tolist() == [10, 20, 10, 20, 10, 20]
    assert np.load(tmp_path / 'in_parts' / 'hazard_case_run_offsets.npy').tolist() == [0, 2, 4, 5, 6, 8, 10]


def test_a_prepared_hazard_case_saves_what_an_unprepared_one_does(tmp_path, monkeypatch):
    """hazard_case_layout in the meta file skips the sort and validation, not the section order.

    Only the layout this version reads is trusted: no layout, or another one, is sorted and validated.
    With most sections needed the hazard case is one filtered dataset read, which lists the
    partitions by directory name: section_id=10 comes before section_id=2.
    """
    monkeypatch.setattr(FootprintParquetDynamic, 'partition_read_max_share', 1 / 8)
    saved = {}
    for layout in (None, HAZARD_CASE_LAYOUT + 1, HAZARD_CASE_LAYOUT):
        model_dir = tmp_path / str(layout)
        storage, run_dir = build_many_section_model(model_dir, num_sections=12, sections=list(range(1, 13)))
        if layout is not None:
            meta_path = model_dir / 'static' / parquetfootprint_meta_filename
            meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), 'hazard_case_layout': layout}))
        with open_footprint(storage, run_dir) as footprint:
            assert footprint.hazard_case_prepared is (layout == HAZARD_CASE_LAYOUT)
        assert save_footprint(storage, run_dir, model_dir / 'shared')
        saved[layout] = {path.name: path.read_bytes() for path in (model_dir / 'shared').iterdir()}
    assert saved[HAZARD_CASE_LAYOUT] == saved[None] == saved[HAZARD_CASE_LAYOUT + 1]
    sections = np.load(tmp_path / str(HAZARD_CASE_LAYOUT) / 'shared' / 'hazard_case.section_id.npy')
    assert (np.diff(sections) >= 0).all()


@pytest.mark.parametrize('rows, how', [
    # (section, return period, areaperil, intensity) as read
    ([(10, 10, 1, 1.), (10, 20, 1, 2.), (2, 10, 5, 1.), (2, 10, 6, 3.)], 'whole sections out of order'),
    ([(2, 20, 5, 1.), (2, 10, 5, 1.), (10, 10, 1, 1.)], 'a section out of order inside'),
    ([(2, 10, 6, 1.), (10, 10, 1, 1.), (2, 10, 5, 1.)], 'a section split over two blocks'),
])
def test_the_hazard_case_is_sorted_however_its_rows_arrive(rows, how):
    """sort_hazard_case gives the full order, whether whole sections only need moving or the rows need sorting."""
    df = pd.DataFrame(rows, columns=['section_id', 'return_period', 'areaperil_id', 'intensity'])
    expected = df.sort_values(['section_id', 'return_period', 'areaperil_id', 'intensity'], kind='stable')
    pd.testing.assert_frame_equal(sort_hazard_case(df), expected)


def test_opening_the_footprint_loads_its_sections(tmp_path, footprint_reads):
    """The sections load when the footprint is opened, so unusable model data is refused there, not by a get_event."""
    storage, run_dir = build_model(tmp_path)

    with open_footprint(storage, run_dir) as footprint:
        assert sorted(footprint_reads) == [event_defintion_filename, hazard_case_filename]
        footprint.get_event(1)
        assert sorted(footprint_reads) == [event_defintion_filename, hazard_case_filename]


# ---------------------------------------------------------------------------
# Issue 2090 — sections missing from the event definition file
# ---------------------------------------------------------------------------

def test_section_missing_from_event_definition_loads(tmp_path):
    """Section 2 has hazard data but no events: sections 1 and 2 both still load."""
    event_definition = make_event_definition([(1, 1, 10, 20, 0.5, 15)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, sections=[1, 2])

    with open_footprint(storage, run_dir) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {100, 101}


def test_all_sections_missing_from_event_definition_yields_no_events(tmp_path):
    """A partitioned event definition holding no section of this portfolio: no events."""
    event_definition = make_event_definition([(1, 99, 10, 20, 0.5, 15)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, sections=[1, 2])

    with open_footprint(storage, run_dir) as footprint:
        assert footprint.get_event(1) is None


def test_no_location_sections_yields_no_events(tmp_path):
    """An empty portfolio section list must not be mistaken for an unpartitioned file."""
    storage, run_dir = build_model(tmp_path, sections=[])

    with open_footprint(storage, run_dir) as footprint:
        assert footprint.get_event(1) is None


# ---------------------------------------------------------------------------
# Issue 2090 — sections missing from the hazard case file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('df_engine', DF_ENGINES)
def test_section_missing_from_hazard_case_is_not_at_risk(tmp_path, df_engine):
    """Section 2 has events but no hazard: event 1 keeps section 1's areaperils only."""
    hazard_case = make_hazard_case([(1, 100, 10, 4), (1, 100, 20, 8), (1, 101, 10, 6), (1, 101, 20, 10)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2])

    with open_footprint(storage, run_dir, df_engine=df_engine) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {100, 101}


def test_event_only_in_missing_hazard_section_returns_none(tmp_path):
    """Event 2 only touches section 2, which has no hazard data at all."""
    hazard_case = make_hazard_case([(1, 100, 10, 4), (1, 100, 20, 8)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2])

    with open_footprint(storage, run_dir) as footprint:
        assert footprint.get_event(2) is None


def test_all_sections_missing_from_hazard_case_yields_no_events(tmp_path):
    hazard_case = make_hazard_case([(99, 900, 10, 4), (99, 900, 20, 8)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2], areaperil_ids=[100, 101, 200])

    with open_footprint(storage, run_dir) as footprint:
        assert footprint.get_event(1) is None


def test_hazard_section_emptied_by_areaperil_filter_is_not_at_risk(tmp_path):
    """Section 2 has hazard rows, but none for an areaperil in this portfolio."""
    hazard_case = make_hazard_case([
        (1, 100, 10, 4),
        (1, 100, 20, 8),
        (2, 999, 10, 2),
        (2, 999, 20, 6),
    ])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2], areaperil_ids=[100])

    with open_footprint(storage, run_dir) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {100}
        assert footprint.get_event(2) is None


def test_areaperils_outside_portfolio_are_filtered_out(tmp_path):
    """Only the portfolio's areaperils are returned, sparse data or not."""
    storage, run_dir = build_model(tmp_path, areaperil_ids=[100, 200])

    with open_footprint(storage, run_dir) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {100, 200}


# ---------------------------------------------------------------------------
# Issue 2090 and 2091 together — sparse data in unpartitioned files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('df_engine', DF_ENGINES)
def test_flat_files_tolerate_missing_hazard_sections(tmp_path, df_engine):
    """Flat hazard case with no rows for section 2, which event 2 needs."""
    hazard_case = make_hazard_case([(1, 100, 10, 4), (1, 100, 20, 8)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2],
                                   partition_event_definition=False, partition_hazard_case=False)

    with open_footprint(storage, run_dir, df_engine=df_engine) as footprint:
        assert areaperils_of(footprint.get_event(1)) == {100}
        assert footprint.get_event(2) is None


# ---------------------------------------------------------------------------
# Issue 2090 — sparsity within a section: a missing return period bracket
# ---------------------------------------------------------------------------

def test_missing_rp_to_interpolates_toward_zero(tmp_path):
    """Areaperil 101 has no rp 20 row: the absent intensity reads as 0, not as a crash."""
    hazard_case = make_hazard_case([
        (1, 100, 10, 4),
        (1, 100, 20, 8),
        (1, 101, 10, 6),
    ])
    event_definition = make_event_definition([(1, 1, 10, 20, 0.5, 15)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, hazard_case=hazard_case,
                                   sections=[1], areaperil_ids=[100, 101])

    with open_footprint(storage, run_dir) as footprint:
        # areaperil 101: floor(6 + (0 - 6) * 0.5) == 3
        assert intensity_by_areaperil(footprint.get_event(1)) == {100: 6, 101: 3}


def test_missing_rp_from_interpolates_from_zero(tmp_path):
    """Already supported: absent rp_from reads as intensity 0."""
    hazard_case = make_hazard_case([
        (1, 100, 10, 4),
        (1, 100, 20, 8),
        (1, 101, 20, 10),
    ])
    event_definition = make_event_definition([(1, 1, 10, 20, 0.5, 15)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, hazard_case=hazard_case,
                                   sections=[1], areaperil_ids=[100, 101])

    with open_footprint(storage, run_dir) as footprint:
        # areaperil 101: floor(0 + (10 - 0) * 0.5) == 5
        assert intensity_by_areaperil(footprint.get_event(1)) == {100: 6, 101: 5}


# ---------------------------------------------------------------------------
# Stochastic hazard (probability column) with sparse data
# ---------------------------------------------------------------------------

def test_stochastic_sparse_hazard_probabilities_sum_to_one(tmp_path):
    hazard_case = pd.DataFrame({
        'section_id': np.array([1, 1, 1, 1], dtype='int32'),
        'areaperil_id': np.array([100, 100, 100, 100], dtype='uint32'),
        'return_period': np.array([10, 10, 20, 20], dtype='int32'),
        'intensity': np.array([4, 6, 8, 12], dtype='int32'),
        'probability': [0.4, 0.6, 0.4, 0.6],
    })
    event_definition = make_event_definition([(1, 1, 10, 20, 0.5, 15), (1, 2, 10, 20, 0.5, 15)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, hazard_case=hazard_case,
                                   sections=[1, 2], areaperil_ids=[100])

    with open_footprint(storage, run_dir) as footprint:
        event_footprint = footprint.get_event(1)
        assert areaperils_of(event_footprint) == {100}
        assert event_footprint['probability'].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# What the log says about it
#
# Treating absent sections as not at risk means a portfolio whose section ids do not
# match the model data produces zero losses instead of an error, so the log has to be
# what tells the two apart.
# ---------------------------------------------------------------------------

def records_matching(caplog, level, *fragments):
    return [record.message for record in caplog.records
            if record.levelno == level and all(fragment in record.message for fragment in fragments)]


@contextmanager
def capture_footprint_logs(caplog):
    """Capture the footprint logger whatever level an earlier test left it at.

    redirect_logging (oasislmf/pytools/utils.py) puts every oasislmf.* logger at WARNING and
    never puts the level back, so on a full run the ambient root level caplog raises is not
    enough to see an INFO record: the logger itself has to be raised too.
    """
    logger = logging.getLogger(FootprintParquetDynamic.__module__)
    propagate = logger.propagate
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger=logger.name):
            yield
    finally:
        logger.propagate = propagate


def test_absent_section_is_reported(tmp_path, caplog):
    """A section the model data does not cover is named, with the file it is missing from."""
    hazard_case = make_hazard_case([(1, 100, 10, 4), (1, 100, 20, 8), (1, 101, 10, 6), (1, 101, 20, 10)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2])

    with capture_footprint_logs(caplog):
        with open_footprint(storage, run_dir) as footprint:
            footprint.get_event(1)

    assert records_matching(caplog, logging.INFO, '[2]', hazard_case_filename, 'not at risk')


def test_absent_section_is_reported_once_per_file(tmp_path, caplog):
    """The flat path re-reads per event, so the same absence must not be logged per event."""
    hazard_case = make_hazard_case([(1, 100, 10, 4), (1, 100, 20, 8)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2],
                                   partition_event_definition=False, partition_hazard_case=False)

    with capture_footprint_logs(caplog):
        with open_footprint(storage, run_dir) as footprint:
            for event_id in (1, 2, 1, 2):
                footprint.get_event(event_id)

    assert len(records_matching(caplog, logging.INFO, hazard_case_filename, 'not at risk')) == 1


def test_portfolio_absent_from_event_definition_warns(tmp_path, caplog):
    """Zero losses from a section list that matches nothing is a warning, not silence."""
    event_definition = make_event_definition([(1, 1, 10, 20, 0.5, 15)])
    storage, run_dir = build_model(tmp_path, event_definition=event_definition, sections=[7])

    with capture_footprint_logs(caplog):
        with open_footprint(storage, run_dir) as footprint:
            assert footprint.get_event(1) is None

    assert records_matching(caplog, logging.WARNING, event_defintion_filename, 'every loss will be zero')


def test_portfolio_absent_from_hazard_case_warns(tmp_path, caplog):
    """The same, one file further on: events exist for the portfolio but no hazard does."""
    hazard_case = make_hazard_case([(99, 900, 10, 4), (99, 900, 20, 8)])
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case, sections=[1, 2], areaperil_ids=[100])

    with capture_footprint_logs(caplog):
        with open_footprint(storage, run_dir) as footprint:
            assert footprint.get_event(1) is None

    assert records_matching(caplog, logging.WARNING, hazard_case_filename, 'every loss will be zero')


def test_missing_file_is_reported_as_that_file(tmp_path):
    """A file absent altogether is a broken model, not sparse data: it must still name itself.

    Partition detection has to inspect the file, so it is the first thing to touch a missing
    one; the error the caller sees should be the read failing, not the detection probe.
    """
    storage, run_dir = build_model(tmp_path)
    shutil.rmtree(tmp_path / 'static' / hazard_case_filename)

    with pytest.raises(FileNotFoundError, match=hazard_case_filename):
        with open_footprint(storage, run_dir) as footprint:
            footprint.get_event(1)


def test_complete_model_data_is_quiet(tmp_path, caplog):
    """Nothing absent, nothing said: the reporting must not fire on ordinary models."""
    storage, run_dir = build_model(tmp_path)

    with capture_footprint_logs(caplog):
        with open_footprint(storage, run_dir) as footprint:
            footprint.get_event(1)

    assert records_matching(caplog, logging.INFO, 'not at risk') == []
    assert records_matching(caplog, logging.WARNING, 'every loss will be zero') == []


# ---------------------------------------------------------------------------
# section_merge: how an areaperil lying in several sections of one event is
# merged. An unknown value is refused when the footprint is loaded.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('section_merge', [None, *SECTION_MERGE_OPTIONS])
def test_every_section_merge_option_loads(tmp_path, section_merge):
    storage, run_dir = build_model(tmp_path)
    with setcwd(run_dir), Footprint.load(storage, section_merge=section_merge) as footprint:
        assert intensity_by_areaperil(footprint.get_event(1)) == {100: 6, 101: 8, 200: 4}


def test_unknown_section_merge_is_refused_at_load(tmp_path):
    storage, run_dir = build_model(tmp_path)
    with setcwd(run_dir), pytest.raises(OasisFootPrintError, match="unknown section_merge 'maximum'.*max_independent"):
        Footprint.load(storage, section_merge='maximum')


def test_modelpy_refuses_a_dynamic_footprint(tmp_path):
    """modelpy cannot map a dynamic footprint's intensities to bins; it must say so, not report zero loss."""
    from oasislmf.pytools.getmodel.structure import build_structures
    from oasislmf.utils.exceptions import OasisException

    storage, run_dir = build_model(tmp_path)
    (run_dir / 'static').symlink_to(tmp_path / 'static')  # where a run directory holds the model data
    pd.DataFrame({'item_id': [1, 2], 'coverage_id': [1, 2], 'areaperil_id': [100, 200], 'vulnerability_id': 1,
                  'group_id': 1}).to_csv(run_dir / 'input' / 'items.csv', index=False)
    with pytest.raises(OasisException, match='dynamic footprint.*gulmc'):
        build_structures(str(run_dir), ignore_file_type=set(), peril_filter=[])


def test_modelpy_refusal_holds_for_a_relative_run_directory(tmp_path, monkeypatch):
    """The run directory given relative to the working directory must still find the model's footprint."""
    from oasislmf.pytools.getmodel.structure import build_structures
    from oasislmf.utils.exceptions import OasisException

    storage, run_dir = build_model(tmp_path)
    (run_dir / 'static').symlink_to(tmp_path / 'static')
    pd.DataFrame({'item_id': [1], 'coverage_id': [1], 'areaperil_id': [100], 'vulnerability_id': 1,
                  'group_id': 1}).to_csv(run_dir / 'input' / 'items.csv', index=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OasisException, match='modelpy and gulpy cannot run'):
        build_structures('run', ignore_file_type=set(), peril_filter=[])


@pytest.mark.parametrize('column, value, reason', [
    ('intensity', np.nan, 'intensity that is not finite'),
    ('intensity', 2.0**40, 'outside the int32 range'),
    ('probability', -0.5, 'probability that is not finite or negative'),
    # read as 10, it would join the rp 10 row of the same areaperil in one bracket
    ('return_period', 10.5, 'return_period that is missing or not a whole number'),
    ('return_period', np.nan, 'return_period that is missing or not a whole number'),
])
def test_unusable_hazard_values_are_refused_at_load(tmp_path, column, value, reason):
    hazard_case = make_hazard_case().astype({'intensity': 'float64', 'return_period': 'float64'}).assign(probability=1.0)
    hazard_case.loc[0, column] = value
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case)
    with pytest.raises(OasisFootPrintError, match=reason):
        with open_footprint(storage, run_dir):
            pass


@pytest.mark.parametrize('partition_event_definition', [True, False], ids=['partitioned', 'flat'])
@pytest.mark.parametrize('column, value, reason', [
    ('interpolation', np.nan, 'interpolation that is missing or not finite'),
    ('rp_from', np.nan, 'rp_from that is missing or not a whole number'),
    ('rp_to', 20.5, 'rp_to that is missing or not a whole number'),
])
def test_unusable_event_definition_values_are_refused_at_load(tmp_path, partition_event_definition, column, value, reason):
    """Refused when the footprint is opened, whatever the layout: the event definition is read whole."""
    event_definition = make_event_definition().astype({'rp_from': 'float64', 'rp_to': 'float64'})
    event_definition.loc[0, column] = value
    storage, run_dir = build_model(tmp_path, event_definition=event_definition,
                                   partition_event_definition=partition_event_definition)
    with pytest.raises(OasisFootPrintError, match=reason):
        with open_footprint(storage, run_dir):
            pass


def test_a_distribution_with_no_probability_is_refused_at_load(tmp_path):
    hazard_case = make_hazard_case().assign(probability=1.0)
    hazard_case.loc[hazard_case['areaperil_id'] == 200, 'probability'] = 0.0
    storage, run_dir = build_model(tmp_path, hazard_case=hazard_case)
    with pytest.raises(OasisFootPrintError, match='adding up to 0'):
        with open_footprint(storage, run_dir):
            pass


def test_confluence_counts_an_areaperil_once_per_section_across_return_periods():
    # section 1 lists 7 at two return periods and 5 at one only; 5 is in section 2 as well
    section_id = np.array([1, 1, 1, 1, 2, 2])
    return_period = np.array([10, 10, 20, 20, 10, 10])
    areaperil_id = np.array([5, 7, 7, 9, 5, 6], dtype=np.uint64)
    run_sections, _, run_offsets = hazard_case_runs(section_id, return_period)
    assert confluence_areaperils(areaperil_id, run_sections, run_offsets).tolist() == [5]
