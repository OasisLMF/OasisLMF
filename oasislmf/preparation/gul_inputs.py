__all__ = [
    'get_gul_input_items',
    'write_gul_input_files',
]
import logging
import os
import warnings
from collections import OrderedDict

import pandas as pd
import numpy as np

from oasislmf.pytools.common.data import (building_count_dtype, correlations_headers, correlations_dtype, amplifications_dtype, items_dtype,
                                          COVERAGE_BUILDINGS_FILE, coverage_buildings_dtype,
                                          coverage_buildings_headers,
                                          coverages_dtype, item_adjustment_dtype,
                                          complex_items_meta_dtype,
                                          item_id, coverage_id, group_id, section_id,
                                          DTYPE_IDX)
from oasislmf.pytools.converters.csvtobin.utils import complex_items_write_bin, amplifications_write_bin
from oasislmf.pytools.converters.csvtobin.utils.common import df_to_ndarray
from oasislmf.utils.data import (assign_risk_ids, merge_dataframes, resolve_disaggregation,
                                 structured_dtype_to_pandas)
from oasislmf.utils.defaults import (CORRELATION_GROUP_ID, DISAGGREGATION_ITEMS,
                                     DISAGGREGATION_NONE, DISAGGREGATION_SAMPLES,
                                     DAMAGE_GROUP_ID_COLS,
                                     HAZARD_GROUP_ID_COLS,
                                     OASIS_FILES_PREFIXES, SOURCE_IDX, WRITE_CHUNKSIZE,
                                     get_default_exposure_profile)
from oasislmf.utils.exceptions import OasisException
from oasislmf.utils.fm import SUPPORTED_FM_LEVELS
from oasislmf.utils.log import oasis_log
from oasislmf.utils.path import as_path
from oasislmf.utils.profiles import get_grouped_fm_profile_by_level_and_term_group, get_oed_hierarchy

pd.options.mode.chained_assignment = None

logger = logging.getLogger(__name__)

VALID_OASIS_GROUP_COLS = [
    'item_id',
    'peril_id',
    'coverage_id',
    'coverage_type_id',
    'peril_correlation_group',
    'building_id',
    'risk_id'
]

PERIL_CORRELATION_GROUP_COL = 'peril_correlation_group'

ITEM_KEY_COLS = [
    'areaperil_id',
    'vulnerability_id',
    'amplification_id',
    'intensity_adjustment',
    'return_period',
    'model_data',
]

KEYS_COLUMN_RENAME = {
    'perilid': 'peril_id',
    'coveragetypeid': 'coverage_type_id',
    'areaperilid': 'areaperil_id',
    'vulnerabilityid': 'vulnerability_id',
    'amplificationid': 'amplification_id',
    'modeldata': 'model_data',
    'intensityadjustment': 'intensity_adjustment',
    'returnperiod': 'return_period'
}


def check_has_loc_id(df, name):
    """Raise if ``df`` has no ``loc_id`` column to join the keys and locations on.

    Args:
        df (pandas.DataFrame): the keys or location dataframe
        name (str): which of the two ``df`` is, for the error message
    """
    if 'loc_id' not in df:
        raise OasisException(
            f"The {name} dataframe has no 'loc_id' column to join the keys and locations on. "
            f"Columns found: {sorted(df.columns)}")


def merge_item_key_rows(gul_inputs_df):
    """Reduce the keys rows of each item to one row, combining their sections.

    A key server may return several rows for the same (location, peril, coverage type,
    building), one per section the location falls in. Only the first row of each item is
    kept, with the sections of all its rows joined into its ``section_id`` with ``;``, the
    format ``prepare_sections_df`` splits when building sections.csv.

    Rows of one item that also differ in a key field (areaperil, vulnerability,
    amplification, intensity adjustment, return period or model data) cannot be combined
    into one item. They are reported in a warning and only the rows matching the first
    row's key fields contribute sections.

    Args:
        gul_inputs_df (pandas.DataFrame): GUL inputs with an ``item_id`` column

    Returns:
        pandas.DataFrame: the first row of each item, with ``section_id`` holding the
        sections of the item's rows

    Raises:
        OasisException: if a ``section_id`` is missing or not a whole number
    """
    dup_mask = gul_inputs_df.duplicated(subset='item_id', keep=False).to_numpy()
    contributing = np.ones(len(gul_inputs_df), dtype=bool)

    if dup_mask.any():
        dups = gul_inputs_df.loc[dup_mask]
        key_cols = [col for col in ITEM_KEY_COLS if col in dups]
        if key_cols:
            key_group = dups.groupby(['item_id'] + key_cols, sort=False, dropna=False).ngroup()
            matches_first = (key_group == key_group.groupby(dups['item_id'].to_numpy()).transform('first')).to_numpy()
            conflict_items = dups.loc[~matches_first, 'item_id'].unique()
            if len(conflict_items):
                first_rows = dups.drop_duplicates('item_id').set_index('item_id')
                examples = dups[dups['item_id'].isin(conflict_items[:5])]
                n_values = examples.groupby('item_id', sort=False)[key_cols].nunique(dropna=False)
                detail = "; ".join(
                    f"loc_id {first_rows.at[item, 'loc_id']} peril {first_rows.at[item, 'peril_id']} "
                    f"coverage type {first_rows.at[item, 'coverage_type_id']} "
                    f"building {first_rows.at[item, 'building_id']}: differing "
                    f"{', '.join(col for col in key_cols if n_values.at[item, col] > 1)}"
                    for item in conflict_items[:5])
                logger.warning(
                    "keys: %d item(s) have several keys rows that differ in more than section_id; only "
                    "the first row of each and the rows with the same key fields are used, so the "
                    "others' areaperil/vulnerability and sections are ignored. "
                    "Check the lookup for these items (%s)", len(conflict_items), detail)
                contributing[dup_mask] = matches_first

    merged = gul_inputs_df.drop_duplicates(subset='item_id')
    if 'section_id' in gul_inputs_df:
        combined = combine_item_sections(gul_inputs_df.loc[contributing])
        merged = merged.assign(section_id=merged['item_id'].map(combined).to_numpy())
    return merged


def combine_item_sections(rows):
    """Map each item to its rows' sections, as sorted ``;``-separated text without repeats.

    ``section_id`` is read from keys.csv as text, and a value may already list several
    sections (``3001;3002``). A key server that writes its ids as floats gives ``3.0``,
    which is section 3. A blank is a lookup failure, which belongs in keys-errors.csv.
    """
    sections = (rows[['item_id', 'loc_id', 'peril_id']]
                .assign(section_id=rows['section_id'].astype(str).str.split(';'))
                .explode('section_id'))
    numeric = pd.to_numeric(sections['section_id'].str.strip(), errors='coerce')
    invalid = (numeric.isna() | (numeric % 1 != 0)).to_numpy()
    if invalid.any():
        bad = sections[invalid].drop_duplicates()
        raise OasisException(
            f"keys: {invalid.sum()} section_id value(s) are missing or not whole numbers, e.g. "
            f"{', '.join(f'loc_id {loc} peril {peril}: {v!r}' for _, loc, peril, v in bad.head(5).itertuples(index=False))}. "
            "A location the lookup could not place in a section should be a keys error")

    sections = (pd.DataFrame({'item_id': sections['item_id'].to_numpy(), 'section_id': numeric.to_numpy().astype('int64')})
                .drop_duplicates()
                .sort_values(['item_id', 'section_id'], kind='stable'))
    text = sections['section_id'].astype(str)
    single = ~sections['item_id'].duplicated(keep=False).to_numpy()
    # most items have one section: only the others need a per-item join
    return pd.concat([
        pd.Series(text.to_numpy()[single], index=sections['item_id'].to_numpy()[single]),
        text[~single].groupby(sections['item_id'].to_numpy()[~single], sort=False).agg(';'.join),
    ])


def prepare_sections_df(gul_inputs_df):
    sections = gul_inputs_df.loc[:, ['section_id']].drop_duplicates()
    sections['section_id'] = sections['section_id'].astype(str).str.split(';')
    sections = sections.explode('section_id').drop_duplicates()
    sections['section_id'] = sections['section_id'].astype(section_id[DTYPE_IDX])
    return sections


def prepare_coverages_df(gul_inputs_df):
    """One row per coverage, sorted by coverage_id: coverages.bin is positional, and coverage_id
    does not follow item_id order (a location's first peril need not carry all its coverages).
    """
    return (gul_inputs_df[list(structured_dtype_to_pandas(coverages_dtype))]
            .drop_duplicates(subset='coverage_id')
            .sort_values('coverage_id'))


def coverages_write_gul_bin(data, file_path, dtype):
    """Write coverages.bin: one tiv per coverage, in coverage_id order.

    coverage_id is the record's POSITION rather than a stored field, so a coverage missing from
    the frame would silently shift every record after it and every reader would take the wrong
    tiv. The file is a published format that third-party models parse directly, so it holds the
    tiv and nothing else -- the building count goes to coverage_buildings, see
    write_coverage_buildings.
    """
    df_to_ndarray(data, dtype)['tiv'].tofile(file_path)


def write_coverage_buildings(gul_inputs_df, target_dir, intermediary_csv=False, chunksize=WRITE_CHUNKSIZE):
    """Write the per-coverage building count, when there is anything to say.

    Written only when some coverage carries more than one building: an unpacked input set has
    nothing to record, and emitting an all-ones file for every model would make a file that is
    almost always noise. The readers treat absence as all-ones, which is the same path packing
    takes with N == 1.

    coverage_id is stored rather than positional here, unlike coverages.bin -- 4 bytes a coverage
    to make a truncated file detectable rather than silently shifted.

    Args:
        gul_inputs_df (pd.DataFrame): the GUL inputs frame, carrying coverage_id and n_building.
        target_dir (str): directory to write into.
        intermediary_csv (bool): also write the csv form.
        chunksize (int): chunk size for writing the csv.

    Returns:
        str | None: the path written, or None when there was nothing to write.
    """
    if 'n_building' not in gul_inputs_df.columns:
        return None
    data = (gul_inputs_df[list(coverage_buildings_headers)]
            .drop_duplicates(subset='coverage_id')
            .sort_values('coverage_id'))
    if data.empty or int(data['n_building'].abs().max()) <= 1:
        return None

    file_path = os.path.join(target_dir, f'{COVERAGE_BUILDINGS_FILE}.bin')
    df_to_ndarray(data, coverage_buildings_dtype).tofile(file_path)
    if intermediary_csv:
        write_file(data, os.path.join(target_dir, f'{COVERAGE_BUILDINGS_FILE}.csv'),
                   structured_dtype_to_pandas(coverage_buildings_dtype), chunksize=chunksize)
    return file_path


def complex_items_write_gul_bin(data, file_path, dtype):
    with open(file_path, 'wb') as f:
        complex_items_write_bin(data, f, dtype)


def amplifications_write_gul_bin(data, file_path, dtype):
    with open(file_path, 'wb') as f:
        amplifications_write_bin(df_to_ndarray(data, dtype), f)


def default_write_gul_bin(data, file_path, dtype):
    df_to_ndarray(data, dtype).tofile(file_path)


files_write_info = {
    'complex_items': {"csv_dtype": {'item_id': item_id[DTYPE_IDX], 'coverage_id': coverage_id[DTYPE_IDX], 'model_data': str, 'group_id': group_id[DTYPE_IDX]},
                      "bin_dtype": complex_items_meta_dtype,
                      "write_bin": complex_items_write_gul_bin,
                      "required_col": {'model_data'}},

    'items': {"csv_dtype": structured_dtype_to_pandas(items_dtype),
              "bin_dtype": items_dtype},
    'coverages': {"csv_dtype": structured_dtype_to_pandas(coverages_dtype),
                  "bin_dtype": coverages_dtype,
                  "write_bin": coverages_write_gul_bin,
                  "prepare_data": prepare_coverages_df},
    'amplifications': {"csv_dtype": structured_dtype_to_pandas(amplifications_dtype),
                       "bin_dtype": amplifications_dtype,
                       "write_bin": amplifications_write_gul_bin,
                       "required_col": {'amplification_id'}},
    'sections': {"csv_dtype": {'section_id': section_id[DTYPE_IDX]},
                 "prepare_data": prepare_sections_df,
                 "required_col": {'section_id'}},
    'item_adjustments': {"csv_dtype": structured_dtype_to_pandas(item_adjustment_dtype),
                         "required_col": {'intensity_adjustment'}},
}


def process_group_id_cols(group_id_cols, exposure_df_columns, has_correlation_groups, default_group_id_cols=DAMAGE_GROUP_ID_COLS):
    """Cleans out columns that are not valid oasis group columns.

    Valid group id columns can be either
    1. exist in the location file
    2. be listed as a useful internal col

    When no column is left, because every requested column is missing or none was requested,
    the valid columns of ``default_group_id_cols`` are used instead, with a warning if columns were
    requested. Without this, correlations would leave ``peril_correlation_group`` as the only
    column, and every location in the portfolio would share one group per peril correlation group.
    An account-only portfolio, such as cyber, has no ``LocNumber``, so it falls back to
    ``PortNumber`` and ``AccNumber``.

    Args:
        group_id_cols: (List[str]) the ID columns that are going to be filtered
        exposure_df_columns: (List[str]) the columns in the exposure dataframe
        has_correlation_groups: (bool) if set to True means that we are hashing with correlations in mind therefore the
                             "peril_correlation_group" column is added
        default_group_id_cols: (List[str]) the columns used when no requested column is valid,
                               ``DAMAGE_GROUP_ID_COLS`` or ``HAZARD_GROUP_ID_COLS``

    Returns: (List[str]) the filtered columns, as a new list; ``group_id_cols`` is not modified
    """
    valid_cols = list(exposure_df_columns) + VALID_OASIS_GROUP_COLS
    filtered_cols = []
    for col in group_id_cols:
        if col in valid_cols:
            filtered_cols.append(col)
        else:
            warnings.warn('Column {} not found in loc file, or a valid internal oasis column'.format(col))

    if not filtered_cols:
        filtered_cols = [col for col in default_group_id_cols if col in valid_cols]
        if group_id_cols:
            warnings.warn('None of the group id columns {} is in the exposure file or a valid internal oasis column, '
                          'using the default group id columns {} instead'.format(list(group_id_cols), filtered_cols))

    if PERIL_CORRELATION_GROUP_COL not in filtered_cols and has_correlation_groups is True:
        filtered_cols.append(PERIL_CORRELATION_GROUP_COL)

    return filtered_cols


BUILDING_LEVEL_GROUP_COLS = ('building_id', 'risk_id')


def warn_if_building_group_cols_are_inert(damage_group_id_cols, hazard_group_id_cols, disaggregation):
    """Warn when a building-level group field cannot do anything in the chosen mode.

    Under ``samples`` a location keeps one item and ``building_id`` is pinned to 1, so a
    building-level field is consumed by the hash and changes nothing. The buildings are already
    independent -- each draws its own random block -- which is the opposite of what a reader of
    the setting expects it to be arranging. Silence here is the dangerous outcome: the run
    succeeds, the losses look reasonable, and a correlation assumption the modeller configured
    has quietly stopped applying.

    A warning rather than an error. The run is correct; it is the setting that has become
    meaningless, and a model carrying it for ``items`` use must keep working.

    Args:
        damage_group_id_cols (list[str] | None): resolved damage group columns.
        hazard_group_id_cols (list[str] | None): resolved hazard group columns.
        disaggregation (str | None): the resolved disaggregation mode.
    """
    if disaggregation != DISAGGREGATION_SAMPLES:
        return
    for name, cols in (('damage', damage_group_id_cols), ('hazard', hazard_group_id_cols)):
        inert = sorted(set(cols or ()).intersection(BUILDING_LEVEL_GROUP_COLS))
        if inert:
            warnings.warn(
                f"{', '.join(inert)} in the {name} group fields has no effect under "
                f"--disaggregation samples: a location keeps one item and its buildings already "
                f"draw independently of each other. Use --disaggregation items to group on "
                f"buildings, or --disaggregation none for buildings that move together."
            )


def resolve_zero_tiv_dependency_sources(gul_inputs_df, coverage_dependency_settings):
    """Mark zero-TIV coverages that must be kept because they drive a kept dependent.

    A source coverage's damage is physical and does not depend on whether the source itself is
    insured, so an uninsured building has to survive the zero-TIV filter in order to drive its
    contents. Retention is resolved from the insured end backwards, to a fixed point rather than
    one pass per configured pair: in a chain building -> contents -> BI with only BI insured,
    keeping contents also requires keeping the building.

    Rows are paired on (loc_id, peril_id, areaperil_id), the triple a dependent pairs its source
    on, so a source that no dependent can pair with is still dropped.

    Args:
        gul_inputs_df (pandas.DataFrame): GUL input items, carrying columns tiv, coverage_type_id,
            loc_id, peril_id and areaperil_id.
        coverage_dependency_settings (list[tuple[int, int]]): coverage dependency pairs as
            (source_coverage_type, dependent_coverage_type). Empty or None retains nothing.

    Returns:
        pandas.Series: boolean mask over gul_inputs_df.index, True where a zero-TIV row must be
            kept because it drives a kept dependent.
    """
    keep_zero_tiv_source = pd.Series(False, index=gul_inputs_df.index)
    if not coverage_dependency_settings:
        return keep_zero_tiv_source

    tiv_positive = gul_inputs_df['tiv'] > 0
    pair_key = pd.MultiIndex.from_arrays(
        [gul_inputs_df['loc_id'], gul_inputs_df['peril_id'], gul_inputs_df['areaperil_id']])
    # each pass can only extend the chain by one link, so len(pairs) passes always suffice
    for _ in range(len(coverage_dependency_settings)):
        kept_before = keep_zero_tiv_source.sum()
        for source_cov_type, dependent_cov_type in coverage_dependency_settings:
            # recomputed per pair, so a pair settled earlier in this pass is already visible
            kept = tiv_positive | keep_zero_tiv_source
            dependent_rows = (kept & (gul_inputs_df['coverage_type_id'] == dependent_cov_type)).to_numpy()
            if not dependent_rows.any():
                continue
            drives_a_kept_dependent = pd.Series(
                pair_key.isin(pair_key[dependent_rows]), index=gul_inputs_df.index)
            keep_zero_tiv_source |= (
                (gul_inputs_df['coverage_type_id'] == source_cov_type)
                & (~kept)
                & drives_a_kept_dependent
            )
        if keep_zero_tiv_source.sum() == kept_before:
            break
    return keep_zero_tiv_source


def validate_single_source_per_coverage(gul_inputs_df):
    """Check that a dependent coverage's linked items all name one source coverage.

    gulmc's dependency forest is coverage-level, so the items of one coverage must all be linked to
    items of the same source coverage. This holds by construction where the links are resolved (a
    coverage's items share loc_id, building_id and coverage_type_id), so this guards against a
    future change rather than a known shape.

    Args:
        gul_inputs_df (pandas.DataFrame): GUL input items, carrying columns source_item_id, item_id
            and coverage_id.

    Raises:
        OasisException: if any coverage has items linked to more than one source coverage.
    """
    linked_mask = gul_inputs_df['source_item_id'] > 0
    if not linked_mask.any():
        return
    # first-occurrence view: duplicate item_id labels cannot be reindexed against
    item_to_coverage = gul_inputs_df.drop_duplicates(subset='item_id').set_index('item_id')['coverage_id']
    linked = gul_inputs_df.loc[linked_mask, ['coverage_id', 'source_item_id']].copy()
    linked['_src_cov'] = item_to_coverage.reindex(linked['source_item_id'].to_numpy()).to_numpy()
    multi_source = linked.groupby('coverage_id')['_src_cov'].nunique()
    bad_coverages = multi_source.index[multi_source != 1]
    if len(bad_coverages):
        raise OasisException(
            f"coverage dependency: dependent coverage(s) "
            f"{sorted(int(c) for c in bad_coverages)[:10]} have items linked to items of more "
            "than one source coverage; a dependent coverage must have a single source."
        )


def validate_source_and_dependent_building_counts(gul_inputs_df):
    """Check that a dependent item and its source pack the same number of buildings.

    gulmc drives building b of a dependent from building b of its source, so the pairing is only
    meaningful if the two items carry the same count. A dependent and its source share a location,
    so this holds by construction; a mismatch means the link was resolved across locations, and the
    per-building correspondence would be silently wrong rather than detectably so.

    Args:
        gul_inputs_df (pandas.DataFrame): GUL input items, carrying columns source_item_id, item_id
            and (when disaggregation packs buildings) number_of_buildings.

    Raises:
        OasisException: if any linked item's building count differs from its source's.
    """
    if 'number_of_buildings' not in gul_inputs_df.columns:
        return
    linked_mask = gul_inputs_df['source_item_id'] > 0
    if not linked_mask.any():
        return
    # first-occurrence view: duplicate item_id labels cannot be reindexed against
    item_to_buildings = gul_inputs_df.drop_duplicates(subset='item_id').set_index('item_id')['number_of_buildings']
    linked = gul_inputs_df.loc[linked_mask, ['item_id', 'source_item_id', 'number_of_buildings']]
    source_buildings = item_to_buildings.reindex(linked['source_item_id'].to_numpy()).to_numpy()
    # a source_item_id with no matching item is a different fault; leave it to whatever owns that
    known = ~pd.isna(source_buildings)
    mismatch = known & (source_buildings != linked['number_of_buildings'].to_numpy())
    if mismatch.any():
        sample = linked.loc[mismatch, ['item_id', 'source_item_id']].head(5).to_dict('records')
        raise OasisException(
            f"coverage dependency: {int(mismatch.sum())} item(s) pack a different number of "
            f"buildings than the source item they depend on, so building b of the dependent has "
            f"no building b in the source. First few: {sample}."
        )


@oasis_log
def get_gul_input_items(
    location_df,
    keys_df,
    correlations=False,
    peril_correlation_group_df=None,
    exposure_profile=get_default_exposure_profile(),
    damage_group_id_cols=None,
    hazard_group_id_cols=None,
    disaggregation=None,
    coverage_dependency_settings=None
):
    """Generates GUL (Ground-Up Loss) input items by combining location and keys data.

    This function creates the foundational data structure for loss calculations by
    merging exposure (location) data with model keys data. Each resulting row
    represents a unique combination of location, peril, coverage type, and building
    that will flow through the loss calculation pipeline.

    Overview of Processing Flow:
    ===========================
    1. SETUP: Load profiles, extract TIV columns, prepare location data
    2. MERGE: Join location_df with keys_df on loc_id to create base GUL items
    3. COVERAGE UNPACKING: Set TIV values based on coverage_type_id
    4. DISAGGREGATION: If enabled, expand rows by NumberOfBuildings
    5. ID ASSIGNMENT: Compute item_id, coverage_id, group_id, hazard_group_id
    6. FINALIZE: Select required columns and return

    Key Data Structures:
    ===================
    - location_df: Source exposure data with TIV columns (BuildingTIV, ContentsTIV, etc.)
    - keys_df: Model lookup results mapping locations to model-specific IDs
      (areaperil_id, vulnerability_id, peril_id, coverage_type_id)
    - gul_inputs_df: Output DataFrame with one row per (location, peril, coverage, building)

    Key Output Columns:
    ==================
    - item_id: Unique identifier for each GUL item (loc_id, peril_id, coverage_type_id, building_id)
    - coverage_id: Groups items by (loc_id, building_id, coverage_type_id)
    - group_id: Damage correlation group (hashed from damage_group_id_cols)
    - hazard_group_id: Hazard correlation group (hashed from hazard_group_id_cols)
    - tiv: Total Insured Value for this item's coverage type
    - areaperil_id, vulnerability_id: Model-specific identifiers from keys

    Disaggregation:
    ==============
    When disaggregation=DISAGGREGATION_ITEMS and NumberOfBuildings > 1:
    - TIV is divided by NumberOfBuildings
    - Rows are repeated NumberOfBuildings times
    - Each repeated row gets a unique building_id (1 to NumberOfBuildings)
    This allows modeling individual buildings within an aggregate location.

    Args:
        location_df (pandas.DataFrame): Exposure data with columns including loc_id,
            PortNumber, AccNumber, LocNumber, TIV columns, NumberOfBuildings, IsAggregate.
        keys_df (pandas.DataFrame): Model keys with columns including locid/loc_id,
            perilid, coveragetypeid, areaperilid, vulnerabilityid.
        correlations (bool, optional): If True, merge with peril_correlation_group_df
            for correlation modeling. Default False.
        peril_correlation_group_df (pandas.DataFrame, optional): Correlation group
            definitions when correlations=True.
        exposure_profile (dict, optional): Maps OED fields to FM term types.
        damage_group_id_cols (list[str], optional): Columns used to compute group_id
            via hashing. Default: ['loc_id', 'peril_correlation_group'].
        hazard_group_id_cols (list[str], optional): Columns used to compute hazard_group_id
            via hashing. Default: ['loc_id'].
        disaggregation (str, optional): where a location's NumberOfBuildings is separated.
            ``DISAGGREGATION_NONE`` keeps one item holding the whole location;
            ``DISAGGREGATION_ITEMS`` expands one item per building; ``DISAGGREGATION_SAMPLES``
            keeps one item per (location, peril, coverage_type) holding TIV / NumberOfBuildings,
            with the count in a ``number_of_buildings`` column that write_coverage_buildings must
            write, or the losses come out divided by it. Default ``DISAGGREGATION_SAMPLES``.
        coverage_dependency_settings (list[tuple[int, int]], optional): coverage dependency pairs
            as (source_coverage_type, dependent_coverage_type), from
            model_settings.coverage_dependency_settings. Each dependent item is linked to the
            source item at its own location, building and peril via source_item_id, and a zero-TIV
            source is retained where it has a dependent to drive. Empty or None disables it.

    Returns:
        pandas.DataFrame: GUL inputs with columns including item_id, coverage_id,
            group_id, hazard_group_id, tiv, areaperil_id, vulnerability_id, peril_id,
            coverage_type_id, building_id, and location identifiers.

    Raises:
        OasisException: If exposure profile is missing FM term information.
        OasisException: If merge of location and keys data produces empty result.
        OasisException: If all rows have zero TIV after filtering.
    """
    disaggregation = resolve_disaggregation(disaggregation)

    # =========================================================================
    # SETUP PHASE: Load profiles and extract configuration
    # =========================================================================
    # Get the grouped exposure profile - describes FM terms (TIV, limit, deductible)
    # for site coverage level and OED hierarchy terms (portfolio, account, location)
    profile = get_grouped_fm_profile_by_level_and_term_group(exposure_profile=exposure_profile)

    if not profile:
        raise OasisException(
            'Source exposure profile is possibly missing FM term information: '
            'FM term definitions for TIV, limit, deductible, attachment and/or share.'
        )

    # Get the OED hierarchy terms profile - this defines the column names for loc.
    # ID, acc. ID, policy no. and portfolio no., as used in the source exposure
    # and accounts files. This is to ensure that the method never makes hard
    # coded references to the corresponding columns in the source files, as
    # that would mean that changes to these column names in the source files
    # may break the method
    oed_hierarchy = get_oed_hierarchy(exposure_profile=exposure_profile)
    loc_num = oed_hierarchy['locnum']['ProfileElementName']
    acc_num = oed_hierarchy['accnum']['ProfileElementName']
    portfolio_num = oed_hierarchy['portnum']['ProfileElementName']

    # The (site) coverage FM level ID (# 1 in the OED FM levels hierarchy)
    cov_level_id = SUPPORTED_FM_LEVELS['site coverage']['id']

    # Get the TIV column names and corresponding coverage types
    tiv_terms = OrderedDict({v['tiv']['CoverageTypeID']: v['tiv']['ProfileElementName'] for k, v in profile[cov_level_id].items()})
    tiv_cols = list(set(tiv_col for tiv_col in tiv_terms.values() if tiv_col in location_df.columns))

    # Create the basic GUL inputs dataframe from merging the exposure and
    # keys dataframes on loc_id; filter out any rows with
    # zeros for TIVs for all coverage types, and replace any nulls in the
    # cond.num. and TIV columns with zeros

    # add default values if missing
    if 'IsAggregate' not in location_df.columns:
        location_df['IsAggregate'] = 0
    else:
        location_df['IsAggregate'] = location_df['IsAggregate'].fillna(0)

    # Make sure NumberOfBuildings is there and filled (not mandatory), otherwise assume NumberOfBuildings = 1
    if 'NumberOfBuildings' not in location_df.columns:
        location_df['NumberOfBuildings'] = 1
    else:
        location_df['NumberOfBuildings'] = location_df['NumberOfBuildings'].fillna(1)

    # Whether a location's buildings must stay separate downstream. The site fm levels aggregate on
    # ('loc_id', 'risk_id') and assign_risk_ids only gives a building its own risk_id when
    # IsAggregate == 1, so only then does each building get its own site node carrying
    # term/NumberOfRisks. Otherwise they share one node and are summed before any term applies, so
    # the building dimension is already dead and the ground-up tool sums them at source.
    if disaggregation == DISAGGREGATION_SAMPLES:
        location_df['keep_buildings_separate'] = (
            (location_df['IsAggregate'] == 1) & (location_df['NumberOfBuildings'] > 1)
        ).astype('int8')

    # Select only the columns required. This reduces memory use significantly for portfolios
    # that include many OED columns.
    exposure_df_gul_inputs_cols = ['loc_id', portfolio_num, acc_num, loc_num, 'NumberOfBuildings', 'IsAggregate', 'LocPeril'] + tiv_cols
    if disaggregation == DISAGGREGATION_SAMPLES:
        exposure_df_gul_inputs_cols.append('keep_buildings_separate')
    if SOURCE_IDX['loc'] in location_df:
        exposure_df_gul_inputs_cols += [SOURCE_IDX['loc']]

    # it is assumed that correlations are False for now, correlations for group ID hashing are assessed later on in
    # the process to re-hash the group ID with the correlation "peril_correlation_group" column name. This is because
    # the correlations is achieved later in the process leading to a chicken and egg problem

    # set damage_group_id_cols
    if not damage_group_id_cols:
        # damage_group_id_cols is None or an empty list
        damage_group_id_cols = DAMAGE_GROUP_ID_COLS
    else:
        # remove any duplicate column names used to assign group_id
        damage_group_id_cols = list(set(damage_group_id_cols))

    # only add damage group col if not an internal oasis col or if not present already in exposure_df_gul_inputs_cols
    for col in damage_group_id_cols:
        if col in VALID_OASIS_GROUP_COLS:
            pass
        elif col not in exposure_df_gul_inputs_cols:
            exposure_df_gul_inputs_cols.append(col)

    # set hazard_group_id_cols
    if not hazard_group_id_cols:
        # hazard_group_id_cols is None or an empty list
        hazard_group_id_cols = HAZARD_GROUP_ID_COLS
    else:
        # remove any duplicate column names used to assign group_id
        hazard_group_id_cols = list(set(hazard_group_id_cols))

    # only add hazard group col if not an internal oasis col or if not present already in exposure_df_gul_inputs_cols
    for col in hazard_group_id_cols:
        if col in VALID_OASIS_GROUP_COLS:
            pass
        elif col not in exposure_df_gul_inputs_cols:
            exposure_df_gul_inputs_cols.append(col)

    # Both lists are resolved by here, so the mode can be checked against them once.
    warn_if_building_group_cols_are_inert(damage_group_id_cols, hazard_group_id_cols, disaggregation)

    # Check if correlation group field is used to drive damage group id
    # and test that it's present and populated with integers

    correlation_group_id = CORRELATION_GROUP_ID
    correlation_field = correlation_group_id[0]
    correlation_check = False
    if damage_group_id_cols == correlation_group_id:
        if correlation_field in location_df.columns:
            if location_df[correlation_field].astype('uint32').isnull().sum() == 0:
                correlation_check = True

    actual_tiv_cols = [tiv_col for tiv_col in tiv_cols if tiv_col in location_df.columns]
    location_df[actual_tiv_cols] = location_df[actual_tiv_cols].fillna(0.0)
    location_df = location_df[(location_df[actual_tiv_cols] != 0).any(axis=1)]

    check_has_loc_id(location_df, 'location')
    gul_inputs_df = (location_df[list(set(exposure_df_gul_inputs_cols).intersection(location_df.columns))]
                     .drop_duplicates('loc_id', ignore_index=True))

    # =========================================================================
    # MERGE PHASE: Join location data with model keys
    # =========================================================================
    # Keys file uses camelCase headers; rename to snake_case for consistency
    keys_df.columns = keys_df.columns.str.lower()
    keys_df.rename(
        columns={'locid': 'loc_id' if 'loc_id' not in keys_df else 'locid', **KEYS_COLUMN_RENAME},
        inplace=True,
        copy=False  # Pandas copies column data by default on rename
    )
    check_has_loc_id(keys_df, 'keys')

    # If the keys file relates to a complex/custom model then look for a
    # ``modeldata`` column in the keys file, and ignore the area peril
    # and vulnerability ID columns, unless it's the dynamic model generator which
    # uses them
    if 'model_data' in keys_df and 'areaperil_id' not in keys_df and 'vulnerability_id' not in keys_df:
        keys_df['areaperil_id'] = keys_df['vulnerability_id'] = -1
    gul_inputs_df = merge_dataframes(
        keys_df,
        gul_inputs_df,
        join_on='loc_id',
        how='inner',
    )
    if gul_inputs_df.empty:
        raise OasisException(
            "Joining the keys and locations on 'loc_id' matched no row. A keys row joins a "
            "location when its LocID equals the location's loc_id. Sample keys loc_id values: "
            f"{keys_df['loc_id'].drop_duplicates().head(5).tolist()}, sample location loc_id values: "
            f"{location_df['loc_id'].drop_duplicates().head(5).tolist()}"
        )

    # Free memory after merge, before memory-intensive restructuring of data
    del keys_df

    # =========================================================================
    # COVERAGE UNPACKING: Set TIV based on coverage type
    # =========================================================================
    # Map coverage_type_id to the appropriate TIV column (BuildingTIV, ContentsTIV, etc.)
    cols_by_cov_type = {}
    for cov_type in gul_inputs_df.coverage_type_id.unique():
        tiv_col = tiv_terms[cov_type]
        cols_by_cov_type[cov_type] = {
            'tiv_col': tiv_col
        }

    # If disaggregating (or packing), divide TIV by NumberOfBuildings so each building
    # carries an equal share. In packing mode the single item holds the per-building TIV
    # and gulmc replicates it across the N building blocks it generates.
    if disaggregation != DISAGGREGATION_NONE:
        # split TIV
        gul_inputs_df[tiv_cols] = gul_inputs_df[tiv_cols].div(np.maximum(1, gul_inputs_df['NumberOfBuildings']), axis=0)

    # Set tiv column based on coverage_type_id (vectorized)
    gul_inputs_df['tiv'] = 0.0
    for cov_type, tiv_col in cols_by_cov_type.items():
        mask = gul_inputs_df['coverage_type_id'] == cov_type
        gul_inputs_df.loc[mask, 'tiv'] = gul_inputs_df.loc[mask, tiv_col['tiv_col']]

    keep_zero_tiv_source = resolve_zero_tiv_dependency_sources(gul_inputs_df, coverage_dependency_settings)

    # Filter out rows with zero TIV, except retained dependency sources
    gul_inputs_df = gul_inputs_df[(gul_inputs_df['tiv'] > 0) | keep_zero_tiv_source]

    if gul_inputs_df.empty:
        raise OasisException('Empty gul_inputs_df dataframe after dropping rows with zero tiv: please check the exposure input files')

    # =========================================================================
    # DISAGGREGATION: Expand rows by NumberOfBuildings
    # =========================================================================
    # For aggregate locations (NumberOfBuildings > 1), create one row per building
    # Each building gets a unique building_id and its share of the TIV
    if disaggregation == DISAGGREGATION_SAMPLES:
        # One item per (loc, peril, coverage_type); the buildings ride in the sample dimension
        # downstream and the per-item count goes to coverage_buildings. building_id stays 1,
        # so listing it in the group_id columns no longer separates a location's buildings.
        gul_inputs_df = gul_inputs_df.copy()
        gul_inputs_df['number_of_buildings'] = np.maximum(
            1, gul_inputs_df['NumberOfBuildings'].values).astype(building_count_dtype)
        gul_inputs_df['building_id'] = 1
    elif disaggregation == DISAGGREGATION_ITEMS:
        repeat_counts = np.maximum(1, gul_inputs_df['NumberOfBuildings'].values).astype(building_count_dtype)
        # Repeat rows using np.repeat + iloc (faster than iterative expansion)
        gul_inputs_df = gul_inputs_df.iloc[np.repeat(np.arange(len(gul_inputs_df)), repeat_counts)].reset_index(drop=True)
        # Assign building_id: 1, 2, ..., n for each location, by numbering the repeated rows
        # from the position the location's first row was expanded to
        first_building = np.repeat(np.cumsum(repeat_counts) - repeat_counts, repeat_counts)
        gul_inputs_df['building_id'] = np.arange(len(gul_inputs_df)) - first_building + 1
    else:
        gul_inputs_df = gul_inputs_df.copy()
        gul_inputs_df['building_id'] = 1

    # Both must exist on every path -- il_inputs reads them separately to split the terms.
    # Outside packing each item is a single building.
    if 'number_of_buildings' not in gul_inputs_df.columns:
        gul_inputs_df['number_of_buildings'] = building_count_dtype.type(1)
    if 'keep_buildings_separate' not in gul_inputs_df.columns:
        gul_inputs_df['keep_buildings_separate'] = np.int8(0)

    # The wire form for coverages.bin: the two columns above folded into one signed field, so the
    # count and the keep-separate flag cannot be read apart from each other downstream. A plain
    # single-building coverage stays +1, exactly as before packing existed. It sits on the COVERAGE
    # because buildings belong to the location, so every coverage of one carries the same value.
    gul_inputs_df['n_building'] = np.where(
        gul_inputs_df['keep_buildings_separate'] == 1,
        -gul_inputs_df['number_of_buildings'],
        gul_inputs_df['number_of_buildings'],
    ).astype('i4')

    # =========================================================================
    # ID ASSIGNMENT: Compute item_id, coverage_id, group_id, hazard_group_id
    # =========================================================================
    # risk_id/NumberOfRisks: Used for aggregate exposure handling in FM
    gul_inputs_df = assign_risk_ids(gul_inputs_df)

    # item_id and coverage_id are numbered in sorted key order, not row order: the keys row order
    # depends on the lookup (e.g. on how many chunks a multiprocessed lookup split the locations
    # into - see #2211). The rows themselves stay in keys order, so duplicate keys rows for the
    # same item keep their keys file order for merge_item_key_rows.
    # item_id: Unique per (location, peril, coverage_type, building) - the fundamental GUL unit
    gul_inputs_df['item_id'] = gul_inputs_df.groupby(
        ['loc_id', 'peril_id', 'coverage_type_id', 'building_id'], sort=True, observed=True).ngroup().astype('int32') + 1
    # coverage_id: Groups items by (location, coverage_type, building) - ignores peril. Not
    # necessarily in item_id order, so coverages are written sorted by coverage_id.
    gul_inputs_df['coverage_id'] = gul_inputs_df.groupby(
        ['loc_id', 'coverage_type_id', 'building_id'], sort=True, observed=True).ngroup().astype('int32') + 1

    # Link each dependent item to its source item at the same (loc_id, building_id, peril_id);
    # 0 = independent. Per item rather than per coverage so the engine never has to infer the
    # pairing from item ordering, which can cross perils.
    gul_inputs_df['source_item_id'] = np.zeros(len(gul_inputs_df), dtype='int32')
    for source_cov_type, dependent_cov_type in (coverage_dependency_settings or []):
        # A keys file may hold several rows for one (loc_id, peril_id, coverage_type_id), sharing
        # an item_id; the drop_duplicates at the end of this function keeps the first. Resolve
        # against that same view, or a duplicated source fans the merge out and breaks the
        # positional assignment below.
        source_items = (
            gul_inputs_df.loc[gul_inputs_df['coverage_type_id'] == source_cov_type,
                              ['loc_id', 'building_id', 'peril_id', 'item_id', 'areaperil_id']]
            .drop_duplicates(subset='item_id')
            .rename(columns={'item_id': '_src_item_id', 'areaperil_id': '_src_areaperil_id'})
        )
        dep_mask = gul_inputs_df['coverage_type_id'] == dependent_cov_type
        if source_items.empty or not dep_mask.any():
            continue
        # left merge preserves the order of the dependent rows, so the result aligns
        # positionally with gul_inputs_df.loc[dep_mask]
        merged = gul_inputs_df.loc[dep_mask, ['loc_id', 'building_id', 'peril_id', 'areaperil_id']].merge(
            source_items, on=['loc_id', 'building_id', 'peril_id'], how='left')
        # A source in another cell cannot drive this dependent, so leave it unpaired. Only the
        # model's static data says if the vulnerability is conditional, so gulmc decides.
        mismatch = merged['_src_item_id'].notna() & (merged['_src_areaperil_id'] != merged['areaperil_id'])
        if mismatch.any():
            bad = (merged.loc[mismatch, ['loc_id', 'peril_id', 'areaperil_id', '_src_areaperil_id']]
                   .drop_duplicates().head(5))
            detail = "; ".join(
                f"loc_id {int(loc)} peril {peril}: dependent areaperil {int(dep_ap)} "
                f"vs source areaperil {int(src_ap)}"
                for loc, peril, dep_ap, src_ap in zip(
                    bad['loc_id'], bad['peril_id'], bad['areaperil_id'], bad['_src_areaperil_id']))
            merged.loc[mismatch, '_src_item_id'] = np.nan
            # info, not a warning: this mix is a supported configuration and gulmc refuses the
            # one broken combination, so nothing silent rests on it. See the explanation page.
            logger.info(
                "coverage dependency: coverage type %d is configured to depend on coverage type %d; "
                "the key server returned them at different areaperils for %d item(s), which are "
                "therefore computed independently (%s)",
                dependent_cov_type, source_cov_type, int(mismatch.sum()), detail)
        gul_inputs_df.loc[dep_mask, 'source_item_id'] = merged['_src_item_id'].fillna(0).to_numpy().astype('int32')

    validate_single_source_per_coverage(gul_inputs_df)
    validate_source_and_dependent_building_counts(gul_inputs_df)

    # group_id and hazard_group_id: Correlation groups for damage/hazard sampling
    # If the group id is set according to the correlation group field then map this field
    # directly, otherwise create an index of the group id fields

    # keep group_id consistance by lower casing column names and sorting
    damage_group_id_cols_map = {c: c.lower() for c in sorted(damage_group_id_cols)}        # mapping from PascalCase -> 'lower_case'
    hazard_group_id_cols_map = {c: c.lower() for c in sorted(hazard_group_id_cols)}        # mapping from PascalCase -> 'lower_case'

    if correlation_check is True:
        gul_inputs_df['group_id'] = gul_inputs_df[correlation_group_id]

    if correlations:
        # do merge with peril correlation df
        gul_inputs_df = gul_inputs_df.merge(peril_correlation_group_df, left_on='peril_id', right_on='id').reset_index()
    else:
        gul_inputs_df[["peril_correlation_group", "damage_correlation_value", "hazard_correlation_value"]] = 0
    gul_inputs_df["group_id"] = (
        pd.util.hash_pandas_object(
            gul_inputs_df.rename(columns=damage_group_id_cols_map)[sorted(list(damage_group_id_cols_map.values()))], index=False).to_numpy() >> 33
    ).astype('uint32')

    gul_inputs_df["hazard_group_id"] = (
        pd.util.hash_pandas_object(
            gul_inputs_df.rename(columns=hazard_group_id_cols_map)[sorted(list(hazard_group_id_cols_map.values()))], index=False).to_numpy() >> 33
    ).astype('uint32')

    # =========================================================================
    # FINALIZE: Select required columns and return
    # =========================================================================
    keyscols = ['peril_id', 'coverage_type_id', 'tiv', 'areaperil_id', 'vulnerability_id']
    additionalcols = ['amplification_id', 'section_id', 'intensity_adjustment', 'return_period']
    for col in additionalcols:
        if col in gul_inputs_df.columns:
            keyscols += [col]
    usecols = (
        ['loc_id', portfolio_num, acc_num, loc_num] +
        ([SOURCE_IDX['loc']] if SOURCE_IDX['loc'] in gul_inputs_df else []) +
        keyscols +
        (['model_data'] if 'model_data' in gul_inputs_df else []) +
        # disagg_id is needed for fm_summary_map
        ['group_id', 'coverage_id', 'item_id', 'status', 'building_id', 'NumberOfBuildings', 'IsAggregate', 'LocPeril'] +
        (['number_of_buildings'] if 'number_of_buildings' in gul_inputs_df else []) +
        (['keep_buildings_separate'] if 'keep_buildings_separate' in gul_inputs_df else []) +
        ['n_building'] +
        tiv_cols +
        ["peril_correlation_group", "damage_correlation_value", 'hazard_group_id', "hazard_correlation_value",
         "source_item_id"]
    )

    usecols = [col for col in usecols if col in gul_inputs_df]

    gul_inputs_df = (
        merge_item_key_rows(gul_inputs_df[usecols])
        .sort_values("item_id", kind='stable')
        .reset_index()
    )

    return gul_inputs_df


@oasis_log
def write_file(gul_inputs_df, file_path, file_dtype, chunksize=100000):
    try:
        gul_inputs_df[file_dtype.keys()].astype(file_dtype).drop_duplicates().to_csv(
            path_or_buf=file_path,
            encoding='utf-8',
            mode=('w' if os.path.exists(file_path) else 'a'),
            chunksize=chunksize,
            index=False
        )
    except (IOError, OSError) as e:
        raise OasisException(f"Exception raised while writing {file_path} {file_dtype}", e)

    return file_path


def build_correlations_frame(gul_inputs_df):
    """Select the correlations columns.

    The building count used to ride here as a signed ``packed_buildings`` field. It lives on
    coverages.bin now -- buildings belong to the LOCATION, so the coverage is where the value is
    actually true, and it keeps the count out of a table that is otherwise about correlation.

    Args:
        gul_inputs_df (pd.DataFrame): the GUL inputs frame.

    Returns:
        pd.DataFrame: the correlations columns.
    """
    return gul_inputs_df[list(correlations_headers)].copy()


@oasis_log
def write_gul_input_files(
    gul_inputs_df,
    target_dir,
    correlations_df,
    output_dir,
    oasis_files_prefixes=OASIS_FILES_PREFIXES['gul'],
    chunksize=(2 * 10 ** 5),
    intermediary_csv=False,
):
    """Write standard Oasis GUL input files to a target directory.

    Writes binary files (items.bin, coverages.bin) directly from a pre-generated
    dataframe of GUL input items. Optional files (complex_items.bin,
    amplifications.bin) are written when the corresponding columns are present.
    Files that have no binary consumer (sections.csv, item_adjustments.csv) are
    always written as CSV.

    Args:
        gul_inputs_df (pd.DataFrame): GUL inputs dataframe.
        target_dir (str): Target directory in which to write the files.
        correlations_df (pd.DataFrame): Correlations dataframe. If None, an
            empty dataframe with correlations_headers columns is used.
        output_dir (str): Output directory for correlations files.
        oasis_files_prefixes (dict): Oasis GUL input file name prefixes.
            Defaults to OASIS_FILES_PREFIXES['gul'].
        chunksize (int): Chunk size for writing CSV files.
            Defaults to 200000.
        intermediary_csv (bool): If True, also write CSV files alongside
            binary for debugging. Defaults to False.

    Returns:
        dict: Mapping of file names to their written file paths.
    """
    # Clean the target directory path
    target_dir = as_path(target_dir, 'Target IL input files directory', is_dir=True, preexists=False)

    # write the correlations to a binary file
    if correlations_df is None:
        correlations_df = pd.DataFrame(columns=correlations_headers)
    df_to_ndarray(correlations_df, correlations_dtype).tofile(f"{output_dir}/correlations.bin")
    if intermediary_csv:
        correlations_df.to_csv(f"{output_dir}/correlations.csv", index=False)

    # Set chunk size for writing the CSV files - default is the minimum of 100K
    # or the GUL inputs frame size
    chunksize = chunksize or min(chunksize, len(gul_inputs_df))

    # A dict of GUL input file names and file paths
    gul_input_files = {}

    # Write the gul_inputs_df files serially
    for fm_name, file_name in oasis_files_prefixes.items():
        file_write_info = files_write_info[fm_name]

        if not file_write_info.get("required_col", set()).issubset(gul_inputs_df.columns):
            continue

        data = file_write_info.get('prepare_data',
                                   lambda x: x[list(file_write_info['csv_dtype'].keys())]  # default
                                   )(gul_inputs_df).drop_duplicates()

        if "bin_dtype" in file_write_info:
            file_path = os.path.join(target_dir, f"{file_name}.bin")
            gul_input_files[fm_name] = file_path
            oasis_log(file_write_info.get("write_bin", default_write_gul_bin))(data, file_path, file_write_info['bin_dtype'])
            if intermediary_csv:
                file_path = os.path.join(target_dir, f"{file_name}.csv")
                write_file(data, file_path, file_write_info['csv_dtype'], chunksize=chunksize)
        else:
            file_path = os.path.join(target_dir, f"{file_name}.csv")
            gul_input_files[fm_name] = file_path
            write_file(data, file_path, file_write_info['csv_dtype'], chunksize=chunksize)

    buildings_path = write_coverage_buildings(gul_inputs_df, target_dir, intermediary_csv, chunksize)
    if buildings_path is not None:
        gul_input_files[COVERAGE_BUILDINGS_FILE] = buildings_path

    return gul_input_files
