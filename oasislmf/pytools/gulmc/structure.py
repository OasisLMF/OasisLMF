"""Pre-compute and persist gulmc read-only data structures.

Follows the same pattern as ``oasislmf.pytools.fm.financial_structure``:
  - ``create_gulmc_structure`` builds all read-only numpy arrays once and
    saves them as ``.npy`` files.
  - ``load_gulmc_structure`` memory-maps them via ``np.load(mmap_mode='r')``,
    allowing multiple gulmc processes to share physical memory pages through
    the OS page cache.
"""
import ctypes
import gc
import hashlib
import logging
import os
import shutil
import sys

import numpy as np
import numpy.lib.recfunctions as rfn
import numba as nb
import pandas as pd
import pyarrow as pa
from oasis_data_manager.filestore.config import get_storage_from_config_path
from oasislmf.pytools.common.data import (building_count_dtype, index_sorted, isin_sorted, load_as_ndarray, oasis_int, oasis_float, unique_sorted)
from oasislmf.utils.exceptions import OasisException
from oasislmf.pytools.common.id_index import build as id_index_build
from oasislmf.pytools.common.blended_areaperil import build_blended_areaperils, read_blended_areaperil
from oasislmf.pytools.common.damage_cdf import build_cdf_table, check_zero_loss_bin
from oasislmf.pytools.common.input_files import KEYS_DTYPE, filter_area_peril_id, read_coverages, read_correlations
from oasislmf.pytools.gul.structure import coverage_building_counts
from oasislmf.pytools.getmodel.footprint import Footprint, FootprintParquetDynamic
from oasislmf.pytools.getmodel.manager import (
    get_damage_bins, get_vulns, get_intensity_bin_dict, read_conditional_vulnerability,
)
from oasislmf.pytools.gul.random import (
    compute_norm_cdf_lookup, compute_norm_inv_cdf_lookup,
    x_min, x_max, norm_inv_N, cdf_min, cdf_max, inv_factor, norm_factor,
)
from oasislmf.pytools.gulmc.aggregate import (
    get_vuln_rngadj,
    process_aggregate_vulnerability, process_vulnerability_weights,
    read_aggregate_vulnerability, read_vulnerability_weights,
)
from oasislmf.pytools.gulmc.common import (
    NormInversionParameters, coverage_type,
)
from oasislmf.pytools.gulmc.items import (
    read_items, build_item_mixed_cdf_groups, build_mixed_cdf_group_areaperils, build_item_placements, empty_placements,
    check_one_placement_scheme_per_location, build_areaperil_placements, generate_item_map,
    build_vuln_member_blocks, get_dynamic_footprint_adjustments, get_peril_id, item_is_aggregate_vuln, item_is_computed,
)
from oasislmf.utils.path import setcwd

logger = logging.getLogger(__name__)

STRUCTURE_DIR = 'gulmc_structure'
# the dynamic footprint's hazard, saved once for every gulmc process to memory-map
DYNAMIC_FOOTPRINT_DIR = 'dynamic_footprint'

# (variable_name, filename) pairs for all arrays that are saved/loaded.
# number of scalars load_gulmc_structure reads out of metadata.npy
N_METADATA_FIELDS = 3
# metadata value for "no placements were drawn": the model has no blended areaperil of more than one
# placement, so the structure is valid for any sample size
NO_PLACEMENT_SAMPLE_SIZE = -1

ARRAY_FILES = [
    'items',
    'coverages',
    'item_map_ja_areaperil_ids',
    'item_map_ja_offsets',
    'item_map_ja_mixed_cdf_group_idxs',
    'item_map_ja_mixed_cdf_group_areaperil_idxs',
    'item_map_ja_id_ind',
    'item_mixed_cdf_groups',
    'mixed_cdf_group_items_ja_offsets',
    'mixed_cdf_group_items_ja_item_idxs',
    'mixed_cdf_group_areaperil_ja_offsets',
    'mixed_cdf_group_is_direct',
    'item_map_ja_cell_leads',
    'mixed_cdf_group_areaperil_ja_member_blocks',
    'mixed_cdf_group_areaperil_ja_areaperil_idxs',
    'blended_areaperil_ja_offsets',
    'blended_areaperil_ja_probabilities',
    'blended_areaperil_placement_ja_offsets',
    'blended_areaperil_placement_ja_cum_weights',
    'blended_areaperil_placement_ja_areaperil_j',
    'blended_areaperil_ja_placement_offsets',
    'blended_areaperil_ja_placements',
    'placement_item_ind',
    'placement_item_locations',
    'placement_item_code_starts',
    'placement_location_ja_offsets',
    'placement_location_ja_placements',
    'placement_location_ja_code_offsets',
    'placement_location_ja_codes',
    'vuln_member_ja_offsets',
    'vuln_member_ja_rows',
    'vuln_member_ja_weights',
    'damage_bins',
    'vuln_adj',
    'vuln_cdf',
    'vuln_cdf_lengths',
    'cond_cdf',
    'cond_cdf_lengths',
    'vuln_idx_to_cond_idx',
    'unique_peril_correlation_groups',
    'norm_inv_cdf',
    'norm_cdf',
    'norm_inv_parameters',
    'intensity_bin_peril_ids',
    'intensity_bins',
    'coverage_source_id',
    'coverage_dependents_ja_offsets',
    'coverage_dependents_ja_data',
    'source_item_idx',
]


def _validate_acyclic_coverage_dependency(coverage_source_id):
    """Ensure the coverage dependency graph is acyclic.

    Each coverage has a single parent (``coverage_source_id``), so a cycle is a coverage
    reachable from itself by following parents. Only dependent coverages (source > 0) can
    take part in a cycle, so we walk up from each of those.

    Args:
        coverage_source_id (np.ndarray): parent coverage_id per coverage_id (0 = root).

    Raises:
        OasisException: if a cyclic dependency is configured.
    """
    # 0 = unvisited, 1 = on the current path, 2 = known acyclic
    state = np.zeros(len(coverage_source_id), dtype=np.int8)
    for start in np.nonzero(coverage_source_id > 0)[0]:
        if state[start] == 2:
            continue
        path = []
        node = int(start)
        while node != 0 and state[node] == 0:
            state[node] = 1
            path.append(node)
            node = int(coverage_source_id[node])
        if node != 0 and state[node] == 1:
            raise OasisException(
                f"Cyclic coverage dependency detected involving coverage_id {node}; "
                "coverage_dependency_settings must form a directed acyclic graph."
            )
        for nd in path:
            state[nd] = 2


def build_coverage_dependency_forest(items, n_coverages):
    """Build the coverage dependency forest from the per-item ``source_item_id`` links.

    Produces ``coverage_source_id`` (indexed by coverage_id, 0 = independent/root) and the
    parent -> dependents jagged array (``coverage_dependents_ja_offsets`` /
    ``coverage_dependents_ja_data``) used by the gulmc DFS push, plus ``source_item_idx``: the
    index into ``items`` of each item's source item, or -1 when it has none. The input
    preparation guarantees every item of a dependent coverage links to an item of the same
    source coverage, so the coverage-level forest is a scatter of the resolved coverages.

    Args:
        items (np.ndarray): items table containing 'coverage_id' and 'source_coverage_id'.
        n_coverages (int): number of coverage slots (coverages.shape[0] == max coverage_id + 1).

    Returns:
        tuple(np.ndarray, np.ndarray, np.ndarray, np.ndarray):
        coverage_source_id (len n_coverages),
        coverage_dependents_ja_offsets (len n_coverages + 1),
        coverage_dependents_ja_data (len = number of dependent coverages),
        source_item_idx (len items, -1 where the item has no source).

    Raises:
        OasisException: if a source_item_id does not exist, or resolves to a coverage that is out
          of range, self-referencing or cyclic. These are raised rather than asserted so the
          checks survive ``python -O``, where a bad id would otherwise reach the njit
          ``compute_max_dependency_depth`` and index out of bounds with no boundscheck.
    """
    # resolve each source_item_id to its position in the items table
    source_item_idx = np.full(items.shape[0], -1, dtype=np.int64)
    linked = np.nonzero(items['source_item_id'] > 0)[0]
    if linked.size > 0:
        order = np.argsort(items['item_id'], kind='stable')
        sorted_ids = items['item_id'][order]
        pos = index_sorted(items['source_item_id'][linked], sorted_ids)
        missing = pos < 0
        if missing.any():
            raise OasisException(
                f"coverage dependency: source_item_id(s) "
                f"{np.unique(items['source_item_id'][linked][missing]).tolist()} do not exist in the "
                "items table; malformed correlations input."
            )
        source_item_idx[linked] = order[pos]

        # A linked pair must share an areaperil. The kernel's per-event position map and its
        # depth-indexed source stacks are reused without clearing, which is sound only because the
        # two items are present or absent together; violated, losses become event-order dependent.
        cross_cell = np.nonzero(items['areaperil_id'][linked]
                                != items['areaperil_id'][source_item_idx[linked]])[0]
        if cross_cell.size > 0:
            bad_items = items['item_id'][linked][cross_cell]
            raise OasisException(
                f"coverage dependency: item(s) {bad_items[:10].tolist()} are linked to a source item "
                "at a different areaperil; a dependent item must share its source item's areaperil, "
                "because its damage is driven by damage in that cell. Malformed correlations input."
            )

    # coverage ids are unsigned; reuse the input dtype so the forest matches the items table
    id_dtype = items['coverage_id'].dtype
    coverage_source_id = np.zeros(n_coverages, dtype=id_dtype)
    dependent_coverages = items['coverage_id'][linked]
    source_coverages = items['coverage_id'][source_item_idx[linked]]
    if linked.size > 0:
        # The forest is coverage-level, so one coverage's items must resolve to a single source
        # coverage; the scatter below would otherwise silently keep the last write.
        pairs = np.unique(np.stack([dependent_coverages, source_coverages], axis=1), axis=0)
        dependent_ids, n_sources = np.unique(pairs[:, 0], return_counts=True)
        ambiguous = dependent_ids[n_sources > 1]
        if ambiguous.size > 0:
            raise OasisException(
                f"coverage dependency: coverage_id(s) {ambiguous[:10].tolist()} have items linked to "
                "items of more than one source coverage; a dependent coverage must have a single "
                "source. Malformed correlations input."
            )
    coverage_source_id[dependent_coverages] = source_coverages

    # A source outside the coverage range, or a coverage referencing itself, can only come from
    # malformed/stale input. Fail loudly rather than silently demote the dependent to independent,
    # which would change losses with no signal. (source == 0 means independent, excluded here.)
    out_of_range = np.nonzero(coverage_source_id >= n_coverages)[0]
    if out_of_range.size > 0:
        raise OasisException(
            f"coverage dependency: source_coverage_id out of range for coverage_id(s) "
            f"{out_of_range.tolist()} (n_coverages={n_coverages}); malformed correlations input."
        )
    self_ref = np.nonzero((coverage_source_id == np.arange(n_coverages)) & (coverage_source_id != 0))[0]
    if self_ref.size > 0:
        raise OasisException(
            f"coverage dependency: coverage_id(s) {self_ref.tolist()} reference themselves as their "
            "own source; a coverage cannot depend on itself."
        )

    _validate_acyclic_coverage_dependency(coverage_source_id)

    # invert to a parent -> dependents jagged array: dependents grouped by ascending parent
    coverage_dependents_ja_data = np.nonzero(coverage_source_id > 0)[0].astype(id_dtype)
    parents = coverage_source_id[coverage_dependents_ja_data]
    order = np.argsort(parents, kind='stable')
    coverage_dependents_ja_data = coverage_dependents_ja_data[order]
    coverage_dependents_ja_offsets = np.zeros(n_coverages + 1, dtype=oasis_int)
    coverage_dependents_ja_offsets[1:] = np.cumsum(np.bincount(parents, minlength=n_coverages))

    return coverage_source_id, coverage_dependents_ja_offsets, coverage_dependents_ja_data, source_item_idx


def get_conditional_vulns(storage, damage_bins, ignore_file_type=set()):
    """Load the conditional (dependent) vulnerability transition matrices.

    A conditional vulnerability is a damage-transition matrix ``P(dependent damage bin | source
    damage bin)``: it drives a dependent coverage from its source coverage's sampled damage bin
    instead of from the footprint hazard. It is a distinct model input from ``vulnerability`` and
    is correctly sized ``num_damage_bins x num_damage_bins`` (independent of the footprint's
    intensity resolution). Its columns are ``vulnerability_id, source_damage_bin, damage_bin,
    probability``, and its binary layout is interchangeable with a flat vulnerability file (a
    4-byte int32 header, then one record per row), so the ``csvtobin`` / ``bintocsv``
    tools handle it as the ``conditionalvulnerability`` file type. The file is optional; when absent, no coverage may be
    a (conditional) dependent.

    Completeness is not required: a source damage bin the source can never reach may be left with
    no rows. Such a column is filled here with a point mass on the first damage bin — the
    damage_bin_dict's no-damage bin — so it samples as "this source damage => no dependent damage".
    That requires the first damage bin to be a zero-damage point bin, which is checked; leaving it
    as an all-zero column instead would make the sampled loss undefined (an all-zero column
    collapses to a single-element, zero-height cdf, and interpolating within a bin of zero
    probability height divides by zero).

    Args:
        storage (BaseStorage): storage connector for the model static data.
        damage_bins (np.ndarray): the damage_bin_dict (bin_from / bin_to / interpolation).
        ignore_file_type (set[str]): file extensions to ignore.

    Returns:
        tuple(np.ndarray, np.ndarray):
        conditional_vuln_array of shape ``(n_cond, num_damage_bins, num_damage_bins)`` indexed
        ``[cond_idx, dependent_damage_bin - 1, source_damage_bin - 1]``, and cond_vuln_ids
        (the vulnerability ids, ascending, aligned with cond_idx). Both empty when no file exists.

    Raises:
        OasisException: if a bin id is out of range (1..num_damage_bins), or if a source damage bin
          is left undefined while the first damage bin is not a zero-damage point bin.
    """
    num_damage_bins = damage_bins.shape[0]
    recs = read_conditional_vulnerability(storage, ignore_file_type)

    if recs is None or recs.shape[0] == 0:
        return (np.zeros((0, num_damage_bins, num_damage_bins), dtype=oasis_float),
                np.zeros(0, dtype=np.int32))

    source_bin = recs['source_damage_bin']
    damage_bin = recs['damage_bin']
    if source_bin.min() < 1 or source_bin.max() > num_damage_bins \
            or damage_bin.min() < 1 or damage_bin.max() > num_damage_bins:
        raise OasisException(
            f"conditional_vulnerability bins must be in 1..{num_damage_bins}: source damage bin "
            f"range [{int(source_bin.min())}, {int(source_bin.max())}], damage bin "
            f"range [{int(damage_bin.min())}, {int(damage_bin.max())}]."
        )

    cond_vuln_ids = unique_sorted(recs['vulnerability_id'])
    conditional_vuln_array = np.zeros((cond_vuln_ids.shape[0], num_damage_bins, num_damage_bins), dtype=oasis_float)
    # cond_vuln_ids is ascending (np.unique), so searchsorted gives each record's row
    conditional_vuln_array[np.searchsorted(cond_vuln_ids, recs['vulnerability_id']),
                           recs['damage_bin'] - 1,
                           recs['source_damage_bin'] - 1] = recs['probability']

    # An undefined source damage bin means "no dependent damage": make it a point mass on the
    # no-damage bin, since an all-zero column has no sampleable distribution at all.
    column_total = conditional_vuln_array.sum(axis=1)
    undefined = column_total == 0
    if undefined.any():
        if not (damage_bins[0]['bin_from'] == 0. and damage_bins[0]['bin_to'] == 0.):
            cond_i, source_bin_i = np.nonzero(undefined)
            raise OasisException(
                f"conditional_vulnerability leaves source damage bin(s) {(source_bin_i + 1).tolist()} "
                f"(conditional vulnerability index/indices {cond_i.tolist()}) undefined, which means "
                "'no dependent damage'. That requires damage bin 1 of the damage_bin_dict to be a "
                f"zero-damage bin, but it is [{damage_bins[0]['bin_from']}, {damage_bins[0]['bin_to']}]. "
                "Define the missing source damage bin columns explicitly."
            )
        conditional_vuln_array[:, 0, :][undefined] = 1.

    # Column sums and duplicate rows are checked by the csv -> bin converter, not here.

    return conditional_vuln_array, cond_vuln_ids.astype(np.int32)


def align_conditional_damage_axis(conditional_vuln_array, Ndamage_bins_max):
    """Align a conditional vulnerability matrix's dependent-damage axis to the vuln array's.

    ``get_conditional_vulns`` sizes both axes from the damage_bin_dict, but a conditional cdf shares
    the damage axis of the vulnerability cdfs (``build_cdf_table``), whose width is
    ``Ndamage_bins_max == vuln_array.shape[1]``. That comes from the vulnerability file (parquet
    metadata, the ``vulnerability.bin`` header, or ``max(damage_bin_id)`` for csv) and is not
    guaranteed to equal the damage_bin_dict size — a vulnerability file whose top damage bin is
    unused makes it smaller. Drop the unreachable tail of the dependent-damage axis so the two
    tables share one damage axis, and refuse the run outright in the opposite case, where a
    source's sampled damage bin could fall outside the conditional matrix's source axis.

    Args:
        conditional_vuln_array (np.ndarray): shape ``(n_cond, num_damage_bins, num_source_bins)``
          as returned by ``get_conditional_vulns``.
        Ndamage_bins_max (int): the vulnerability array's damage bin count (``vuln_array.shape[1]``).

    Returns:
        np.ndarray: shape ``(n_cond, Ndamage_bins_max, num_source_bins)``.

    Raises:
        OasisException: if a dependent damage bin beyond ``Ndamage_bins_max`` carries probability
          (the conditional file reaches a damage bin the vulnerability array cannot represent), or
          if ``Ndamage_bins_max`` exceeds the damage_bin_dict size.
    """
    num_damage_bins = conditional_vuln_array.shape[1]
    if conditional_vuln_array.shape[0] == 0 or num_damage_bins == Ndamage_bins_max:
        return conditional_vuln_array

    if num_damage_bins > Ndamage_bins_max:
        dropped = np.nonzero(conditional_vuln_array[:, Ndamage_bins_max:, :].any(axis=(1, 2)))[0]
        if dropped.size > 0:
            raise OasisException(
                f"conditional_vulnerability assigns probability to damage bin(s) above "
                f"{Ndamage_bins_max}, the number of damage bins in the vulnerability data "
                f"(conditional vulnerability index/indices {dropped.tolist()}); the dependent "
                "damage bins must be representable in the same damage bin space as vulnerability."
            )
        return conditional_vuln_array[:, :Ndamage_bins_max, :].copy()

    # More vulnerability damage bins than the damage_bin_dict: a source could sample a bin with no
    # column here, and padding would silently drive the dependent from an out-of-range bin.
    raise OasisException(
        f"coverage dependency: the vulnerability data declares {Ndamage_bins_max} damage bins but "
        f"the damage_bin_dict has {num_damage_bins}; a source coverage's sampled damage bin would "
        "fall outside the conditional_vulnerability source axis. The two must agree."
    )


@nb.njit(cache=True)
def _fill_group_areaperil_areaperil_idxs(item_map_ja_offsets, item_map_ja_mixed_cdf_group_areaperil_idxs, out):
    """Write into ``out``, at each item map entry's group areaperil, the index of the entry's areaperil.

    The loop over the offsets replaces a ``np.repeat`` of the areaperil indices, a temporary as long
    as the group areaperils (about 450 MB for JBA India flood).
    """
    for areaperil_idx in range(item_map_ja_offsets.shape[0] - 1):
        for entry in range(item_map_ja_offsets[areaperil_idx], item_map_ja_offsets[areaperil_idx + 1]):
            out[item_map_ja_mixed_cdf_group_areaperil_idxs[entry]] = areaperil_idx


def build_vuln_idx_to_cond_idx(items, item_is_aggregate, cond_vuln_ids, n_vulns):
    """Map each vulnerability's dense index to its conditional (damage-transition) matrix row.

    ``conditional_vuln_array`` is compact (one row per conditional vulnerability), while the kernel
    reaches it through an item's ``vulnerability_idx`` — the dense index assigned by
    ``generate_item_map``. This inverts the two: dense vuln index -> conditional row, or -1 for a
    normal hazard-indexed vulnerability.

    Only non-aggregate items carry a ``vulnerability_idx`` (``generate_item_map`` assigns it in the
    non-aggregate branch only, and records an aggregate block per item areaperil instead), so
    aggregate items are excluded: an aggregate vulnerability id that happens to collide with a
    conditional one must not scatter through an index that was never assigned. A dependent coverage
    may not use an aggregate vulnerability anyway — ``validate_coverage_dependency`` rejects that.

    Args:
        items (np.ndarray): items table with 'vulnerability_id' and 'vulnerability_idx'.
        item_is_aggregate (np.ndarray[bool]): per item, whether its vulnerability is aggregate.
        cond_vuln_ids (np.ndarray): conditional vulnerability ids, ascending (from ``np.unique``).
        n_vulns (int): number of dense vulnerability indices (``vuln_array.shape[0]``).

    Returns:
        np.ndarray[int64]: length ``n_vulns``, conditional row per dense vuln index, else -1. The
          signed dtype keeps the -1 sentinel usable under an unsigned ``oasis_int`` override.
    """
    vuln_idx_to_cond_idx = np.full(n_vulns, -1, dtype=np.int64)
    if cond_vuln_ids.shape[0] == 0:
        return vuln_idx_to_cond_idx

    cond_idx = index_sorted(items['vulnerability_id'], cond_vuln_ids)
    present = (cond_idx >= 0) & ~item_is_aggregate
    vuln_idx_to_cond_idx[items['vulnerability_idx'][present]] = cond_idx[present]
    return vuln_idx_to_cond_idx


def item_location_placement_keys(input_path, items):
    """Per item, its location's placement key and its building_id, from gul_summary_map.

    The key is a 64-bit hash of the location's OED identifiers (PortNumber, AccNumber, LocNumber),
    not of the generated loc_id, so a building keeps its placements when the portfolio is reordered
    or split. It carries no event, because a building does not move between events.

    Args:
        input_path (str): the run's input directory.
        items (np.ndarray): items table with 'item_id'.

    Returns:
        tuple(np.ndarray[uint64], np.ndarray[int64]): key and building_id per item.
    """
    columns = ['item_id', 'PortNumber', 'AccNumber', 'LocNumber', 'building_id']
    parquet_path = os.path.join(input_path, 'gul_summary_map.parquet')
    if os.path.exists(parquet_path):
        summary_map = pd.read_parquet(parquet_path, columns=columns)
    else:
        # as text, as parquet holds them: inferred types would turn LocNumber '001' into 1, the same
        # as LocNumber '1', and a csv run would draw other placements than a parquet one
        summary_map = pd.read_csv(os.path.join(input_path, 'gul_summary_map.csv'), usecols=columns,
                                  dtype={'PortNumber': str, 'AccNumber': str, 'LocNumber': str})
    summary_map = summary_map.drop_duplicates('item_id').set_index('item_id')
    missing = ~isin_sorted(items['item_id'], summary_map.index.to_numpy())
    if missing.any():
        raise OasisException(
            f"blended areaperils: item_id {items['item_id'][missing][:5].tolist()} missing from gul_summary_map, "
            f"which gives each item's location for its placement draw")
    rows = summary_map.loc[items['item_id']]
    locations = (rows['PortNumber'].astype(str) + '\x1f' + rows['AccNumber'].astype(str) + '\x1f'
                 + rows['LocNumber'].astype(str)).to_numpy()
    unique_locations, location_idx = np.unique(locations, return_inverse=True)
    keys = np.array([int.from_bytes(hashlib.blake2b(f'placement\x1f{loc}'.encode(), digest_size=8).digest(), 'little')
                     for loc in unique_locations], dtype=np.uint64)
    return keys[location_idx], rows['building_id'].to_numpy(dtype=np.int64)


def build_placements(input_path, items, blended_areaperil_placement_ja_offsets, blended_areaperil_placement_ja_cum_weights,
                     blended_areaperil_placement_schemes, sample_size, codes_path=None):
    """Draw the placements, when the model has a blended areaperil of more than one placement.

    ``codes_path`` is passed to ``build_item_placements``, to write the largest array straight into its file.
    ``blended_areaperil_placement_schemes`` None skips the one-scheme-per-location check, for a structure
    that passed it when it was built.

    Returns:
        dict: the placement arrays of ``build_item_placements`` by name, with
        ``placement_item_idxs`` replaced by ``placement_item_ind``, an id_index from item_idx to
        its rank among the items that read a placement; and ``placement_sample_size``, the sample
        size they were drawn for, or ``NO_PLACEMENT_SAMPLE_SIZE`` when no item needs one. A
        portfolio without blending gets empty arrays: its items never look a placement up.
    """
    if np.diff(blended_areaperil_placement_ja_offsets).max(initial=1) <= 1:
        placements = empty_placements()
        placement_sample_size = NO_PLACEMENT_SAMPLE_SIZE
    elif sample_size is None:
        raise OasisException("blended areaperils: the sample size is needed to draw placements when the gulmc structure is built")
    else:
        item_location_keys, item_building_ids = item_location_placement_keys(input_path, items)
        if blended_areaperil_placement_schemes is not None:
            check_one_placement_scheme_per_location(items, item_location_keys, blended_areaperil_placement_ja_offsets,
                                                    blended_areaperil_placement_schemes)
        if sample_size == 0:  # no sample to place: the mean loss is the placements' weighted mixture
            placements = empty_placements()
            placement_sample_size = 0
        else:
            placements = build_item_placements(
                items, item_location_keys, item_building_ids,
                blended_areaperil_placement_ja_offsets, blended_areaperil_placement_ja_cum_weights,
                sample_size, codes_path=codes_path)
            placement_sample_size = int(sample_size)
    placements['placement_item_ind'] = id_index_build(placements.pop('placement_item_idxs'))
    placements['placement_sample_size'] = placement_sample_size
    return placements


def _structure_path(run_dir):
    return os.path.join(run_dir, 'input', STRUCTURE_DIR)


def gulmc_structure_exists(run_dir):
    """Check whether a usable pre-computed gulmc structure cache is present.

    Built once per run and memory-mapped by every parallel gulmc process, so it is always written
    and read by the same version. What can happen is a partially written cache, if the build was
    interrupted; the caller falls back to building the structures itself, so anything unreadable
    counts as absent and is rebuilt.

    The metadata width is checked because it is read positionally: a short one would be an
    IndexError at load rather than a fallback.

    Args:
        run_dir (str): path to the run directory.

    Returns:
        bool: True when a usable cache is present.
    """
    metadata_path = os.path.join(_structure_path(run_dir), 'metadata.npy')
    if not os.path.isfile(metadata_path):
        return False
    try:
        structure_path = _structure_path(run_dir)
        if np.load(metadata_path).shape[0] != N_METADATA_FIELDS or not all(
                os.path.isfile(os.path.join(structure_path, f'{name}.npy')) for name in ARRAY_FILES):
            logger.info('pre-computed gulmc structures are incomplete or from another version: rebuilding')
            return False
    except Exception:
        logger.info('pre-computed gulmc structures are unreadable: rebuilding')
        return False
    return True


def dynamic_footprint_path(run_dir):
    return os.path.join(_structure_path(run_dir), DYNAMIC_FOOTPRINT_DIR)


def footprint_is_dynamic(model_storage, ignore_file_type, requested=False):
    """Whether the model's footprint is dynamic: the format the footprint reader finds in the model data.

    ``requested`` is the deprecated ``dynamic_footprint`` option, which decides nothing: it is only
    warned about when set on a model whose footprint is not dynamic.
    """
    dynamic = Footprint.get_footprint_class(model_storage, set(ignore_file_type)) is FootprintParquetDynamic
    if requested and not dynamic:
        logger.warning("dynamic_footprint is set but the model's footprint is not dynamic: the option is deprecated "
                       "and ignored, the footprint format decides")
    return dynamic


def build_structures(run_dir, ignore_file_type, peril_filter, dynamic_footprint, model_df_engine,
                     sample_size=None, structure_path=None):
    """Build all read-only gulmc data structures from input files.

    This extracts the preparation logic from ``manager.run()`` into a
    standalone callable so that it can be invoked once (by
    ``create_gulmc_structure``) rather than repeated in every parallel
    gulmc process.

    Args:
        run_dir (str): path to the run directory.
        ignore_file_type (set[str]): file extensions to ignore when loading.
        peril_filter (list): list of perils to include (empty = all).
        dynamic_footprint (bool): deprecated and ignored, the model data decides (see footprint_is_dynamic).
        model_df_engine (str): engine for loading model dataframes.
        sample_size (int, optional): number of samples. Only needed, and then required, when the
            model has a blended areaperil of more than one placement: placements are drawn here,
            once for the run. Defaults to None.
        structure_path (str, optional): the directory the structures will be saved in, for the
            arrays written there as they are built instead of held in memory (see
            ``create_gulmc_structure``). Defaults to None, everything in memory.

    Returns:
        dict: mapping variable names to numpy arrays / scalars.
    """
    # absolute, so the model storage root resolves the same whatever the working directory: a dynamic
    # footprint is saved and read with the run directory as cwd, where a relative root would point to
    # run_dir/run_dir/static
    run_dir = os.path.abspath(run_dir)
    model_storage = get_storage_from_config_path(
        os.path.join(run_dir, 'model_storage.json'),
        os.path.join(run_dir, 'static'),
    )
    input_path = os.path.join(run_dir, 'input')
    ignore_file_type = set(ignore_file_type)
    dynamic_footprint = footprint_is_dynamic(model_storage, ignore_file_type, dynamic_footprint)

    # --- keys / peril filter ---------------------------------------------------
    if os.path.exists(os.path.join(input_path, 'keys.csv')) or os.path.exists(os.path.join(input_path, 'keys.bin')):
        keys_tb = load_as_ndarray(input_path, 'keys', KEYS_DTYPE)
        if peril_filter:
            valid_areaperil_id = filter_area_peril_id(keys_tb, peril_filter)
            logger.debug(
                f'Peril specific run: ({peril_filter}), {len(valid_areaperil_id)} AreaPerilID included out of {len(keys_tb)}')
        else:
            valid_areaperil_id = unique_sorted(keys_tb['AreaPerilID'])
    else:
        valid_areaperil_id = None

    # --- damage bins -----------------------------------------------------------
    logger.debug('import damage bins')
    damage_bins = get_damage_bins(model_storage, ignore_file_type)

    # --- coverages -------------------------------------------------------------
    logger.debug('import coverages')
    coverages_tiv = read_coverages(input_path, ignore_file_type)
    coverages = np.zeros(coverages_tiv.shape[0] + 1, coverage_type)
    coverages[1:]['tiv'] = coverages_tiv
    n_building_by_coverage = coverage_building_counts(input_path, ignore_file_type, coverages_tiv.shape[0])

    # --- aggregate vulnerability -----------------------------------------------
    logger.debug('import aggregate vulnerability definitions and vulnerability weights')
    aggregate_vulnerability = read_aggregate_vulnerability(model_storage, ignore_file_type)
    aggregate_weights = read_vulnerability_weights(model_storage, ignore_file_type)
    agg_vuln_ids, agg_vuln_id_ja_id_ind, agg_vuln_id_ja_offsets, agg_vuln_id_ja_vuln_ids = \
        process_aggregate_vulnerability(aggregate_vulnerability)

    if aggregate_vulnerability is not None and aggregate_weights is None:
        raise FileNotFoundError(
            f"Vulnerability weights file not found at {model_storage.get_storage_url('', print_safe=True)[1]}"
        )

    # --- items + correlations --------------------------------------------------
    logger.debug('import items and correlations tables')
    correlations_tb = read_correlations(input_path, ignore_file_type)
    items_tb = read_items(input_path, ignore_file_type)
    if len(correlations_tb) != len(items_tb):
        logger.info(
            f"The items table has length {len(items_tb)} while the correlations table has length {len(correlations_tb)}.\n"
            "It is possible that the correlations are not set up properly in the model settings file."
        )

    items = rfn.join_by(
        'item_id', items_tb, correlations_tb,
        jointype='leftouter', usemask=False,
        defaults={'peril_correlation_group': 0,
                  'damage_correlation_value': 0.,
                  'hazard_group_id': 0,
                  'hazard_correlation_value': 0.,
                  'source_item_id': 0}
    )
    if valid_areaperil_id is not None:
        items = items[isin_sorted(items['areaperil_id'], valid_areaperil_id)]
    items = rfn.merge_arrays((items,
                              np.empty(items.shape,
                                       dtype=nb.from_dtype(np.dtype([("vulnerability_idx", oasis_int),
                                                                     ("blended_areaperil_idx", oasis_int),
                                                                     ("packed_buildings", building_count_dtype)])))),
                             flatten=True)
    # building-packing, signed: magnitude is the number of buildings multiplexed into each item's
    # sample dimension, a negative sign marks the ones that must reach the financial module as
    # separate blocks. Carried signed all the way to the compute and unpacked into locals there.
    # 1 == one building per item (legacy / disaggregation). It is a property of the LOCATION, so it
    # arrives on the coverage and every item of a coverage inherits the same value.
    if items.shape[0]:
        cov_i = items['coverage_id'] - 1
        if cov_i.min() < 0 or cov_i.max() >= n_building_by_coverage.shape[0]:
            raise OasisException(
                f"items.bin references coverage_id outside 1..{n_building_by_coverage.shape[0]} "
                f"covered by coverages.bin; the two files must be regenerated together."
            )
        items['packed_buildings'] = n_building_by_coverage[cov_i]
    # generate_item_map only assigns vulnerability_idx for non-aggregate items; initialise it so an
    # aggregate item never carries uninitialised memory into an array index
    items['vulnerability_idx'] = 0

    if dynamic_footprint:
        logger.debug('get dynamic footprint adjustments')
        adjustments_tb = get_dynamic_footprint_adjustments(input_path)
        items = rfn.join_by(
            'item_id', items, adjustments_tb,
            jointype='leftouter', usemask=False,
            defaults={'intensity_adjustment': 0, 'return_period': 0}
        )

    if dynamic_footprint:
        logger.debug('get peril_id')
        item_peril = get_peril_id(input_path)
        items = rfn.join_by(
            'item_id', items, item_peril,
            jointype='leftouter', usemask=False,
            defaults={'peril_id': 0}
        )

    # sequential indices for group_id / hazard_group_id
    unique_group_ids_arr, group_seq_ids = np.unique(items['group_id'], return_inverse=True)
    unique_haz_group_ids_arr, haz_group_seq_ids = np.unique(items['hazard_group_id'], return_inverse=True)
    n_unique_groups = len(unique_group_ids_arr)
    n_unique_haz_groups = len(unique_haz_group_ids_arr)
    items = rfn.merge_arrays((items,
                              np.empty(items.shape,
                                       dtype=nb.from_dtype(np.dtype([("group_seq_id", np.int32),
                                                                     ("hazard_group_seq_id", np.int32)])))),
                             flatten=True)
    items['group_seq_id'] = group_seq_ids
    items['hazard_group_seq_id'] = haz_group_seq_ids

    items.sort(order=['areaperil_id', 'vulnerability_id'])

    # --- blended areaperils and item areaperils -----------------------------------
    # Every item reads its hazard through a blended areaperil: the ids listed in the model's blend
    # table carry their placements, and every other id is the size-1 case (K = 1).
    blend = read_blended_areaperil(model_storage, ignore_file_type, blended_areaperil_ids=items['areaperil_id'])
    (items['blended_areaperil_idx'],
     blended_areaperil_ja_offsets, blended_areaperil_ja_areaperil_ids, blended_areaperil_ja_probabilities,
     blended_areaperil_placement_ja_offsets, blended_areaperil_placement_ja_cum_weights,
     blended_areaperil_placement_ja_areaperil_j, blended_areaperil_placement_schemes) = build_blended_areaperils(
        items, blend)
    # per-areaperil structures are kept per mixed cdf group, not per item: a blended areaperil of K
    # areaperils read by L items of one vulnerability costs K entries, not K * L
    item_mixed_cdf_groups, mixed_cdf_groups, mixed_cdf_group_items_ja_offsets, mixed_cdf_group_items_ja_item_idxs = build_item_mixed_cdf_groups(
        items, dynamic_footprint, blended_areaperil_placement_schemes)
    # a group of an areaperil read directly: its cdf is that areaperil's own, shared with the blends reading it
    mixed_cdf_group_is_direct = blended_areaperil_placement_schemes[mixed_cdf_groups['blended_areaperil_idx']] == -1
    (mixed_cdf_group_areaperil_ja_offsets, entry_areaperil_ids, entry_vuln_ids,
     entry_mixed_cdf_group_idxs, entry_mixed_cdf_group_areaperil_idxs, item_map_ja_cell_leads) = build_mixed_cdf_group_areaperils(
        mixed_cdf_groups, blended_areaperil_ja_offsets, blended_areaperil_ja_areaperil_ids)
    n_mixed_cdf_group_areaperils = int(mixed_cdf_group_areaperil_ja_offsets[-1])
    placements = build_placements(
        input_path, items, blended_areaperil_placement_ja_offsets, blended_areaperil_placement_ja_cum_weights,
        blended_areaperil_placement_schemes, sample_size,
        codes_path=None if structure_path is None else os.path.join(structure_path, 'placement_location_ja_codes.npy'))
    blended_areaperil_ja_placement_offsets, blended_areaperil_ja_placements = build_areaperil_placements(
        blended_areaperil_ja_offsets, blended_areaperil_placement_ja_offsets, blended_areaperil_placement_ja_areaperil_j)
    # an item counts once in its coverage however many areaperils it reads
    coverages['max_items'] += np.bincount(items['coverage_id'], minlength=coverages.shape[0]).astype(coverages.dtype['max_items'])

    # --- item map (areaperil -> group areaperils) ------------------------------
    (item_map_ja_areaperil_ids, item_map_ja_offsets,
     item_map_ja_mixed_cdf_group_idxs, item_map_ja_mixed_cdf_group_areaperil_idxs,
     mixed_cdf_group_areaperil_ja_agg_blocks,
     vuln_map, vuln_map_keys,
     areaperil_agg_vuln_idx_ja_offsets, areaperil_agg_vuln_idx_ja_data,
     areaperil_agg_vuln_idx_ja_areaperil_ids) = generate_item_map(
        entry_areaperil_ids, entry_vuln_ids, entry_mixed_cdf_group_idxs, entry_mixed_cdf_group_areaperil_idxs,
        mixed_cdf_groups, n_mixed_cdf_group_areaperils,
        agg_vuln_id_ja_id_ind, agg_vuln_id_ja_offsets, agg_vuln_id_ja_vuln_ids)
    del entry_areaperil_ids, entry_vuln_ids, entry_mixed_cdf_group_idxs, entry_mixed_cdf_group_areaperil_idxs
    item_map_ja_id_ind = id_index_build(item_map_ja_areaperil_ids)
    # each group areaperil is one item map entry: its areaperil, by which gulmc reads its hazard
    mixed_cdf_group_areaperil_ja_areaperil_idxs = np.empty(n_mixed_cdf_group_areaperils, dtype=oasis_int)
    _fill_group_areaperil_areaperil_idxs(item_map_ja_offsets, item_map_ja_mixed_cdf_group_areaperil_idxs,
                                         mixed_cdf_group_areaperil_ja_areaperil_idxs)
    # an aggregate group keeps vulnerability_idx 0, never read (see generate_item_map)
    items['vulnerability_idx'] = mixed_cdf_groups['vulnerability_idx'][item_mixed_cdf_groups]

    if aggregate_weights is not None:
        logger.debug('reconstruct aggregate vulnerability definitions and weights')
        process_vulnerability_weights(areaperil_agg_vuln_idx_ja_areaperil_ids, areaperil_agg_vuln_idx_ja_data,
                                      vuln_map, vuln_map_keys, aggregate_weights)
    del areaperil_agg_vuln_idx_ja_areaperil_ids  # only needed during setup

    # --- peril correlation groups ----------------------------------------------
    unique_peril_correlation_groups = unique_sorted(items['peril_correlation_group'])

    # --- coverage dependency forest --------------------------------------------
    # the dependent items' conditional vulnerabilities are checked by the gulmc manager
    # (validate_coverage_dependency)
    coverage_source_id, coverage_dependents_ja_offsets, coverage_dependents_ja_data, source_item_idx = \
        build_coverage_dependency_forest(items, coverages.shape[0])

    # --- footprint: its number of intensity bins only ---------------------------
    # a dynamic footprint's sections are not loaded here; create_gulmc_structure saves them once
    # these structures are freed
    logger.debug('import footprint')
    num_intensity_bins = Footprint.get_num_intensity_bins(model_storage, ignore_file_type, df_engine=model_df_engine)

    # --- vulnerabilities -------------------------------------------------------
    logger.debug('import vulnerabilities')
    vuln_adj = get_vuln_rngadj(run_dir, vuln_map, vuln_map_keys)
    # --- conditional (dependent) vulnerabilities -------------------------------
    # Loaded before the hazard-indexed vulnerabilities so its ids can be excluded from get_vulns'
    # presence check — conditional ids are absent from vulnerability.bin.
    conditional_vuln_array, cond_vuln_ids = get_conditional_vulns(
        model_storage, damage_bins, ignore_file_type)

    vuln_array, _, _ = get_vulns(model_storage, run_dir, vuln_map, vuln_map_keys,
                                 num_intensity_bins, ignore_file_type, df_engine=model_df_engine,
                                 allow_missing_vuln_ids=cond_vuln_ids)

    # a conditional cdf has the damage axis of the vulnerability cdfs, which the vulnerability file
    # -- not the damage_bin_dict -- determines
    conditional_vuln_array = align_conditional_damage_axis(conditional_vuln_array, vuln_array.shape[1])

    # an item with no group areaperil (every placement uncovered) is never computed and was never
    # given a vulnerability_idx, so it must not scatter into the mapping
    n_vulns = vuln_array.shape[0]
    computed = item_is_computed(item_mixed_cdf_groups, mixed_cdf_group_areaperil_ja_offsets)
    vuln_idx_to_cond_idx = build_vuln_idx_to_cond_idx(
        items[computed],
        item_is_aggregate_vuln(item_mixed_cdf_groups, mixed_cdf_group_areaperil_ja_offsets,
                               mixed_cdf_group_areaperil_ja_agg_blocks >= 0)[computed],
        cond_vuln_ids, n_vulns)

    # the damage cdfs every sample and every effective cdf is read from, built once
    vuln_cdf, vuln_cdf_lengths = build_cdf_table(vuln_array)
    cond_cdf, cond_cdf_lengths = build_cdf_table(conditional_vuln_array)
    del vuln_array, conditional_vuln_array
    (vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights,
     mixed_cdf_group_areaperil_ja_member_blocks) = build_vuln_member_blocks(
        n_vulns, vuln_idx_to_cond_idx, areaperil_agg_vuln_idx_ja_offsets, areaperil_agg_vuln_idx_ja_data,
        mixed_cdf_group_areaperil_ja_agg_blocks, mixed_cdf_groups, mixed_cdf_group_areaperil_ja_offsets)
    # the damage random values of a single vulnerability are adjusted; an aggregate's are not
    vuln_adj = np.concatenate([vuln_adj, np.ones(vuln_member_ja_offsets.shape[0] - 1 - n_vulns, dtype=vuln_adj.dtype)])

    # --- Gaussian lookup tables (deterministic constants) ----------------------
    norm_inv_parameters = np.array(
        (x_min, x_max, norm_inv_N, cdf_min, cdf_max, inv_factor, norm_factor),
        dtype=NormInversionParameters)
    norm_inv_cdf = compute_norm_inv_cdf_lookup(
        norm_inv_parameters['x_min'], norm_inv_parameters['x_max'], norm_inv_parameters['N'])
    norm_cdf = compute_norm_cdf_lookup(
        norm_inv_parameters['cdf_min'], norm_inv_parameters['cdf_max'], norm_inv_parameters['N'])

    # --- dynamic footprint intensity bins --------------------------------------
    if dynamic_footprint:
        intensity_bin_peril_ids, intensity_bins = get_intensity_bin_dict(os.path.join(run_dir, 'static'))
    else:
        intensity_bin_peril_ids = np.empty(0, dtype=np.int32)
        intensity_bins = np.empty((0, 0), dtype=np.int32)
    # no damage is a point mass on damage bin 1: an intensity the intensity_bin_dict leaves without a
    # bin (intensity bin 0) has it, and so has a blended areaperil's share the event does not reach
    if (intensity_bins == 0).any() or (blend is not None and blend.table.shape[0] > 0):
        check_zero_loss_bin(damage_bins)

    # --- pack everything into a dict -------------------------------------------
    # Only include arrays used at runtime (event loop). Build-time intermediaries
    # (vuln_map, vuln_map_keys, agg_vuln_id_ja_*, num_intensity_bins) are excluded.
    return {
        'items': items,
        'coverages': coverages,
        'item_map_ja_areaperil_ids': item_map_ja_areaperil_ids,
        'item_map_ja_offsets': item_map_ja_offsets,
        'item_map_ja_mixed_cdf_group_idxs': item_map_ja_mixed_cdf_group_idxs,
        'item_map_ja_mixed_cdf_group_areaperil_idxs': item_map_ja_mixed_cdf_group_areaperil_idxs,
        'item_map_ja_id_ind': item_map_ja_id_ind,
        'item_mixed_cdf_groups': item_mixed_cdf_groups,
        'mixed_cdf_group_items_ja_offsets': mixed_cdf_group_items_ja_offsets,
        'mixed_cdf_group_items_ja_item_idxs': mixed_cdf_group_items_ja_item_idxs,
        'mixed_cdf_group_areaperil_ja_offsets': mixed_cdf_group_areaperil_ja_offsets,
        'mixed_cdf_group_is_direct': mixed_cdf_group_is_direct,
        'item_map_ja_cell_leads': item_map_ja_cell_leads,
        'mixed_cdf_group_areaperil_ja_member_blocks': mixed_cdf_group_areaperil_ja_member_blocks,
        'mixed_cdf_group_areaperil_ja_areaperil_idxs': mixed_cdf_group_areaperil_ja_areaperil_idxs,
        'blended_areaperil_ja_offsets': blended_areaperil_ja_offsets,
        'blended_areaperil_ja_probabilities': blended_areaperil_ja_probabilities,
        'blended_areaperil_placement_ja_offsets': blended_areaperil_placement_ja_offsets,
        'blended_areaperil_placement_ja_cum_weights': blended_areaperil_placement_ja_cum_weights,
        'blended_areaperil_placement_ja_areaperil_j': blended_areaperil_placement_ja_areaperil_j,
        'blended_areaperil_ja_placement_offsets': blended_areaperil_ja_placement_offsets,
        'blended_areaperil_ja_placements': blended_areaperil_ja_placements,
        **placements,
        'vuln_member_ja_offsets': vuln_member_ja_offsets,
        'vuln_member_ja_rows': vuln_member_ja_rows,
        'vuln_member_ja_weights': vuln_member_ja_weights,
        'damage_bins': damage_bins,
        'vuln_adj': vuln_adj,
        'vuln_cdf': vuln_cdf,
        'vuln_cdf_lengths': vuln_cdf_lengths,
        'cond_cdf': cond_cdf,
        'cond_cdf_lengths': cond_cdf_lengths,
        'vuln_idx_to_cond_idx': vuln_idx_to_cond_idx,
        'unique_peril_correlation_groups': unique_peril_correlation_groups,
        'norm_inv_cdf': norm_inv_cdf,
        'norm_cdf': norm_cdf,
        'norm_inv_parameters': norm_inv_parameters,
        'intensity_bin_peril_ids': intensity_bin_peril_ids,
        'intensity_bins': intensity_bins,
        'coverage_source_id': coverage_source_id,
        'coverage_dependents_ja_offsets': coverage_dependents_ja_offsets,
        'coverage_dependents_ja_data': coverage_dependents_ja_data,
        'source_item_idx': source_item_idx,
        # scalars
        'n_unique_groups': n_unique_groups,
        'n_unique_haz_groups': n_unique_haz_groups,
    }


def create_gulmc_structure(run_dir, ignore_file_type, peril_filter,
                           dynamic_footprint, model_df_engine, sample_size=None):
    """Build and save all read-only gulmc data structures as ``.npy`` files.

    Args:
        run_dir (str): path to the run directory.
        ignore_file_type (set[str]): file extensions to ignore when loading.
        peril_filter (list): list of perils to include (empty = all).
        dynamic_footprint (bool): deprecated and ignored, the model data decides (see footprint_is_dynamic).
        model_df_engine (str): engine for loading model dataframes.
        sample_size (int, optional): number of samples, required when the model has blended
            areaperils (see ``build_structures``). Defaults to None.
    """
    structure_path = _structure_path(run_dir)
    # a footprint saved for an earlier portfolio in this run directory must not be used for this one
    shutil.rmtree(dynamic_footprint_path(run_dir), ignore_errors=True)
    # the metadata is written last and marks the save complete: without it an interrupted build, which
    # may have rewritten some of the files, is never read
    os.makedirs(structure_path, exist_ok=True)
    metadata_path = os.path.join(structure_path, 'metadata.npy')
    if os.path.exists(metadata_path):
        os.remove(metadata_path)
    structures = build_structures(run_dir, ignore_file_type, peril_filter,
                                  dynamic_footprint, model_df_engine,
                                  sample_size=sample_size, structure_path=structure_path)

    # save all numpy arrays, but those already written into their file as they were built
    for name in ARRAY_FILES:
        path = os.path.join(structure_path, f'{name}.npy')
        array = structures[name]
        if not (isinstance(array, np.memmap) and os.path.abspath(array.filename) == os.path.abspath(path)):
            np.save(path, array)

    # save scalar metadata
    metadata = np.array([
        structures['n_unique_groups'],
        structures['n_unique_haz_groups'],
        structures['placement_sample_size'],
    ], dtype=np.int64)
    np.save(os.path.join(structure_path, 'metadata'), metadata)

    total_bytes = sum(
        os.path.getsize(os.path.join(structure_path, f'{name}.npy'))
        for name in ARRAY_FILES
    )
    logger.info(f"gulmc structures saved to {structure_path} ({total_bytes / 1024 / 1024:.1f} MB)")
    # The dynamic footprint's hazard is loaded only now, once the structures are freed, so the two are
    # never in memory together: it needs only the exposure's areaperils, read back from their file.
    del structures
    save_dynamic_footprint(run_dir, ignore_file_type, model_df_engine,
                           np.load(os.path.join(structure_path, 'item_map_ja_areaperil_ids.npy'), mmap_mode='r'))
    # this process goes on to run the kernel: give the footprint load's memory back to the system
    release_memory()


def release_memory():
    """Return the memory of freed objects to the operating system.

    Freeing a large pandas load is not enough for the process to shrink. Some of its dataframes are only
    reachable through reference cycles, which wait for the garbage collector; pyarrow's allocator keeps
    the pages it freed for reuse; and glibc's malloc keeps freed heap memory. Before the footprint save
    was streamed, the three held 13 of the 15 GB the JBA India save left in the process for the rest of the run.
    """
    gc.collect()
    pa.default_memory_pool().release_unused()
    if sys.platform.startswith('linux'):
        # the C library the process has already loaded: looking it up by name would run ldconfig
        libc = ctypes.CDLL(None)
        if hasattr(libc, 'malloc_trim'):  # glibc only
            libc.malloc_trim(0)


def save_dynamic_footprint(run_dir, ignore_file_type, model_df_engine, areaperil_ids):
    """Save the model's dynamic footprint for this portfolio, for the gulmc processes to memory-map.

    Nothing is saved for any other footprint type.
    """
    run_dir = os.path.abspath(run_dir)
    model_storage = get_storage_from_config_path(os.path.join(run_dir, 'model_storage.json'),
                                                 os.path.join(run_dir, 'static'))
    if not footprint_is_dynamic(model_storage, ignore_file_type):
        return
    shared_dir = dynamic_footprint_path(run_dir)
    # the footprint reads input/sections.csv, keys.csv and events.bin from the working directory
    with setcwd(run_dir):
        if FootprintParquetDynamic.save_shared(model_storage, shared_dir, df_engine=model_df_engine, areaperil_ids=areaperil_ids):
            logger.info(f"dynamic footprint saved to {shared_dir}")


def load_gulmc_structure(run_dir):
    """Load pre-computed gulmc structures via memory-mapped numpy files.

    Each array is loaded with ``mmap_mode='r'`` so that multiple gulmc
    processes share physical memory pages through the OS page cache.

    Args:
        run_dir (str): path to the run directory.

    Returns:
        dict: mapping variable names to numpy arrays / scalars.
    """
    structure_path = _structure_path(run_dir)
    result = {}

    for name in ARRAY_FILES:
        result[name] = np.load(os.path.join(structure_path, f'{name}.npy'), mmap_mode='r')

    metadata = np.load(os.path.join(structure_path, 'metadata.npy'))
    result['n_unique_groups'] = int(metadata[0])
    result['n_unique_haz_groups'] = int(metadata[1])
    result['placement_sample_size'] = int(metadata[2])

    return result
