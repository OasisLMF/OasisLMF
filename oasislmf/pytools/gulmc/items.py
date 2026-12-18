"""This file contains specific functionality to read and process items files."""
import logging
import os

import numpy as np
import numba as nb
from numba.types import int32 as nb_int32

from oasislmf.pytools.common.data import areaperil_int, nb_oasis_int, oasis_int, items_dtype
from oasislmf.pytools.common.blended_areaperil import build_placement_guide, select_placement_guided
from oasislmf.pytools.gul.random import PHILOX_SHIFT32, PHILOX_U32_MASK, _lh_philox_block
from oasislmf.pytools.common.id_index import get_idx, NOT_FOUND
from oasislmf.pytools.common.hashmap import (
    init_dict, unpack, rehash, _try_add_key,
    i_add_key_fail, slot_mask,
    HM_INFO_N_VALID,
)
from oasislmf.pytools.getmodel.manager import encode_peril_id
from oasislmf.utils.exceptions import OasisException
from oasislmf.pytools.gulmc.common import GROUP_AREAPERIL_INDEX_TYPE_ENV, ItemAdjustment, agg_vuln_idx_weight_dtype, group_areaperil_int


logger = logging.getLogger(__name__)

# codes of placement_location_ja_codes held in memory at once when they are written to a file
PLACEMENT_CODES_CHUNK = 1 << 26


def read_items(input_path, ignore_file_type=set()):
    """Load the items from the items file.

    Args:
        input_path (str): the path pointing to the file
        ignore_file_type (Set[str]): file extension to ignore when loading.

    Returns:
        np.ndarray[items_dtype]: items table loaded from items.bin (memmap'd) or items.csv.
    """
    input_files = set(os.listdir(input_path))

    if "items.bin" in input_files and "bin" not in ignore_file_type:
        items_fname = os.path.join(input_path, 'items.bin')
        logger.debug(f"loading {items_fname}")
        items = np.memmap(items_fname, dtype=items_dtype, mode='r')

    elif "items.csv" in input_files and "csv" not in ignore_file_type:
        items_fname = os.path.join(input_path, 'items.csv')
        logger.debug(f"loading {items_fname}")
        items = np.loadtxt(items_fname, dtype=items_dtype, delimiter=",", skiprows=1, ndmin=1)

    else:
        raise FileNotFoundError(f'items file not found at {input_path}')

    return items


def check_one_placement_scheme_per_location(items, item_location_keys, blended_areaperil_placement_ja_offsets,
                                            blended_areaperil_placement_schemes):
    """Refuse a location whose blended areaperils name different placement schemes.

    Its blended areaperils (one per peril or coverage type) must list the same positions, or its
    items could not share one placement (see ``build_item_placements``). Checked whether or not
    placements are drawn: a structure built without samples is reused by runs that draw them.
    """
    blended_idx = items['blended_areaperil_idx']
    n_placements = blended_areaperil_placement_ja_offsets[blended_idx + 1] - blended_areaperil_placement_ja_offsets[blended_idx]
    placed = n_placements > 1
    schemes = blended_areaperil_placement_schemes[blended_idx[placed]]
    location_keys, item_location = np.unique(item_location_keys[placed], return_inverse=True)
    location_scheme = np.empty(location_keys.shape[0], dtype=schemes.dtype)
    location_scheme[item_location] = schemes
    mismatch = location_scheme[item_location] != schemes
    if mismatch.any():
        bad = np.unique(item_location[mismatch])
        raise OasisException(
            f"blended areaperils: {len(bad)} location(s) read blended areaperils of different placement schemes "
            f"(placement keys {location_keys[bad][:5].tolist()}); every blended areaperil of a location must "
            f"name the same placement scheme")


def build_item_placements(items, item_location_keys, item_building_ids,
                          blended_areaperil_placement_ja_offsets, blended_areaperil_placement_ja_cum_weights,
                          sample_size, codes_path=None):
    """Draw every building's placement for every sample, once per run, shared by its location's items.

    Placement is where a building stands, which does not change from one event to the next,
    so it is drawn once rather than per event: one Latin Hypercube block of ``sample_size``
    uniforms per (location, building), from a key that has no event in it, mapped to a placement
    index through the location's cumulative weights. A location's items -- its perils and coverage
    types -- all read that one placement, each through its own blended areaperil's map to the
    areaperil it covers (``blended_areaperil_placement_ja_areaperil_j``). So they always agree on
    where the building stands, and the placement is stored once per location rather than per item.

    It is stored inverted, as the samples standing on each placement, which is what the event loop
    asks for (the samples on the event's live areaperils). Every sample is drawn twice, once to count
    the samples on each placement and once to write their codes, rather than held in an array of
    every (location, building, sample)'s placement: drawing is cheap next to an array as large as
    the codes themselves.

    That needs one set of positions per location, which ``check_one_placement_scheme_per_location``
    checks first.

    Only items whose blended areaperil has more than one placement are listed; every other item
    reads areaperil_j 0 throughout and costs nothing here.

    Args:
        items (np.ndarray): items table with 'blended_areaperil_idx' and 'packed_buildings'.
        item_location_keys (np.ndarray[uint64]): per item, its location's placement key.
        item_building_ids (np.ndarray[int]): per item, its ``building_id`` (1 unless the location
            was disaggregated into one item per building).
        blended_areaperil_placement_ja_offsets (np.ndarray[oasis_int]): placements per blended areaperil.
        blended_areaperil_placement_ja_cum_weights (np.ndarray[float64]): running placement weight.
        sample_size (int): number of samples S.
        codes_path (str | None): a ``.npy`` file to write ``placement_location_ja_codes`` into as it is
            built, which is then returned memory-mapped, rather than holding it in memory: the
            structure build saves it there.

    Returns:
        dict: the arrays below, by name. A location's code is ``(b - 1) * S + (s - 1)`` for its
        building b and sample s (both 1-based).

        - ``placement_item_idxs`` (int32, ascending): the items that read a placement.
        - ``placement_item_locations`` (int32) and ``placement_item_code_starts`` (int64): for each
          of them, its location and the code of its first building's first sample within that
          location.
        - The samples standing on each placement: ``placement_location_ja_offsets`` (int64, per
          location plus one) delimits each location's run of ``placement_location_ja_placements``,
          the placements its samples stand on (ascending, in the narrowest unsigned type that
          holds a placement index; a sample left unplaced by float weights is not listed);
          ``placement_location_ja_code_offsets`` (int64, one past the last) delimits each listed
          placement's run of ``placement_location_ja_codes``, the location codes on it,
          ascending, in the narrowest unsigned type that holds them.
    """
    blended_idx = items['blended_areaperil_idx']
    n_placements = (blended_areaperil_placement_ja_offsets[blended_idx + 1]
                    - blended_areaperil_placement_ja_offsets[blended_idx]).astype(np.int64)
    placement_item_idxs = np.flatnonzero(n_placements > 1).astype(np.int32)
    if placement_item_idxs.shape[0] == 0:
        return empty_placements()

    item_blended_idx = blended_idx[placement_item_idxs]
    first_building = item_building_ids[placement_item_idxs].astype(np.int64)
    n_buildings = np.abs(items['packed_buildings'][placement_item_idxs]).astype(np.int64)
    location_keys, item_location = np.unique(item_location_keys[placement_item_idxs], return_inverse=True)
    n_locations = location_keys.shape[0]

    # a location's run covers its building numbers 1..n, the most any of its items reaches
    location_n_buildings = np.zeros(n_locations, dtype=np.int64)
    np.maximum.at(location_n_buildings, item_location, first_building - 1 + n_buildings)

    location_blended_idx = np.empty(n_locations, dtype=item_blended_idx.dtype)
    location_blended_idx[item_location] = item_blended_idx
    max_index = int(n_placements.max())  # the unplaced index equals the placement count
    placement_dtype = np.uint8 if max_index <= np.iinfo(np.uint8).max else (
        np.uint16 if max_index <= np.iinfo(np.uint16).max else np.int32)

    # per location, how many samples land on each placement (and unplaced), drawn without being kept
    location_n_placements = (blended_areaperil_placement_ja_offsets[location_blended_idx + 1]
                             - blended_areaperil_placement_ja_offsets[location_blended_idx]).astype(np.int64)
    location_count_offsets = np.zeros(n_locations + 1, dtype=np.int64)
    np.cumsum(location_n_placements + 1, out=location_count_offsets[1:])
    location_counts = np.empty(location_count_offsets[-1], dtype=np.int64)
    draw_args = (location_keys, location_n_buildings, location_blended_idx, blended_areaperil_placement_ja_offsets,
                 blended_areaperil_placement_ja_cum_weights, sample_size, location_count_offsets)
    _count_location_placements(*draw_args, location_counts)

    # the inverse: per location, which codes land on each placement
    placed = np.ones(location_counts.shape[0], dtype=np.bool_)
    placed[location_count_offsets[1:] - 1] = False  # each location's unplaced slot
    n_placed = int(location_counts[placed].sum())
    ja_offsets = np.zeros(n_locations + 1, dtype=np.int64)
    np.cumsum(np.add.reduceat((location_counts > 0) & placed, location_count_offsets[:-1]), out=ja_offsets[1:])
    max_code = int(location_n_buildings.max()) * sample_size - 1
    code_dtype = np.uint16 if max_code <= np.iinfo(np.uint16).max else (
        np.uint32 if max_code <= np.iinfo(np.uint32).max else np.int64)
    ja_placements = np.empty(ja_offsets[-1], dtype=placement_dtype)
    ja_code_offsets = np.empty(ja_offsets[-1] + 1, dtype=np.int64)
    # each location's first code, before the layout turns the counts into cursors
    location_code_offsets = np.zeros(n_locations + 1, dtype=np.int64)
    np.cumsum(np.add.reduceat(np.where(placed, location_counts, 0), location_count_offsets[:-1]),
              out=location_code_offsets[1:])
    _layout_location_placements(location_count_offsets, location_counts, ja_offsets, ja_placements, ja_code_offsets)
    if codes_path is None or n_placed == 0:  # an empty array cannot be memory-mapped back
        ja_codes = np.empty(n_placed, dtype=code_dtype)
        _fill_location_placement_codes(*draw_args, location_counts, 0, n_locations, 0, ja_codes)
    else:
        # the largest structure array, written into its file a few whole locations at a time and in
        # order: a counting sort scatters its writes, which into a file-backed map would keep
        # writing back pages it dirties again
        with open(codes_path, 'wb') as f:
            np.lib.format.write_array_header_1_0(f, {'descr': np.lib.format.dtype_to_descr(np.dtype(code_dtype)),
                                                     'fortran_order': False, 'shape': (n_placed,)})
            location_placed = np.diff(location_code_offsets)
            buffer = np.empty(max(min(PLACEMENT_CODES_CHUNK, n_placed), int(location_placed.max())), dtype=code_dtype)
            loc = 0
            while loc < n_locations:
                end = max(loc + 1, int(np.searchsorted(location_code_offsets, location_code_offsets[loc] + buffer.shape[0],
                                                       side='right')) - 1)
                _fill_location_placement_codes(*draw_args, location_counts, loc, end, location_code_offsets[loc], buffer)
                buffer[:location_code_offsets[end] - location_code_offsets[loc]].tofile(f)
                loc = end
        del buffer
        ja_codes = np.load(codes_path, mmap_mode='r')
    logger.info(f"placements: {n_locations} locations, {int((location_n_buildings * sample_size).sum())} samples on "
                f"{ja_placements.shape[0]} (location, placement) pairs")

    return {
        'placement_item_idxs': placement_item_idxs,
        'placement_item_locations': item_location.astype(np.int32),
        'placement_item_code_starts': (first_building - 1) * sample_size,
        'placement_location_ja_offsets': ja_offsets,
        'placement_location_ja_placements': ja_placements,
        'placement_location_ja_code_offsets': ja_code_offsets,
        'placement_location_ja_codes': ja_codes,
    }


def build_areaperil_placements(blended_areaperil_ja_offsets, blended_areaperil_placement_ja_offsets,
                               blended_areaperil_placement_ja_areaperil_j):
    """The inverse of ``blended_areaperil_placement_ja_areaperil_j``: per blended areaperil and
    areaperil_j, the placements that read it. Several placements can read one areaperil.

    Returns:
        tuple: ``blended_areaperil_ja_placement_offsets`` (oasis_int), indexed like
        ``blended_areaperil_ja`` (position ``blended_areaperil_ja_offsets[b] + areaperil_j``) plus
        one, delimiting ``blended_areaperil_ja_placements`` (int32), each one's placements as
        indexes within its blended areaperil, ascending. Uncovered placements are not listed.
    """
    n_positions = int(blended_areaperil_ja_offsets[-1])
    counts = np.zeros(n_positions, dtype=np.int64)
    _count_areaperil_placements(blended_areaperil_ja_offsets, blended_areaperil_placement_ja_offsets,
                                blended_areaperil_placement_ja_areaperil_j, counts)
    offsets = np.zeros(n_positions + 1, dtype=oasis_int)
    np.cumsum(counts, out=offsets[1:])
    placements = np.empty(int(offsets[-1]), dtype=np.int32)
    _fill_areaperil_placements(blended_areaperil_ja_offsets, blended_areaperil_placement_ja_offsets,
                               blended_areaperil_placement_ja_areaperil_j, offsets, counts, placements)
    return offsets, placements


@nb.njit(cache=True)
def _count_areaperil_placements(ja_offsets, placement_ja_offsets, placement_ja_areaperil_j, counts):
    for blend in range(placement_ja_offsets.shape[0] - 1):
        for pos in range(placement_ja_offsets[blend], placement_ja_offsets[blend + 1]):
            areaperil_j = placement_ja_areaperil_j[pos]
            if areaperil_j >= 0:
                counts[ja_offsets[blend] + areaperil_j] += 1


@nb.njit(cache=True)
def _fill_areaperil_placements(ja_offsets, placement_ja_offsets, placement_ja_areaperil_j, offsets, cursor, placements):
    """``cursor`` is overwritten, as each position's write cursor."""
    for a in range(offsets.shape[0] - 1):
        cursor[a] = offsets[a]
    for blend in range(placement_ja_offsets.shape[0] - 1):
        start = placement_ja_offsets[blend]
        for pos in range(start, placement_ja_offsets[blend + 1]):
            areaperil_j = placement_ja_areaperil_j[pos]
            if areaperil_j >= 0:
                a = ja_offsets[blend] + areaperil_j
                placements[cursor[a]] = pos - start
                cursor[a] += 1


def empty_placements():
    """``build_item_placements``'s arrays when no item reads a placement."""
    return {
        'placement_item_idxs': np.zeros(0, dtype=np.int32),
        'placement_item_locations': np.zeros(0, dtype=np.int32),
        'placement_item_code_starts': np.zeros(0, dtype=np.int64),
        'placement_location_ja_offsets': np.zeros(1, dtype=np.int64),
        'placement_location_ja_placements': np.zeros(0, dtype=np.uint8),
        'placement_location_ja_code_offsets': np.zeros(1, dtype=np.int64),
        'placement_location_ja_codes': np.zeros(0, dtype=np.uint16),
    }


@nb.njit(cache=True)
def _draw_building_placements(key, building, cum_weights, guide, perm_scratch, uniforms, placements):
    """One Philox block for a (location, building), each sample mapped to a placement index.

    The building's number within its location is the block coordinate: building_id for one item per
    building, the packed building index for one item carrying them all. The placement count means unplaced.
    ``guide`` is the location's ``build_placement_guide``: a location may have a million placements,
    where a binary search per sample would cost ten times the draw itself.
    """
    _lh_philox_block(np.uint32(key & PHILOX_U32_MASK), np.uint32(key >> PHILOX_SHIFT32), building,
                     placements.shape[0], perm_scratch, uniforms)
    for s in range(placements.shape[0]):
        placements[s] = select_placement_guided(cum_weights, guide, uniforms[s])


@nb.njit(cache=True)
def _count_location_placements(location_keys, location_n_buildings, location_blended_idx, placement_ja_offsets,
                               placement_ja_cum_weights, sample_size, location_count_offsets, location_counts):
    """First pass: draw every sample's placement and count, per location, the samples on each.

    ``location_counts[location_count_offsets[loc] + p]`` is location loc's count on placement p, its
    last slot the unplaced samples. The draws are not kept: ``_fill_location_placement_codes`` makes
    them again, so no array of every sample's placement is ever held.
    """
    uniforms = np.empty(sample_size, dtype=np.float64)
    perm_scratch = np.empty(sample_size, dtype=np.float64)
    placements = np.empty(sample_size, dtype=np.int64)
    guide_buffer = np.empty(np.max(np.diff(location_count_offsets)), dtype=np.int64)
    for loc in range(location_keys.shape[0]):
        b_idx = location_blended_idx[loc]
        cum_weights = placement_ja_cum_weights[placement_ja_offsets[b_idx]:placement_ja_offsets[b_idx + 1]]
        guide = guide_buffer[:cum_weights.shape[0]]
        build_placement_guide(cum_weights, guide)
        counts = location_counts[location_count_offsets[loc]:location_count_offsets[loc + 1]]
        counts[:] = 0
        for building in range(location_n_buildings[loc]):
            _draw_building_placements(location_keys[loc], building, cum_weights, guide, perm_scratch, uniforms, placements)
            for s in range(sample_size):
                counts[placements[s]] += 1


@nb.njit(cache=True)
def _layout_location_placements(location_count_offsets, location_counts, ja_offsets, ja_placements, ja_code_offsets):
    """Lay out each location's distinct placements from their counts, and turn the counts into write cursors.

    ``ja_offsets`` holds each location's start in ``ja_placements``. A placed sample count becomes the
    position of the placement's first code in ``ja_codes``.
    """
    pos = 0
    for loc in range(location_count_offsets.shape[0] - 1):
        d = ja_offsets[loc]
        start = location_count_offsets[loc]
        for p in range(location_count_offsets[loc + 1] - start - 1):
            n = location_counts[start + p]
            if n > 0:
                ja_placements[d] = p
                ja_code_offsets[d] = pos
                location_counts[start + p] = pos
                pos += n
                d += 1
    ja_code_offsets[ja_code_offsets.shape[0] - 1] = pos


@nb.njit(cache=True)
def _fill_location_placement_codes(location_keys, location_n_buildings, location_blended_idx, placement_ja_offsets,
                                   placement_ja_cum_weights, sample_size, location_count_offsets, cursors,
                                   loc_start, loc_end, code_base, codes):
    """Second pass, for locations loc_start to loc_end: draw the placements again and write each placed
    sample's code at its placement's cursor, less code_base, in ``codes``.

    A counting sort of each location's samples by placement: they are visited in code order, so the
    codes of a placement come out ascending.
    """
    uniforms = np.empty(sample_size, dtype=np.float64)
    perm_scratch = np.empty(sample_size, dtype=np.float64)
    placements = np.empty(sample_size, dtype=np.int64)
    guide_buffer = np.empty(np.max(np.diff(location_count_offsets)), dtype=np.int64)
    for loc in range(loc_start, loc_end):
        b_idx = location_blended_idx[loc]
        cum_weights = placement_ja_cum_weights[placement_ja_offsets[b_idx]:placement_ja_offsets[b_idx + 1]]
        guide = guide_buffer[:cum_weights.shape[0]]
        build_placement_guide(cum_weights, guide)
        start = location_count_offsets[loc]
        n_placements = location_count_offsets[loc + 1] - start - 1
        for building in range(location_n_buildings[loc]):
            _draw_building_placements(location_keys[loc], building, cum_weights, guide, perm_scratch, uniforms, placements)
            for s in range(sample_size):
                p = placements[s]
                if p < n_placements:
                    codes[cursors[start + p] - code_base] = building * sample_size + s
                    cursors[start + p] += 1


mixed_cdf_group_dtype = np.dtype([('blended_areaperil_idx', oasis_int),
                                  ('vulnerability_id', np.int32),
                                  ('intensity_adjustment', oasis_int),
                                  ('return_period', np.int64),
                                  ('vulnerability_idx', oasis_int)])


def _group_keys(blended_areaperil_idx, vulnerability_id, intensity_adjustment, return_period, dynamic_footprint):
    columns = [blended_areaperil_idx, vulnerability_id]
    if dynamic_footprint:
        columns += [intensity_adjustment, return_period]
    return np.stack([np.asarray(column, dtype=np.int64) for column in columns], axis=1)


def _unique_rows(keys):
    """``np.unique(keys, axis=0, return_inverse=True)`` for a 2-d int64 array, much faster.

    Each row becomes one int64 code, its columns' ranks in mixed radix, which orders the codes as
    the rows sort lexicographically, so the result is the same. Row-wise unique sorts the rows as
    structured records and is an order of magnitude slower. Falls back to it should the code
    overflow.
    """
    if keys.shape[0] == 0:
        return keys.copy(), np.zeros(0, dtype=np.int64)
    codes = np.zeros(keys.shape[0], dtype=np.int64)
    n_codes = 1
    for column in range(keys.shape[1]):
        values, ranks = np.unique(keys[:, column], return_inverse=True)
        n_codes *= values.shape[0]
        if n_codes >= 1 << 62:
            unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
            return unique_keys, inverse.reshape(-1)
        codes = codes * values.shape[0] + ranks.reshape(-1)
    _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
    return keys[first], inverse.reshape(-1)


def build_item_mixed_cdf_groups(items, dynamic_footprint, blended_areaperil_placement_schemes):
    """Group the items that report the same effective damage cdf into mixed cdf groups.

    An item's effective damage cdf is its areaperils' cdfs mixed by the probability its building
    stands on each. It depends only on its blended areaperil, its vulnerability and, under a dynamic
    footprint, its intensity adjustment, so the items agreeing on those share it and every
    per-areaperil structure. An areaperil read directly (its own size-1 blended areaperil) is the
    case of one areaperil of probability 1.

    The cdf of an areaperil read directly does not depend on protection: protection only decides
    whether an item of it is live. A blended group's mixture does, since it decides which of its
    areaperils count, so under a dynamic footprint its key also holds the protection return period.

    Groups are numbered in key order, and ``items`` is sorted by (areaperil_id, vulnerability_id),
    so with one group per (areaperil, vulnerability) a group's items, taken in item order, come in
    the order the items themselves are sorted in.

    Returns:
        tuple: ``item_mixed_cdf_groups`` (int32, the group of each item), ``mixed_cdf_groups``
        (mixed_cdf_group_dtype, one row per group; ``vulnerability_idx`` is filled in later by
        ``generate_item_map``), and the items of each group as ``mixed_cdf_group_items_ja_offsets`` /
        ``mixed_cdf_group_items_ja_item_idxs`` (in item order).
    """
    blended_idx = np.asarray(items['blended_areaperil_idx'], dtype=np.int64)
    if dynamic_footprint:
        intensity_adjustment = items['intensity_adjustment']
        return_period = np.where(blended_areaperil_placement_schemes[blended_idx] == -1, 0, items['return_period'])
    else:
        intensity_adjustment = return_period = None
    item_keys = _group_keys(blended_idx, items['vulnerability_id'], intensity_adjustment, return_period, dynamic_footprint)
    group_keys, item_mixed_cdf_groups = _unique_rows(item_keys)
    item_mixed_cdf_groups = item_mixed_cdf_groups.astype(np.int32)

    mixed_cdf_groups = np.zeros(group_keys.shape[0], dtype=mixed_cdf_group_dtype)
    mixed_cdf_groups['blended_areaperil_idx'] = group_keys[:, 0]
    mixed_cdf_groups['vulnerability_id'] = group_keys[:, 1]
    if dynamic_footprint:
        mixed_cdf_groups['intensity_adjustment'] = group_keys[:, 2]
        mixed_cdf_groups['return_period'] = group_keys[:, 3]
    mixed_cdf_group_items_ja_offsets = np.zeros(mixed_cdf_groups.shape[0] + 1, dtype=oasis_int)
    np.cumsum(np.bincount(item_mixed_cdf_groups, minlength=mixed_cdf_groups.shape[0]), out=mixed_cdf_group_items_ja_offsets[1:])
    mixed_cdf_group_items_ja_item_idxs = np.argsort(item_mixed_cdf_groups, kind='stable').astype(oasis_int)
    return item_mixed_cdf_groups, mixed_cdf_groups, mixed_cdf_group_items_ja_offsets, mixed_cdf_group_items_ja_item_idxs


@nb.njit(cache=True)
def _fill_group_areaperils(mixed_cdf_groups, blended_areaperil_ja_offsets, blended_areaperil_ja_areaperil_ids,
                           entry_group, entry_areaperil_id, entry_vuln_id, entry_intensity_adjustment):
    """Each group's areaperils in group order (see ``build_mixed_cdf_group_areaperils``)."""
    e = 0
    for g in range(mixed_cdf_groups.shape[0]):
        group = mixed_cdf_groups[g]
        b = group['blended_areaperil_idx']
        for a in range(blended_areaperil_ja_offsets[b], blended_areaperil_ja_offsets[b + 1]):
            entry_group[e] = g
            entry_areaperil_id[e] = blended_areaperil_ja_areaperil_ids[a]
            entry_vuln_id[e] = group['vulnerability_id']
            entry_intensity_adjustment[e] = group['intensity_adjustment']
            e += 1


@nb.njit(cache=True)
def _fill_cell_leads(entry_areaperil_id, entry_vuln_id, entry_intensity_adjustment, run_adjustments, cell_leads):
    """Per entry, the offset from its areaperil's first entry of the first with its vulnerability and adjustment.

    The entries are sorted by areaperil, then vulnerability, so a (areaperil, vulnerability) run is
    contiguous; within it the adjustments are matched against the distinct ones met so far, few in practice.
    """
    n_entries = entry_areaperil_id.shape[0]
    areaperil_start = 0
    n_run_adjustments = 0
    for e in range(n_entries):
        if e == 0 or entry_areaperil_id[e] != entry_areaperil_id[e - 1]:
            areaperil_start = e
            n_run_adjustments = 0
        elif entry_vuln_id[e] != entry_vuln_id[e - 1]:
            n_run_adjustments = 0
        adjustment = entry_intensity_adjustment[e]
        lead = -1
        for r in range(n_run_adjustments):
            if entry_intensity_adjustment[run_adjustments[r]] == adjustment:
                lead = run_adjustments[r]
                break
        if lead < 0:
            lead = e
            run_adjustments[n_run_adjustments] = e
            n_run_adjustments += 1
        cell_leads[e] = lead - areaperil_start


def build_mixed_cdf_group_areaperils(mixed_cdf_groups, blended_areaperil_ja_offsets, blended_areaperil_ja_areaperil_ids):
    """Expand each mixed cdf group into its group areaperils and sort them into item map order.

    A group reads one group areaperil per distinct areaperil of its blended areaperil; group
    areaperil ``mixed_cdf_group_areaperil_ja_offsets[mixed_cdf_group_idx] + j`` is the group's j-th.
    The item map visits them grouped by areaperil, then by vulnerability, then by group.

    The group areaperils of one areaperil that agree on vulnerability and intensity adjustment
    read the same cdf, the areaperil's own, whatever group they belong to: each entry records
    the first of them (its cell lead), so gulmc computes that cdf once per event without a group
    of its own. The groups' intensity adjustment is 0 without a dynamic footprint.

    Args:
        mixed_cdf_groups (np.ndarray[mixed_cdf_group_dtype]): mixed cdf groups, in key order.
        blended_areaperil_ja_offsets (np.ndarray[oasis_int]): CSR offsets over a blended
            areaperil's areaperils.
        blended_areaperil_ja_areaperil_ids (np.ndarray[areaperil_int]): footprint areaperil ids.

    Returns:
        tuple: ``mixed_cdf_group_areaperil_ja_offsets`` (N_mixed_cdf_groups + 1), then the group
        areaperils in item map order as five parallel arrays: areaperil id, vulnerability id,
        group index, group areaperil index, and cell lead (the offset, from the areaperil's first
        entry, of the first entry sharing its vulnerability and intensity adjustment).
    """
    n_mixed_cdf_groups = mixed_cdf_groups.shape[0]
    blended_idx = mixed_cdf_groups['blended_areaperil_idx'].astype(np.int64)
    mixed_cdf_group_k = (blended_areaperil_ja_offsets[blended_idx + 1] - blended_areaperil_ja_offsets[blended_idx]).astype(np.int64)
    n_mixed_cdf_group_areaperils = int(mixed_cdf_group_k.sum())
    # checked before the offsets are written: numpy casts a cumsum into a narrower out= silently
    if n_mixed_cdf_group_areaperils > np.iinfo(group_areaperil_int).max:
        raise OasisException(
            f"{n_mixed_cdf_groups:,} mixed cdf groups read {n_mixed_cdf_group_areaperils:,} group areaperils (each group "
            f"once per distinct areaperil of its blended areaperil), more than {group_areaperil_int} holds. Set the "
            f"environment variable {GROUP_AREAPERIL_INDEX_TYPE_ENV}=i8 to allow it, at 4 more bytes per group areaperil, or "
            f"reduce the groups: (blended areaperil, vulnerability) pairs, and under a dynamic footprint their "
            f"intensity adjustments and protection return periods.")
    mixed_cdf_group_areaperil_ja_offsets = np.zeros(n_mixed_cdf_groups + 1, dtype=group_areaperil_int)
    np.cumsum(mixed_cdf_group_k, out=mixed_cdf_group_areaperil_ja_offsets[1:])

    entry_group = np.empty(n_mixed_cdf_group_areaperils, dtype=oasis_int)
    entry_areaperil_id = np.empty(n_mixed_cdf_group_areaperils, dtype=areaperil_int)
    entry_vuln_id = np.empty(n_mixed_cdf_group_areaperils, dtype=mixed_cdf_groups.dtype['vulnerability_id'])
    entry_intensity_adjustment = np.empty(n_mixed_cdf_group_areaperils, dtype=mixed_cdf_groups.dtype['intensity_adjustment'])
    _fill_group_areaperils(mixed_cdf_groups, blended_areaperil_ja_offsets, blended_areaperil_ja_areaperil_ids,
                           entry_group, entry_areaperil_id, entry_vuln_id, entry_intensity_adjustment)

    order = np.lexsort((entry_group, entry_vuln_id, entry_areaperil_id))
    entry_areaperil_id = entry_areaperil_id[order]
    entry_vuln_id = entry_vuln_id[order]
    entry_group = entry_group[order]
    entry_intensity_adjustment = entry_intensity_adjustment[order]
    # an (areaperil, vulnerability) run has at most one entry per group
    cell_leads = np.empty(n_mixed_cdf_group_areaperils, dtype=oasis_int)
    _fill_cell_leads(entry_areaperil_id, entry_vuln_id, entry_intensity_adjustment,
                     np.empty(max(n_mixed_cdf_groups, 1), dtype=np.int64), cell_leads)
    return (mixed_cdf_group_areaperil_ja_offsets,
            entry_areaperil_id,
            entry_vuln_id,
            entry_group,
            order.astype(group_areaperil_int),
            cell_leads)


@nb.njit(cache=True, fastmath=True)
def generate_item_map(entry_areaperil_ids, entry_vuln_ids, entry_mixed_cdf_group_idxs, entry_mixed_cdf_group_areaperil_idxs,
                      mixed_cdf_groups, n_mixed_cdf_group_areaperils,
                      agg_vuln_id_ja_id_ind, agg_vuln_id_ja_offsets, agg_vuln_id_ja_vuln_ids):
    """Build the item map from the group areaperils, and assign the dense vulnerability indices.

    The item map is a jagged array from each footprint areaperil a mixed cdf group can read to the
    group areaperils that read it::

        item_map_ja_id_ind:      areaperil_id -> areaperil index        (built by the caller)
        item_map_ja_offsets:     areaperil index -> range of entries
        item_map_ja_mixed_cdf_group_idxs / item_map_ja_mixed_cdf_group_areaperil_idxs: one entry per group areaperil

    The entries must already be in item map order (``build_mixed_cdf_group_areaperils``). Dense vulnerability
    indices are assigned in that order, so with K = 1 they come out as before.

    Args:
        entry_areaperil_ids (np.array[areaperil_int]): areaperil id per entry, in item map order.
        entry_vuln_ids (np.array[int32]): vulnerability id per entry.
        entry_mixed_cdf_group_idxs (np.array[oasis_int]): mixed cdf group index per entry.
        entry_mixed_cdf_group_areaperil_idxs (np.array[group_areaperil_int]): group areaperil index per entry.
        mixed_cdf_groups (np.ndarray[mixed_cdf_group_dtype]): mixed cdf groups; 'vulnerability_idx' is written for
            non-aggregate ones.
        n_mixed_cdf_group_areaperils (int): number of group areaperils.
        agg_vuln_id_ja_id_ind (np.array): id_index for aggregate vulnerability ids.
        agg_vuln_id_ja_offsets (np.array[oasis_int]): jagged array offsets for agg_vuln_id_ja_vuln_ids.
        agg_vuln_id_ja_vuln_ids (np.array[oasis_int]): flat jagged array of constituent vulnerability ids.

    Returns:
        item_map_ja_areaperil_ids (np.array[areaperil_int]): sorted unique footprint areaperil ids.
        item_map_ja_offsets (np.array[group_areaperil_int]): CSR offsets (N_areaperil + 1).
        item_map_ja_mixed_cdf_group_idxs (np.array[oasis_int]): mixed cdf group index per entry.
        item_map_ja_mixed_cdf_group_areaperil_idxs (np.array[group_areaperil_int]): group areaperil index per entry.
        mixed_cdf_group_areaperil_ja_areaperil_agg_vuln_idxs (np.array[oasis_int]): aggregate block per group areaperil, -1 if not aggregate.
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index.
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids.
        areaperil_agg_vuln_idx_ja_offsets (np.array[oasis_int]): CSR offsets for aggregate vulns.
        areaperil_agg_vuln_idx_ja_data (np.array[agg_vuln_idx_weight_dtype]): merged (vuln_idx, weight) per entry.
        areaperil_agg_vuln_idx_ja_areaperil_ids (np.array[areaperil_int]): areaperil_id per aggregate entry.
    """
    n_entries = entry_areaperil_ids.shape[0]

    # --- Pass 1: count areaperils, and size the aggregate-vuln output exactly -----------------
    n_unique_areaperils = nb_int32(0)
    n_agg_pair_groups = nb_int32(0)    # number of unique (areaperil, agg_vuln_id) blocks
    n_agg_entries_total = nb_int32(0)  # total sub-vuln entries written across all blocks
    for e in range(n_entries):
        new_areaperil = e == 0 or entry_areaperil_ids[e] != entry_areaperil_ids[e - 1]
        if new_areaperil:
            n_unique_areaperils += 1
        if new_areaperil or entry_vuln_ids[e] != entry_vuln_ids[e - 1]:
            agg_idx = get_idx(agg_vuln_id_ja_id_ind, entry_vuln_ids[e])
            if agg_idx != NOT_FOUND:
                n_agg_pair_groups += 1
                n_agg_entries_total += nb_int32(agg_vuln_id_ja_offsets[agg_idx + 1] - agg_vuln_id_ja_offsets[agg_idx])

    item_map_ja_areaperil_ids = np.empty(n_unique_areaperils, dtype=areaperil_int)
    item_map_ja_offsets = np.empty(n_unique_areaperils + 1, dtype=group_areaperil_int)
    item_map_ja_mixed_cdf_group_idxs = np.empty(n_entries, dtype=oasis_int)
    item_map_ja_mixed_cdf_group_areaperil_idxs = np.empty(n_entries, dtype=group_areaperil_int)
    mixed_cdf_group_areaperil_ja_areaperil_agg_vuln_idxs = np.full(n_mixed_cdf_group_areaperils, -1, dtype=oasis_int)

    # --- Hashmap for iterative vuln_id -> dense_index construction ---------------------------
    max_unique_vulns = n_entries + len(agg_vuln_id_ja_vuln_ids)
    vuln_key_table = np.empty(max(max_unique_vulns, 1), dtype=np.int32)
    vuln_table = init_dict(max_unique_vulns)
    hm_info, hm_lookup, hm_index = unpack(vuln_table)

    # --- Aggregate vulnerability jagged arrays (sized exactly from pass 1) -------------------
    agg_alloc = max(n_agg_entries_total, 1)  # 0 → 1 to keep array shapes valid
    areaperil_agg_vuln_idx_ja_data = np.zeros(agg_alloc, dtype=agg_vuln_idx_weight_dtype)
    areaperil_agg_vuln_idx_ja_areaperil_ids = np.empty(agg_alloc, dtype=areaperil_int)
    areaperil_agg_vuln_idx_ja_offsets = np.empty(n_agg_pair_groups + 1, dtype=oasis_int)
    ja_ptr = nb_int32(0)
    n_agg_vuln_groups = nb_int32(0)
    areaperil_agg_vuln_idx_ja_offsets[0] = 0

    # --- Pass 2: build all structures ---------------------------------------------------------
    ap_idx = nb_int32(-1)
    last_block_idx = nb_int32(-1)
    for e in range(n_entries):
        ap = entry_areaperil_ids[e]
        vuln = entry_vuln_ids[e]
        new_areaperil = e == 0 or ap != entry_areaperil_ids[e - 1]
        is_new_pair = new_areaperil or vuln != entry_vuln_ids[e - 1]
        if new_areaperil:
            ap_idx += 1
            item_map_ja_areaperil_ids[ap_idx] = ap
            item_map_ja_offsets[ap_idx] = e

        mixed_cdf_group_idx = entry_mixed_cdf_group_idxs[e]
        item_map_ja_mixed_cdf_group_idxs[e] = mixed_cdf_group_idx
        item_map_ja_mixed_cdf_group_areaperil_idxs[e] = entry_mixed_cdf_group_areaperil_idxs[e]

        agg_idx = get_idx(agg_vuln_id_ja_id_ind, vuln)
        if agg_idx != NOT_FOUND:
            if is_new_pair:
                sub_start = agg_vuln_id_ja_offsets[agg_idx]
                sub_end = agg_vuln_id_ja_offsets[agg_idx + 1]
                n_sub = sub_end - sub_start
                last_block_idx = n_agg_vuln_groups
                for si in range(sub_start, sub_end):
                    k = si - sub_start
                    sub_vuln_id = np.int32(agg_vuln_id_ja_vuln_ids[si])
                    result = _try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, sub_vuln_id)
                    while result == i_add_key_fail:
                        vuln_table = rehash(vuln_table, vuln_key_table)
                        hm_info, hm_lookup, hm_index = unpack(vuln_table)
                        result = _try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, sub_vuln_id)
                    dense_idx = nb_oasis_int(hm_index[result & slot_mask])
                    areaperil_agg_vuln_idx_ja_data[ja_ptr + k]['vuln_idx'] = dense_idx
                    areaperil_agg_vuln_idx_ja_areaperil_ids[ja_ptr + k] = ap
                ja_ptr += n_sub
                n_agg_vuln_groups += 1
                areaperil_agg_vuln_idx_ja_offsets[n_agg_vuln_groups] = ja_ptr
            mixed_cdf_group_areaperil_ja_areaperil_agg_vuln_idxs[entry_mixed_cdf_group_areaperil_idxs[e]] = last_block_idx
        else:
            vuln_id_int32 = np.int32(vuln)
            result = _try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vuln_id_int32)
            while result == i_add_key_fail:
                vuln_table = rehash(vuln_table, vuln_key_table)
                hm_info, hm_lookup, hm_index = unpack(vuln_table)
                result = _try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vuln_id_int32)
            mixed_cdf_groups[mixed_cdf_group_idx]['vulnerability_idx'] = nb_oasis_int(hm_index[result & slot_mask])

    item_map_ja_offsets[n_unique_areaperils] = n_entries

    return (item_map_ja_areaperil_ids, item_map_ja_offsets,
            item_map_ja_mixed_cdf_group_idxs, item_map_ja_mixed_cdf_group_areaperil_idxs,
            mixed_cdf_group_areaperil_ja_areaperil_agg_vuln_idxs,
            vuln_table, vuln_key_table[:hm_info[HM_INFO_N_VALID]],
            areaperil_agg_vuln_idx_ja_offsets[:n_agg_vuln_groups + 1],
            areaperil_agg_vuln_idx_ja_data[:ja_ptr],
            areaperil_agg_vuln_idx_ja_areaperil_ids[:ja_ptr])


@nb.njit(cache=True)
def _normalised_member_weights(agg_offsets, agg_weights, out):
    """Each aggregate block's member weights over their positive total, or equal when none is positive."""
    for block in range(agg_offsets.shape[0] - 1):
        total = 0.
        for m in range(agg_offsets[block], agg_offsets[block + 1]):
            if agg_weights[m] > 0:
                total += agg_weights[m]
        n_members = agg_offsets[block + 1] - agg_offsets[block]
        for m in range(agg_offsets[block], agg_offsets[block + 1]):
            if total > 0:
                out[m] = agg_weights[m] / total if agg_weights[m] > 0 else 0.
            else:
                out[m] = 1. / n_members


def build_vuln_member_blocks(n_vulns, vuln_idx_to_cond_idx, areaperil_agg_vuln_idx_ja_offsets, areaperil_agg_vuln_idx_ja_data,
                             mixed_cdf_group_areaperil_ja_agg_blocks, mixed_cdf_groups, mixed_cdf_group_areaperil_ja_offsets):
    """Give every group areaperil the vulnerabilities its damage cdf is a weighted sum of.

    An aggregate vulnerability is a weighted sum of member vulnerabilities, with weights that
    depend on the areaperil; any other vulnerability is the one-member case of weight 1. Block
    ``v`` for ``v < n_vulns`` is that single member, so an ordinary group areaperil's block is its
    vulnerability index, and the aggregate blocks follow. Weights are normalised here: the members'
    positive weights over their total, or equal weights when none is positive.

    A member's row is its row in the cdf table it is read from: the vulnerability index in
    ``vuln_cdf``, or, for a conditional vulnerability (only ever a dependent's), its row in
    ``cond_cdf``.

    Args:
        n_vulns (int): number of dense vulnerability indices.
        vuln_idx_to_cond_idx (np.array[int64]): dense vulnerability index -> conditional row, or -1.
        areaperil_agg_vuln_idx_ja_offsets (np.array[oasis_int]): aggregate blocks' member offsets.
        areaperil_agg_vuln_idx_ja_data (np.array[agg_vuln_idx_weight_dtype]): (vuln_idx, weight) per member.
        mixed_cdf_group_areaperil_ja_agg_blocks (np.array[oasis_int]): aggregate block per group
            areaperil, -1 when its vulnerability is not aggregate.
        mixed_cdf_groups (np.ndarray[mixed_cdf_group_dtype]): with 'vulnerability_idx' filled in.
        mixed_cdf_group_areaperil_ja_offsets (np.array[group_areaperil_int]): per group, its group areaperils.

    Returns:
        tuple: ``vuln_member_ja_offsets``, ``vuln_member_ja_rows`` (int32), ``vuln_member_ja_weights``
        (float64), and ``mixed_cdf_group_areaperil_ja_member_blocks`` (int32, per group areaperil).
    """
    n_agg_blocks = areaperil_agg_vuln_idx_ja_offsets.shape[0] - 1
    single_rows = np.arange(n_vulns, dtype=np.int64)
    single_rows = np.where(vuln_idx_to_cond_idx >= 0, vuln_idx_to_cond_idx, single_rows)
    agg_weights = np.empty(areaperil_agg_vuln_idx_ja_data.shape[0], dtype=np.float64)
    _normalised_member_weights(areaperil_agg_vuln_idx_ja_offsets, areaperil_agg_vuln_idx_ja_data['weight'].astype(np.float64),
                               agg_weights)
    vuln_member_ja_offsets = np.concatenate([np.arange(n_vulns, dtype=oasis_int),
                                             (n_vulns + areaperil_agg_vuln_idx_ja_offsets[:n_agg_blocks + 1]).astype(oasis_int)])
    vuln_member_ja_rows = np.concatenate([single_rows, areaperil_agg_vuln_idx_ja_data['vuln_idx']]).astype(np.int32)
    vuln_member_ja_weights = np.concatenate([np.ones(n_vulns, dtype=np.float64), agg_weights])
    mixed_cdf_group_areaperil_ja_member_blocks = np.empty(mixed_cdf_group_areaperil_ja_agg_blocks.shape[0], dtype=np.int32)
    _fill_member_blocks(n_vulns, mixed_cdf_group_areaperil_ja_agg_blocks, mixed_cdf_groups['vulnerability_idx'],
                        mixed_cdf_group_areaperil_ja_offsets, mixed_cdf_group_areaperil_ja_member_blocks)
    return vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights, mixed_cdf_group_areaperil_ja_member_blocks


@nb.njit(cache=True)
def _fill_member_blocks(n_vulns, agg_blocks, group_vulnerability_idx, group_offsets, member_blocks):
    """Each group areaperil's member block: its aggregate block after the single ones, else its group's vulnerability index.

    A loop, group by group, as the vectorised form holds three temporaries the size of the result.
    """
    for g in range(group_offsets.shape[0] - 1):
        for e in range(group_offsets[g], group_offsets[g + 1]):
            block = agg_blocks[e]
            member_blocks[e] = n_vulns + block if block >= 0 else group_vulnerability_idx[g]


def item_is_aggregate_vuln(item_mixed_cdf_groups, mixed_cdf_group_areaperil_ja_offsets, group_areaperil_is_aggregate):
    """Per item, whether its vulnerability is aggregate.

    Being aggregate is a property of the vulnerability, so all of a group's group areaperils agree
    and the first one is read. An item with no group areaperil (K = 0: every placement of its
    blended areaperil uncovered) is never computed, and reads as not aggregate.
    """
    is_aggregate = np.zeros(mixed_cdf_group_areaperil_ja_offsets.shape[0] - 1, dtype=bool)
    has_areaperil = mixed_cdf_group_areaperil_ja_offsets[1:] > mixed_cdf_group_areaperil_ja_offsets[:-1]
    is_aggregate[has_areaperil] = group_areaperil_is_aggregate[mixed_cdf_group_areaperil_ja_offsets[:-1][has_areaperil]]
    return is_aggregate[item_mixed_cdf_groups]


def item_is_computed(item_mixed_cdf_groups, mixed_cdf_group_areaperil_ja_offsets):
    """Per item, whether it reads any areaperil; one that reads none (every placement uncovered) is never computed."""
    return (np.diff(mixed_cdf_group_areaperil_ja_offsets) > 0)[item_mixed_cdf_groups]


def get_dynamic_footprint_adjustments(input_path):
    """Generate intensity adjustment array for dynamic footprint models.

    Args:
        input_path (str): location of the generated adjustments file.

    Returns:
        numpy array with itemid and adjustment factors
    """
    adjustments_fn = os.path.join(input_path, 'item_adjustments.csv')
    if os.path.isfile(adjustments_fn):
        adjustments_tb = np.loadtxt(adjustments_fn, dtype=ItemAdjustment, delimiter=",", skiprows=1, ndmin=1)
    else:  # Fall back to the items file (items.bin or items.csv) with zero adjustments.
        items_tb = read_items(input_path)
        adjustments_tb = np.zeros(len(items_tb), dtype=ItemAdjustment)
        adjustments_tb['item_id'] = items_tb['item_id']

    return adjustments_tb


def get_peril_id(input_path):
    """Get peril_id associated with item_id

    Args:
        input_path (str): The directory path where the 'gul_summary_map.csv' file is located.

    Returns:
        np.ndarray: A structured NumPy array with the following fields:
            - 'item_id' (oasis_int): The item ID as an integer.
            - 'peril_id' (oasis_int): The encoded peril ID as an integer.
    """
    from oasislmf.pytools.common.data import load_as_ndarray

    read_dtype = np.dtype([('item_id', oasis_int), ('peril_id', 'U3')])
    raw = load_as_ndarray(input_path, 'gul_summary_map', read_dtype,
                          col_map={'item_id': 'item_id', 'peril_id': 'peril_id'})

    result = np.empty(len(raw), dtype=np.dtype([('item_id', oasis_int), ('peril_id', oasis_int)]))
    result['item_id'] = raw['item_id']
    result['peril_id'] = np.vectorize(encode_peril_id)(raw['peril_id'])

    return result
