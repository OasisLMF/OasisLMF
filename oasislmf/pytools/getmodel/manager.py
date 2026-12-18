"""This file is the entry point for the python get model command for the package

TODO: use selector and select for output
"""
import atexit
import json
import logging
import os
import sys
from contextlib import ExitStack

import numba as nb
import numpy as np
import pandas as pd


from oasislmf.pytools.common.hashmap import (
    init_dict as hm_init_dict, unpack as hm_unpack, rehash as hm_rehash,
    _try_add_key as hm_try_add_key, _find_key as hm_find_key,
    i_add_key_fail as hm_i_add_key_fail,
    NOT_FOUND as HM_NOT_FOUND, HM_INFO_N_VALID,
)

from oasis_data_manager.df_reader.config import get_df_reader, clean_config, InputReaderConfig
from oasis_data_manager.filestore.backends.base import BaseStorage
from oasis_data_manager.filestore.config import get_storage_from_config_path
from oasislmf.pytools.common.event_stream import PIPE_CAPACITY
from oasislmf.utils.data import validate_vulnerability_replacements, analysis_settings_loader
from oasislmf.pytools.common.data import (
    isin_sorted, unique_sorted,
    conditionalvulnerability_dtype, conditionalvulnerability_headers,
    areaperil_int, areaperil_int_size, nb_areaperil_int,
    oasis_float, oasis_float_size,
    oasis_int, oasis_int_size,
    damagebin_dtype, items_dtype,
    vulnerability_dtype, vulnerability_bin_header_type, memmap_or_empty,
)
from oasislmf.pytools.common.id_index import (
    build as id_index_build,
    get_idx_from as id_index_get_idx_from,
    NOT_FOUND as ID_INDEX_NOT_FOUND,
)
from oasislmf.pytools.common.blended_areaperil import build_blended_areaperils, read_blended_areaperil
from oasislmf.pytools.common.damage_cdf import add_cdf_row, add_no_loss_mass, convolve_damage_cdf, pdf_to_cdf
from oasislmf.pytools.data_layer.footprint_layer import FootprintLayerClient
from oasislmf.pytools.getmodel.common import (
    Index_type, zvulnerability_filename, zvulnerability_index_filename,
    VulnerabilityIndex_dtype, VulnerabilityRow_dtype, vuln_offset, decompress_vuln_block, incomplete_zvuln_pair_msg,
    intensity_bin_is_bad, bad_intensity_bin_message,
)
from oasislmf.pytools.getmodel.footprint import Footprint
from oasislmf.pytools.utils import redirect_logging
from oasislmf.utils.ping import oasis_ping_progress
from oasislmf.utils.exceptions import OasisException

from .vulnerability import vulnerability_dataset, parquetvulnerability_meta_filename
from ..common.data import null_index

logger = logging.getLogger(__name__)

buff_size = PIPE_CAPACITY

buff_int_size = buff_size // oasis_int_size

areaperil_int_relative_size = areaperil_int_size // oasis_int_size
oasis_float_relative_size = oasis_float_size // oasis_int_size
results_relative_size = 2 * oasis_float_relative_size

# What reads an (areaperil, vulnerability) pair's cdf: an item using that areaperil directly, the
# blended areaperils whose placements fall on it, or both. A pair only a blend reads is computed but
# not streamed: its cdf is kept for the event and mixed into the blended areaperil's.
PAIR_DIRECT = np.int8(1)
PAIR_FEEDS_BLEND = np.int8(2)

VulnerabilityIndex = nb.from_dtype(VulnerabilityIndex_dtype)
VulnerabilityRow = nb.from_dtype(VulnerabilityRow_dtype)


@nb.njit(cache=True)
def load_areaperil_id_u4(int32_mv, cursor, areaperil_id):
    int32_mv[cursor] = areaperil_id.view('i4')
    return cursor + 1


@nb.njit(cache=True)
def load_areaperil_id_u8(int32_mv, cursor, areaperil_id):
    int32_mv[cursor: cursor + 1] = areaperil_id.view('i4')
    return cursor + 2


if areaperil_int == 'u4':
    load_areaperil_id = load_areaperil_id_u4
elif areaperil_int == 'u8':
    load_areaperil_id = load_areaperil_id_u8
else:
    raise Exception(f"AREAPERIL_TYPE {areaperil_int} is not implemented choose u4 or u8")


@nb.njit(cache=True)
def load_items(items):
    """Processes pre-sorted, pre-filtered items extracting vulnerability metadata.

    Items must be sorted by (areaperil_id, vulnerability_id) before calling.

    Args:
        items (np.ndarray[items_dtype]): sorted items array

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: vuln_map (packed
            hashmap), vuln_map_keys, unique_areaperil_ids (sorted),
            areaperil_to_vulns_idx_array, areaperil_to_vulns
    """
    # Collect unique vuln_ids via hashmap
    max_vulns = max(items.shape[0], 1)
    vuln_key_table = np.empty(max_vulns, dtype=np.int32)
    vuln_table = hm_init_dict(max_vulns)
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_table)

    # Pass 1: count unique areaperil_ids and unique (areaperil_id, vuln_id) pairs
    n_areaperils = 0
    n_pairs = 0
    prev_ap = nb_areaperil_int(0)
    prev_vuln = np.int32(-1)

    for i in range(items.shape[0]):
        ap = items[i]['areaperil_id']
        vuln = items[i]['vulnerability_id']

        if ap != prev_ap:
            n_areaperils += 1
            prev_ap = ap
            prev_vuln = np.int32(-1)

        if vuln != prev_vuln:
            n_pairs += 1
            prev_vuln = vuln

        # Insert vuln_id into hashmap (table pre-sized to fit all items)
        result = hm_try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vuln)
        while result == hm_i_add_key_fail:
            vuln_table = hm_rehash(vuln_table, vuln_key_table)
            hm_info, hm_lookup, hm_index = hm_unpack(vuln_table)
            result = hm_try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vuln)

    vuln_map_keys = vuln_key_table[:hm_info[HM_INFO_N_VALID]]

    # Pass 2: build output arrays
    unique_areaperil_ids = np.empty(n_areaperils, dtype=areaperil_int)
    areaperil_to_vulns_idx_array = np.empty(n_areaperils, dtype=Index_type)
    areaperil_to_vulns = np.empty(n_pairs, dtype=np.int32)

    ap_i = 0
    vuln_i = 0
    prev_ap = nb_areaperil_int(0)
    prev_vuln = np.int32(-1)

    for i in range(items.shape[0]):
        ap = items[i]['areaperil_id']
        vuln = items[i]['vulnerability_id']

        if ap != prev_ap:
            if prev_ap != nb_areaperil_int(0):
                areaperil_to_vulns_idx_array[ap_i - 1]['end'] = vuln_i
            unique_areaperil_ids[ap_i] = ap
            areaperil_to_vulns_idx_array[ap_i]['start'] = vuln_i
            ap_i += 1
            prev_ap = ap
            prev_vuln = np.int32(-1)

        if vuln != prev_vuln:
            areaperil_to_vulns[vuln_i] = vuln
            vuln_i += 1
            prev_vuln = vuln

    if ap_i > 0:
        areaperil_to_vulns_idx_array[ap_i - 1]['end'] = vuln_i

    return vuln_table, vuln_map_keys, unique_areaperil_ids, areaperil_to_vulns_idx_array, areaperil_to_vulns


def get_items(input_path, ignore_file_type=set(), valid_area_peril_id=None, model_storage=None):
    """Loads the items from the items file.

    Args:
        input_path (str): the path pointing to the file
        ignore_file_type (set(str)): file extension to ignore when loading
        valid_area_peril_id (np.ndarray): array of area_peril_id to include (if None, all are included)
        model_storage (BaseStorage, optional): the model data, to read the rows of the blended areaperil
            table these items read. None reads no blend table.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]: vuln_map
            (packed hashmap), vuln_map_keys, areaperil_id_ind (id_index),
            areaperil_to_vulns_idx_array, areaperil_to_vulns, unique_areaperil_ids, and the blended
            cdf structures (see ``expand_blended_items``)
    """
    input_files = set(os.listdir(input_path))
    if "items.bin" in input_files and "bin" not in ignore_file_type:
        logger.debug(f"loading {os.path.join(input_path, 'items.bin')}")
        items = np.fromfile(os.path.join(input_path, "items.bin"), dtype=items_dtype)
    elif "items.csv" in input_files and "csv" not in ignore_file_type:
        logger.debug(f"loading {os.path.join(input_path, 'items.csv')}")
        items = np.loadtxt(os.path.join(input_path, "items.csv"), dtype=items_dtype, delimiter=",", skiprows=1, ndmin=1)
    else:
        raise FileNotFoundError(f'items file not found at {input_path}')

    if valid_area_peril_id is not None:
        items = items[isin_sorted(items['areaperil_id'], valid_area_peril_id)]

    # a blended item gets the mixture of its areaperils' cdfs, so their pairs are computed too
    blend = None if model_storage is None else read_blended_areaperil(
        model_storage, ignore_file_type, blended_areaperil_ids=items['areaperil_id'])
    items, direct_items, blended_items, blended = expand_blended_items(items, blend)
    items = np.sort(items, order=['areaperil_id', 'vulnerability_id'])

    vuln_table, vuln_map_keys, unique_areaperil_ids, areaperil_to_vulns_idx_array, areaperil_to_vulns = load_items(items)

    areaperil_id_ind = id_index_build(unique_areaperil_ids)
    blended_cdfs = link_blended_cdfs(direct_items, blended_items, blended, unique_areaperil_ids,
                                     areaperil_to_vulns_idx_array, areaperil_to_vulns)

    return (vuln_table, vuln_map_keys, areaperil_id_ind, areaperil_to_vulns_idx_array, areaperil_to_vulns,
            unique_areaperil_ids, blended_cdfs)


def expand_blended_items(items, blend):
    """Replace the blended items by the (areaperil, vulnerability) pairs their blended areaperils read.

    gulpy reads one cdf per (areaperil, vulnerability) record, so a blended item gets the cdf of its
    blended areaperil: the mixture of its areaperils' cdfs, built here from the footprint like any
    other. That needs each of those areaperils' cdfs, so the pairs are added to the items getmodel
    computes for, alongside the items that use an areaperil directly. Items sharing a (blended
    areaperil, vulnerability) share its cdf, so they are expanded once.

    Returns:
        tuple: the items to compute for (direct items, plus one row per blended pair; only
        'areaperil_id' and 'vulnerability_id' are meaningful on the added rows), the direct items,
        one blended item per (blended areaperil, vulnerability), and the blended areaperil arrays
        from ``build_blended_areaperils``; (items, items, None, None) when nothing is blended.
    """
    if blend is None:
        return items, items, None, None
    is_blended = isin_sorted(items['areaperil_id'], blend.table['blended_areaperil_id'])
    if not is_blended.any():
        return items, items, None, None
    blended_items = items[is_blended]
    _, first = np.unique(blended_items[['areaperil_id', 'vulnerability_id']], return_index=True)
    blended_items = blended_items[np.sort(first)]
    blended = build_blended_areaperils(blended_items, blend)
    items_blended_idx, ja_offsets, ja_areaperil_ids = blended[0], blended[1], blended[2]
    k = (ja_offsets[items_blended_idx + 1] - ja_offsets[items_blended_idx]).astype(np.int64)
    pair_items = np.zeros(int(k.sum()), dtype=items.dtype)
    owner = np.repeat(np.arange(blended_items.shape[0]), k)
    j = np.arange(pair_items.shape[0]) - np.repeat(np.cumsum(k) - k, k)
    pair_items['areaperil_id'] = ja_areaperil_ids[ja_offsets[items_blended_idx[owner]] + j]
    pair_items['vulnerability_id'] = blended_items['vulnerability_id'][owner]
    logger.info(f"blended areaperils: {blended_items.shape[0]} (blended areaperil, vulnerability) read {int(k.sum())} "
                "(areaperil, vulnerability) pairs")
    return np.concatenate([items[~is_blended], pair_items]), items[~is_blended], blended_items, blended


def link_blended_cdfs(direct_items, blended_items, blended, unique_areaperil_ids, areaperil_to_vulns_idx_array, areaperil_to_vulns):
    """Index the blended cdfs getmodel streams against the (areaperil, vulnerability) pairs it computes.

    One blended cdf is streamed per (blended areaperil, vulnerability) its items use, mixed from
    the cdfs of that blended areaperil's areaperils for the same vulnerability.

    Returns:
        dict: ``pair_use`` (per pair: PAIR_DIRECT and/or PAIR_FEEDS_BLEND); per blended cdf its
        ``blended_cdf_areaperil_ids`` and ``blended_cdf_vuln_ids`` (raw ids, converted to dense
        indices with the others), with ``blended_cdf_ja_offsets`` / ``_ja_pair_idxs`` /
        ``_ja_probabilities`` listing the pairs it mixes; and ``pair_to_blended_cdf_ja_offsets`` /
        ``_ja_idxs``, the blended cdfs each pair feeds. A blended cdf with no pair (all its
        placements uncovered) is never streamed, so its items lose nothing.
    """
    n_pairs = areaperil_to_vulns.shape[0]
    pair_areaperil_ids = np.repeat(unique_areaperil_ids,
                                   areaperil_to_vulns_idx_array['end'] - areaperil_to_vulns_idx_array['start'])
    pairs = pd.DataFrame({'areaperil_id': pair_areaperil_ids, 'vulnerability_id': areaperil_to_vulns,
                          'pair_idx': np.arange(n_pairs)})
    pair_use = np.zeros(n_pairs, dtype=np.int8)
    empty_int = np.zeros(0, dtype=np.int64)
    if blended_items is None:
        pair_use[:] = PAIR_DIRECT
        return {'pair_use': pair_use, 'blended_cdf_areaperil_ids': np.zeros(0, dtype=areaperil_int),
                'blended_cdf_vuln_ids': np.zeros(0, dtype=np.int32), 'blended_cdf_ja_offsets': np.zeros(1, dtype=np.int64),
                'blended_cdf_ja_pair_idxs': empty_int, 'blended_cdf_ja_probabilities': np.zeros(0, dtype=np.float64),
                'pair_to_blended_cdf_ja_offsets': np.zeros(n_pairs + 1, dtype=np.int64), 'pair_to_blended_cdf_ja_idxs': empty_int}

    direct = pd.DataFrame({'areaperil_id': direct_items['areaperil_id'], 'vulnerability_id': direct_items['vulnerability_id']})
    pair_use[pairs.merge(direct.drop_duplicates(), on=['areaperil_id', 'vulnerability_id'])['pair_idx'].to_numpy()] |= PAIR_DIRECT

    items_blended_idx, ja_offsets, ja_areaperil_ids, ja_probabilities = blended[0], blended[1], blended[2], blended[3]
    # one blended cdf per blended item: expand_blended_items keeps one per (blended areaperil, vulnerability)
    outputs = pd.DataFrame({'blended_idx': items_blended_idx, 'areaperil_id': blended_items['areaperil_id'],
                            'vulnerability_id': blended_items['vulnerability_id']}).sort_values(
        ['areaperil_id', 'vulnerability_id']).reset_index(drop=True)
    output_blended_idx = outputs['blended_idx'].to_numpy()
    k = (ja_offsets[output_blended_idx + 1] - ja_offsets[output_blended_idx]).astype(np.int64)
    blended_cdf_ja_offsets = np.zeros(outputs.shape[0] + 1, dtype=np.int64)
    np.cumsum(k, out=blended_cdf_ja_offsets[1:])
    owner = np.repeat(np.arange(outputs.shape[0]), k)
    j = np.arange(int(k.sum())) - blended_cdf_ja_offsets[owner]
    flat = ja_offsets[output_blended_idx[owner]] + j
    components = pd.DataFrame({'areaperil_id': ja_areaperil_ids[flat],
                               'vulnerability_id': outputs['vulnerability_id'].to_numpy()[owner]})
    blended_cdf_ja_pair_idxs = components.merge(pairs, on=['areaperil_id', 'vulnerability_id'], how='left')['pair_idx'].to_numpy()
    pair_use[blended_cdf_ja_pair_idxs] |= PAIR_FEEDS_BLEND

    # the reverse: the blended cdfs each pair feeds, so an event only mixes the ones it touched
    order = np.argsort(blended_cdf_ja_pair_idxs, kind='stable')
    pair_to_blended_cdf_ja_offsets = np.zeros(n_pairs + 1, dtype=np.int64)
    np.cumsum(np.bincount(blended_cdf_ja_pair_idxs, minlength=n_pairs), out=pair_to_blended_cdf_ja_offsets[1:])
    return {'pair_use': pair_use,
            'blended_cdf_areaperil_ids': outputs['areaperil_id'].to_numpy().astype(areaperil_int),
            'blended_cdf_vuln_ids': outputs['vulnerability_id'].to_numpy().astype(np.int32),
            'blended_cdf_ja_offsets': blended_cdf_ja_offsets,
            'blended_cdf_ja_pair_idxs': blended_cdf_ja_pair_idxs.astype(np.int64),
            'blended_cdf_ja_probabilities': ja_probabilities[flat].astype(np.float64),
            'pair_to_blended_cdf_ja_offsets': pair_to_blended_cdf_ja_offsets,
            'pair_to_blended_cdf_ja_idxs': owner[order].astype(np.int64)}


def get_intensity_bin_dict(input_path):
    """Loads the intensity bin dictionary file and creates arrays to map intensities to bins.
    Used in the dynamic footprint generation as intensities can be adjusted for defences at runtime.

    Args:
        input_path (str): the path pointing to the file

    Returns:
        Tuple[np.array[int32], np.array[int32, 2d]]: intensity_bin_peril_ids, a 1-d array of
            unique encoded peril_ids (length n_perils), and intensity_bins, a 2-d array of shape
            (n_perils, max_intensity + 1) mapping [peril_idx, intensity_value] ->
            intensity_bin_id. Slots not present in the CSV are pre-filled with the fallback bin
            for intensity=0 of that peril, except those above the peril's largest intensity, which
            take its bin: the last intensity of the table stands for that much or more.
    """
    input_files = set(os.listdir(input_path))
    if "intensity_bin_dict.csv" not in input_files:
        raise FileNotFoundError(f'intensity_bin_dict file not found at {input_path}')

    logger.debug(f"loading {os.path.join(input_path, 'intensity_bin_dict.csv')}")
    data = pd.read_csv(os.path.join(input_path, "intensity_bin_dict.csv"))
    data = data[['peril_id', 'intensity', 'intensity_bin']]
    data['peril_id'] = data['peril_id'].apply(encode_peril_id)
    data = data.to_records(index=False).tolist()
    data = np.array(data, dtype=np.int32)

    # unique peril_ids (typically 1-3)
    unique_perils = np.unique(data[:, 0])
    n_perils = len(unique_perils)
    max_intensity = int(data[:, 1].max())

    # build peril_id -> peril_idx mapping (small linear scan is fine)
    intensity_bin_peril_ids = unique_perils.astype(np.int32)

    # allocate and pre-fill with fallback (bin for intensity=0 per peril)
    intensity_bins = np.zeros((n_perils, max_intensity + 1), dtype=np.int32)
    for d in data:
        peril_id, intensity_val, bin_id = d[0], d[1], d[2]
        peril_idx = np.searchsorted(intensity_bin_peril_ids, peril_id)
        intensity_bins[peril_idx, intensity_val] = bin_id

    # pre-fill missing slots with the fallback value (bin for intensity=0), and those above a
    # peril's largest intensity with its bin, as gulmc clamps any larger intensity to the last slot
    for pi in range(n_perils):
        fallback = intensity_bins[pi, 0]
        peril_max = int(data[data[:, 0] == intensity_bin_peril_ids[pi], 1].max())
        for i in range(max_intensity + 1):
            if intensity_bins[pi, i] == 0 and i != 0:
                intensity_bins[pi, i] = fallback if i < peril_max else intensity_bins[pi, peril_max]

    return intensity_bin_peril_ids, intensity_bins


def encode_peril_id(peril_id):
    """Encode a string to an integer.

    Args:
        peril_id (str): 3-digit Oasis peril code (also works with numeric codes).

    Returns:
        int: The encoded peril_id.
    """
    return sum(ord(c) << (8 * i) for i, c in enumerate(str(peril_id).upper()))


@nb.njit(cache=True)
def load_vuln_probability(vuln_array, vuln, vuln_id):
    if vuln_array.shape[0] < vuln['damage_bin_id']:
        raise Exception("vulnerability_id", vuln_id, "has damage_bin_id bigger that expected maximum")
    if vuln['damage_bin_id'] < 1 or vuln['intensity_bin_id'] < 1:
        raise Exception("vulnerability_id", vuln_id, "has a damage_bin_id or intensity_bin_id lower than 1")
    if vuln['intensity_bin_id'] <= vuln_array.shape[1]:  # intensity in vulnerability curve but not in the footprint, we can ignore
        vuln_array[vuln['damage_bin_id'] - 1, vuln['intensity_bin_id'] - 1] = vuln['probability']


@nb.njit(cache=True)
def load_vulns_bin_idx(vulns_bin, vulns_idx_bin, vuln_map, vuln_map_keys,
                       num_damage_bins, num_intensity_bins, rowsize):
    """Loads the vulnerability binary index file.

    Args:
        vulns_bin (List[VulnerabilityRow]): vulnerability data from the vulnerability file
        vulns_idx_bin (List[VulnerabilityIndex]): vulnerability index data from the vulnerability idx file
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids (hashmap keys)
        num_damage_bins (int): number of damage bins in the data
        num_intensity_bins (int): the number of intensity bins
        rowsize (int): size in bytes of one vulnerability row, used to turn the byte offsets held
            in the idx file into row indices

    Returns:
        Tuple[np.ndarray, np.ndarray]: vulnerability data grouped by intensity bin and damage bin,
            and the vulnerability id held at each dense index
    """
    n_vulns = len(vuln_map_keys)
    vuln_array = np.zeros((n_vulns, num_damage_bins, num_intensity_bins), dtype=oasis_float)
    vuln_ids = np.full(n_vulns, null_index)
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)
    for idx_i in range(vulns_idx_bin.shape[0]):
        vuln_idx = vulns_idx_bin[idx_i]
        slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, vuln_idx['vulnerability_id'])
        if slot != HM_NOT_FOUND:
            dense_i = hm_index[slot]
            vuln_ids[dense_i] = vuln_idx['vulnerability_id']
            cur_vuln_array = vuln_array[dense_i]
            start = (vuln_idx['offset'] - vuln_offset) // rowsize
            end = start + vuln_idx['size'] // rowsize
            for vuln_i in range(start, end):
                vuln = vulns_bin[vuln_i]
                load_vuln_probability(cur_vuln_array, vuln, vuln_idx['vulnerability_id'])

    return vuln_array, vuln_ids


@nb.njit(cache=True)
def load_vulns_bin_idx_adjusted(vulns_bin, vulns_idx_bin, vuln_map, vuln_map_keys,
                                num_damage_bins, num_intensity_bins, rowsize, adj_vuln_data=None):
    """Loads the vulnerability binary index file, prioritizing the data in the adjustments file over the data in the
    vulnerability file.

    Args:
        vulns_bin (List[VulnerabilityRow]): vulnerability data from the vulnerability file
        vulns_idx_bin (List[VulnerabilityIndex]): vulnerability index data from the vulnerability idx file
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids (hashmap keys)
        num_damage_bins (int): number of damage bins in the data
        num_intensity_bins (int): the number of intensity bins
        rowsize (int): size in bytes of one vulnerability row, used to turn the byte offsets held
            in the idx file into row indices
        adj_vuln_data (List[vulnerability_dtype]): vulnerability adjustment data, sorted by vuln_id

    Returns:
        Tuple[np.ndarray, np.ndarray]: vulnerability data grouped by intensity bin and damage bin,
            and the vulnerability id held at each dense index
    """
    n_vulns = len(vuln_map_keys)
    vuln_array = np.zeros((n_vulns, num_damage_bins, num_intensity_bins), dtype=oasis_float)
    vuln_ids = np.full(n_vulns, null_index)
    adj_vuln_index = 0
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)

    for idx_i in range(vulns_idx_bin.shape[0]):
        vuln_idx = vulns_idx_bin[idx_i]
        vuln_id = vuln_idx['vulnerability_id']

        # Check if current vulnerability id is in the adjustment data
        while adj_vuln_data is not None and adj_vuln_index < len(adj_vuln_data) and adj_vuln_data[adj_vuln_index]['vulnerability_id'] < vuln_id:
            adj_vuln_index += 1

        slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, vuln_id)
        if slot != HM_NOT_FOUND:
            dense_i = hm_index[slot]
            vuln_ids[dense_i] = vuln_id
            cur_vuln_array = vuln_array[dense_i]
            start = (vuln_idx['offset'] - vuln_offset) // rowsize
            end = start + vuln_idx['size'] // rowsize

            # Apply data from vulns_bin or adj_vuln_data
            for vuln_i in range(start, end):
                if (adj_vuln_data is not None and adj_vuln_index < len(adj_vuln_data) and adj_vuln_data[adj_vuln_index]['vulnerability_id'] == vuln_id):
                    load_vuln_probability(cur_vuln_array, adj_vuln_data[adj_vuln_index], vuln_id)
                    adj_vuln_index += 1
                else:
                    load_vuln_probability(cur_vuln_array, vulns_bin[vuln_i], vuln_id)

    # Add remaining adj_vuln_data
    while adj_vuln_data is not None and adj_vuln_index < len(adj_vuln_data):
        adj_vuln = adj_vuln_data[adj_vuln_index]
        vuln_id = adj_vuln['vulnerability_id']
        slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, vuln_id)
        if slot != HM_NOT_FOUND:
            dense_i = hm_index[slot]
            load_vuln_probability(vuln_array[dense_i], adj_vuln, vuln_id)
        adj_vuln_index += 1

    return vuln_array, vuln_ids


@nb.njit(cache=True)
def load_vulns_bin(vulns_bin, vuln_map, vuln_map_keys, num_damage_bins, num_intensity_bins):
    """Loads the vulnerability data grouped by the intensity and damage bins.

    Args:
        vulns_bin (List[Vulnerability]): vulnerability data from the vulnerability file
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids (hashmap keys)
        num_damage_bins (int): number of damage bins in the data
        num_intensity_bins (int): the number of intensity bins

    Returns:
        Tuple[np.ndarray, np.ndarray]: vulnerability data grouped by intensity bin and damage bin,
            and the vulnerability id held at each dense index
    """
    n_vulns = len(vuln_map_keys)
    vuln_array = np.zeros((n_vulns, num_damage_bins, num_intensity_bins), dtype=oasis_float)
    vuln_ids = np.full(n_vulns, null_index)
    cur_vulnerability_id = -1
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)

    for vuln_i in range(vulns_bin.shape[0]):
        vuln = vulns_bin[vuln_i]
        if vuln['vulnerability_id'] != cur_vulnerability_id:
            slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, vuln['vulnerability_id'])
            if slot != HM_NOT_FOUND:
                dense_i = hm_index[slot]
                cur_vulnerability_id = vuln['vulnerability_id']
                vuln_ids[dense_i] = cur_vulnerability_id
                cur_vuln_array = vuln_array[dense_i]
            else:
                cur_vulnerability_id = -1
        if cur_vulnerability_id != -1:
            load_vuln_probability(cur_vuln_array, vuln, cur_vulnerability_id)

    return vuln_array, vuln_ids


@nb.njit(cache=True)
def load_vulns_bin_adjusted(vulns_bin, vuln_map, vuln_map_keys, num_damage_bins, num_intensity_bins, adj_vuln_data=None):
    """Loads the vulnerability data grouped by the intensity and damage bins, prioritizing the data
    in the adjustments file over the data in the vulnerability file.

    Args:
        vulns_bin (List[Vulnerability]): vulnerability data from the vulnerability file
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids (hashmap keys)
        num_damage_bins (int): number of damage bins in the data
        num_intensity_bins (int): the number of intensity bins
        adj_vuln_data (List[vulnerability_dtype]): vulnerability adjustment data, sorted by vuln_id

    Returns:
        Tuple[np.ndarray, np.ndarray]: vulnerability data grouped by intensity bin and damage bin,
            and the vulnerability id held at each dense index
    """
    n_vulns = len(vuln_map_keys)
    vuln_array = np.zeros((n_vulns, num_damage_bins, num_intensity_bins), dtype=oasis_float)
    vuln_ids = np.full(n_vulns, null_index)
    ids_to_replace = set()
    adj_vuln_index = 0
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)

    # Create list of ids to replace if adj_vuln_data is provided
    if adj_vuln_data is not None:
        for adj_vuln in adj_vuln_data:
            ids_to_replace.add(adj_vuln['vulnerability_id'])

    vuln_i = 0

    while vuln_i < len(vulns_bin):
        vuln = vulns_bin[vuln_i]
        vuln_id = vuln['vulnerability_id']
        slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, vuln_id)
        if slot != HM_NOT_FOUND:
            dense_i = hm_index[slot]
            vuln_ids[dense_i] = vuln_id
            if vuln_id in ids_to_replace:
                # Advance to current vuln_id
                while adj_vuln_index < len(adj_vuln_data) and adj_vuln_data[adj_vuln_index]['vulnerability_id'] < vuln_id:
                    adj_vuln_index += 1
                # process current vuln_id
                while adj_vuln_index < len(adj_vuln_data) and adj_vuln_data[adj_vuln_index]['vulnerability_id'] == vuln_id:
                    load_vuln_probability(vuln_array[dense_i], adj_vuln_data[adj_vuln_index], vuln_id)
                    adj_vuln_index += 1
                # Skip remaining vulns_bin entries with the same vulnerability_id
                while vuln_i < len(vulns_bin) and vulns_bin[vuln_i]['vulnerability_id'] == vuln_id:
                    vuln_i += 1
                continue
            else:
                # Use data from vulns_bin
                load_vuln_probability(vuln_array[dense_i], vuln, vuln_id)
        vuln_i += 1
    return vuln_array, vuln_ids


@nb.njit(cache=True)
def update_vuln_array_with_adj_data(vuln_array, vuln_map, vuln_map_keys, adj_vuln_data):
    """Update the vulnerability array with adjustment data (used for parquet loading).

    Args:
        vuln_array (3D array): The vulnerability data array.
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index.
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids (hashmap keys).
        adj_vuln_data (List[vulnerability_dtype]): The vulnerability adjustment data.

    Returns:
        3D array: The updated vulnerability data array.
    """
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)
    for adj_vuln in adj_vuln_data:
        vuln_id = adj_vuln['vulnerability_id']
        slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, vuln_id)
        if slot != HM_NOT_FOUND:
            dense_i = hm_index[slot]
            load_vuln_probability(vuln_array[dense_i], adj_vuln, vuln_id)
    return vuln_array


def decompress_vulns_bin_idx(storage, bin_filename, vulns_idx_bin, vuln_ids_set):
    """Decompresses the vulnerabilities needed for the run from a zipped vulnerability file.

    Each idx entry points to one zlib-compressed block of VulnerabilityRow, with `size` the
    compressed length and `original_size` the uncompressed one. Only the blocks of vulnerabilities in
    vuln_ids_set are decompressed, into one contiguous buffer laid out as an uncompressed
    vulnerability file, so the result can be passed straight to load_vulns_bin_idx(_adjusted).

    Args:
        storage (BaseStorage): the storage manager for fetching model data
        bin_filename (str): name of the zipped vulnerability bin file
        vulns_idx_bin (np.ndarray[VulnerabilityIndex]): index data from the zipped idx file
        vuln_ids_set (set): vulnerability ids needed for the run

    Returns:
        Tuple[np.ndarray, np.ndarray]: decompressed vulnerability rows, and the index pointing into
            them (offsets past a header of vuln_offset bytes, sizes uncompressed)
    """
    keep = isin_sorted(vulns_idx_bin['vulnerability_id'], np.fromiter(vuln_ids_set, dtype=np.int32, count=len(vuln_ids_set)))
    needed_idx = np.array(vulns_idx_bin[keep], dtype=VulnerabilityIndex_dtype)
    vulns_bin = np.empty(int(needed_idx['original_size'].sum()) // VulnerabilityRow_dtype.itemsize,
                         dtype=VulnerabilityRow_dtype)
    vulns_bin_bytes = vulns_bin.view(np.uint8)

    out_offset = 0
    # with_fileno downloads the file to local disk once up front (unlike storage.open, which on
    # a remote backend issues a separate HTTP range request per seek+read below -- one per needed
    # vulnerability), so every seek/read after this is local.
    with storage.with_fileno(bin_filename) as f:
        bin_mmap = np.memmap(f, dtype=np.uint8, mode='r')
        for i in range(len(needed_idx)):
            data = decompress_vuln_block(bin_mmap, needed_idx[i], bin_filename)
            vulns_bin_bytes[out_offset: out_offset + len(data)] = np.frombuffer(data, dtype=np.uint8)
            needed_idx['offset'][i] = vuln_offset + out_offset
            needed_idx['size'][i] = len(data)
            out_offset += len(data)
    return vulns_bin, needed_idx


def get_vulns(
        storage: BaseStorage, run_dir, vuln_map, vuln_map_keys, num_intensity_bins,
        ignore_file_type=set(), df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
        allow_missing_vuln_ids=None):
    """Loads the vulnerabilities from the file.

    Args:
        storage (BaseStorage): the storage manager for fetching model data
        run_dir (str): the path to the run folder (used to load the analysis settings)
        vuln_map (np.ndarray[uint8]): packed hashmap table mapping vuln_id to dense index
        vuln_map_keys (np.ndarray[int32]): array of unique vulnerability ids (hashmap keys)
        num_intensity_bins (int): the number of intensity bins
        ignore_file_type (set(str)): file extension to ignore when loading
        df_engine (str): the engine to use when loading dataframes
        allow_missing_vuln_ids (Iterable[int], optional): vulnerability ids that may be absent from
            the vulnerability file without raising, because they live in a separate one (the
            conditional_vulnerability transition matrices, whose ids are not in vulnerability.bin)

    Returns:
        Tuple[List[List[float]], np.array[int], int]: vulnerability data, vulnerabilities id,
            number of damage bins
    """
    n_vulns = len(vuln_map_keys)
    input_files = set(storage.listdir())
    vuln_ids_set = set(vuln_map_keys)
    # ids that are allowed to be absent here because they live in a separate file (e.g. the
    # conditional_vulnerability transition matrices, whose ids are not in vulnerability.bin).
    allowed_missing = set() if allow_missing_vuln_ids is None else {int(v) for v in allow_missing_vuln_ids}
    vuln_adj = get_vulnerability_replacements(run_dir, vuln_ids_set)

    if vulnerability_dataset in input_files and "parquet" not in ignore_file_type:
        source_url = storage.get_storage_url(vulnerability_dataset, encode_params=False)[1]
        with storage.open(parquetvulnerability_meta_filename, 'r') as outfile:
            meta_data = json.load(outfile)
        logger.debug(f"loading {source_url}")

        df_reader_config = clean_config(InputReaderConfig(filepath=vulnerability_dataset, engine=df_engine))
        df_reader_config["engine"]["options"]["storage"] = storage
        # A single "in" filter is one is_in call; a clause-per-id OR expression segfaults pyarrow
        # past ~9000 vulnerability ids.
        reader = get_df_reader(df_reader_config, filters=[('vulnerability_id', 'in', vuln_map_keys.tolist())])
        df = reader.as_pandas()
        num_damage_bins = meta_data['num_damage_bins']
        # Reshape into the dimensions the parquet file was actually written with -- its own
        # num_intensity_bins can legitimately be smaller than this run's (footprint-derived) one.
        meta_num_intensity_bins = meta_data['num_intensity_bins']
        vuln_array_parquet_raw = np.vstack(df['vuln_array'].to_numpy()).reshape(len(df['vuln_array']),
                                                                                num_damage_bins,
                                                                                meta_num_intensity_bins)
        if meta_num_intensity_bins == num_intensity_bins:
            vuln_array_parquet = vuln_array_parquet_raw
        else:
            # meta_num_intensity_bins < num_intensity_bins: zero-pad, matching the bin path's own
            # handling of a bin absent from the data. meta_num_intensity_bins > num_intensity_bins
            # means the parquet file has intensity bins this run's footprint doesn't declare; drop
            # them, matching load_vuln_probability, which skips intensity_bin_id > num_intensity_bins.
            n_copy = min(meta_num_intensity_bins, num_intensity_bins)
            vuln_array_parquet = np.zeros((len(df['vuln_array']), num_damage_bins, num_intensity_bins), dtype=oasis_float)
            vuln_array_parquet[:, :, :n_copy] = vuln_array_parquet_raw[:, :, :n_copy]
        parquet_vuln_ids = df['vulnerability_id'].to_numpy()
        missing_vuln_ids = {v for v in vuln_ids_set.difference(parquet_vuln_ids) if int(v) not in allowed_missing}
        if missing_vuln_ids:
            raise Exception(f"Vulnerability_ids {missing_vuln_ids} are missing"
                            f" from {source_url}")
        # Reindex from parquet order to dense index order
        vuln_array = np.zeros((n_vulns, num_damage_bins, num_intensity_bins), dtype=oasis_float)
        hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)
        for i in range(len(parquet_vuln_ids)):
            slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, np.int32(parquet_vuln_ids[i]))
            if slot != HM_NOT_FOUND:
                dense_i = hm_index[slot]
                vuln_array[dense_i] = vuln_array_parquet[i]
        # update vulnerability array with adjustment data if present
        if vuln_adj is not None and len(vuln_adj) > 0:
            vuln_array = update_vuln_array_with_adj_data(vuln_array, vuln_map, vuln_map_keys, vuln_adj)
        vuln_ids = vuln_map_keys.copy()

    else:
        # zipped files use the ktools names (vulnerability.bin.z / vulnerability.idx.z) and take priority
        has_zvuln = (zvulnerability_filename in input_files and zvulnerability_index_filename in input_files
                     and 'bin' not in ignore_file_type and 'idx' not in ignore_file_type)
        incomplete_zvuln = incomplete_zvuln_pair_msg(zvulnerability_filename in input_files,
                                                     zvulnerability_index_filename in input_files)
        if incomplete_zvuln:
            logger.warning(f"{incomplete_zvuln}, ignoring the zipped vulnerability files")
        if has_zvuln or ("vulnerability.bin" in input_files and 'bin' not in ignore_file_type):
            bin_filename, idx_filename = ((zvulnerability_filename, zvulnerability_index_filename) if has_zvuln
                                          else ("vulnerability.bin", "vulnerability.idx"))
            source_url = storage.get_storage_url(bin_filename, encode_params=False)[1]
            logger.debug(f"loading {source_url}")
            with storage.open(bin_filename, 'rb') as f:
                header = np.frombuffer(f.read(8), 'i4')
                num_damage_bins = header[0]

            if has_zvuln or (idx_filename in input_files and 'idx' not in ignore_file_type):
                logger.debug(f"loading {storage.get_storage_url(idx_filename, encode_params=False)[1]}")
                with storage.open(idx_filename) as f:
                    vulns_idx_bin = memmap_or_empty(f, VulnerabilityIndex_dtype)

                # original_size is only set (non-zero) on compressed entries, so a zipped pair is
                # also read correctly when it was written under the uncompressed names
                if len(vulns_idx_bin) and np.any(vulns_idx_bin['original_size'] > 0):
                    vulns_bin, vulns_idx_bin = decompress_vulns_bin_idx(storage, bin_filename, vulns_idx_bin, vuln_ids_set)
                elif len(vulns_idx_bin) == 0:
                    # an empty idx (csvtobin on a header-only csv) has a header-only bin, which np.memmap can't map
                    vulns_bin = np.empty(0, dtype=VulnerabilityRow_dtype)
                else:
                    with storage.open(bin_filename) as f:
                        vulns_bin = np.memmap(f, dtype=VulnerabilityRow, offset=vulnerability_bin_header_type.itemsize, mode='r')

                if vuln_adj is not None and len(vuln_adj) > 0:
                    vuln_array, valid_vuln_ids = load_vulns_bin_idx_adjusted(vulns_bin, vulns_idx_bin, vuln_map, vuln_map_keys,
                                                                             num_damage_bins, num_intensity_bins, VulnerabilityRow.dtype.itemsize, vuln_adj)
                else:
                    vuln_array, valid_vuln_ids = load_vulns_bin_idx(vulns_bin, vulns_idx_bin, vuln_map, vuln_map_keys,
                                                                    num_damage_bins, num_intensity_bins, VulnerabilityRow.dtype.itemsize)
            else:
                with storage.with_fileno("vulnerability.bin") as f:
                    vulns_bin = np.memmap(f, dtype=vulnerability_dtype, offset=vulnerability_bin_header_type.itemsize, mode='r')
                if vuln_adj is not None and len(vuln_adj) > 0:
                    vuln_array, valid_vuln_ids = load_vulns_bin_adjusted(
                        vulns_bin, vuln_map, vuln_map_keys, num_damage_bins, num_intensity_bins, vuln_adj)
                else:
                    vuln_array, valid_vuln_ids = load_vulns_bin(vulns_bin, vuln_map, vuln_map_keys, num_damage_bins, num_intensity_bins)

        elif "vulnerability.csv" in input_files and "csv" not in ignore_file_type:
            source_url = storage.get_storage_url('vulnerability.csv', encode_params=False)[1]
            logger.debug(f"loading {source_url}")
            with storage.open("vulnerability.csv") as f:
                vuln_csv = np.loadtxt(f, dtype=vulnerability_dtype, delimiter=",", skiprows=1, ndmin=1)
            num_damage_bins = max(vuln_csv['damage_bin_id'])
            if vuln_adj is not None and len(vuln_adj) > 0:
                vuln_array, valid_vuln_ids = load_vulns_bin_adjusted(vuln_csv, vuln_map, vuln_map_keys, num_damage_bins, num_intensity_bins, vuln_adj)
            else:
                vuln_array, valid_vuln_ids = load_vulns_bin(vuln_csv, vuln_map, vuln_map_keys, num_damage_bins, num_intensity_bins)
        else:
            raise FileNotFoundError(f"vulnerability file not found at {storage.get_storage_url('', encode_params=False)[1]}"
                                    + (f" ({incomplete_zvuln})" if incomplete_zvuln else ""))
        missing_vuln_ids = {v for v in vuln_ids_set.difference(valid_vuln_ids) if int(v) not in allowed_missing}
        if missing_vuln_ids:
            raise Exception(f"Vulnerability_ids {missing_vuln_ids} are missing"
                            f" from {source_url}")
        vuln_ids = vuln_map_keys.copy()

    return vuln_array, vuln_ids, num_damage_bins


def get_vulnerability_replacements(run_dir, vuln_ids_set):
    """Loads the vulnerability adjustment file.

    Args:
        run_dir (str): the path pointing to the run directory
        vuln_ids_set (set): set of vulnerability IDs to filter by

    Returns:
        List[vulnerability_dtype]: vulnerability replacement data, or None when the run has no
            valid vulnerability_adjustments entry
    """
    settings_path = os.path.join(run_dir, "analysis_settings.json")

    if not os.path.exists(settings_path):
        logger.warning(f"analysis_settings.json not found in {run_dir}.")
        return None

    if not validate_vulnerability_replacements(settings_path):
        return None

    vulnerability_replacements_key = analysis_settings_loader(settings_path).get('vulnerability_adjustments')

    # Inputting the data directly into the analysis_settings.json file takes precedence over the file path
    vulnerability_replacements_field = vulnerability_replacements_key.get('replace_data', None)
    if vulnerability_replacements_field is None:
        vulnerability_replacements_field = vulnerability_replacements_key.get('replace_file', None)

    if isinstance(vulnerability_replacements_field, dict):
        # Convert dict to flat array equivalent to csv format
        flat_data = []
        for v_id, adjustments in vulnerability_replacements_field.items():
            for adj in adjustments:
                flat_data.append((v_id, *adj))
        vuln_adj = np.array(flat_data, dtype=vulnerability_dtype)
    elif isinstance(vulnerability_replacements_field, str):
        # Load csv file
        absolute_path = os.path.abspath(vulnerability_replacements_field)
        logger.debug(f"loading {absolute_path}")
        vuln_adj = np.loadtxt(absolute_path, dtype=vulnerability_dtype, delimiter=",", skiprows=1, ndmin=1)
    vuln_adj = np.array([adj_vuln for adj_vuln in vuln_adj if adj_vuln['vulnerability_id'] in vuln_ids_set],
                        dtype=vuln_adj.dtype)
    vuln_adj.sort(order='vulnerability_id')
    logger.info("Vulnerability adjustments found in analysis settings.")
    return vuln_adj


def get_mean_damage_bins(storage: BaseStorage, ignore_file_type=set()):
    """Loads the mean damage bins from the damage_bin_dict file, namely, the `interpolation` value for each bin.

    Args:
        storage (BaseStorage): the storage connector for fetching the model data
        ignore_file_type (set(str)): file extension to ignore when loading

    Returns:
        List[Union[damagebindictionary]]: the interpolation column of the damage_bin_dict file
    """
    return get_damage_bins(storage, ignore_file_type)['interpolation']


def read_conditional_vulnerability(storage: BaseStorage, ignore_file_type=set()):
    """Read the conditional (damage-transition) vulnerability records.

    Args:
        storage (BaseStorage): the storage manager for fetching model data
        ignore_file_type (set(str)): file extension to ignore when loading

    Returns:
        np.ndarray or None: conditionalvulnerability_dtype records, or None when no file exists.
    """
    input_files = set(storage.listdir())
    if "conditional_vulnerability.bin" in input_files and 'bin' not in ignore_file_type:
        # flat vulnerability layout: a 4-byte int32 header, then one record per row
        with storage.open("conditional_vulnerability.bin", 'rb') as f:
            f.read(vulnerability_bin_header_type.itemsize)
            return np.frombuffer(f.read(), dtype=conditionalvulnerability_dtype)
    if "conditional_vulnerability.csv" in input_files and 'csv' not in ignore_file_type:
        with storage.open("conditional_vulnerability.csv") as f:
            lines = [line.decode() if isinstance(line, bytes) else line for line in f.readlines()]
        # detect the header, as read_correlations does: bintocsv --noheader writes a headerless file
        has_header = [h.strip() for h in lines[0].strip().split(',')] == conditionalvulnerability_headers
        return np.loadtxt(lines[1:] if has_header else lines,
                          dtype=conditionalvulnerability_dtype, delimiter=',', ndmin=1)
    return None


def get_conditional_vuln_ids(storage: BaseStorage, ignore_file_type=set()):
    """Return the vulnerability ids defined in conditional_vulnerability, ascending.

    Args:
        storage (BaseStorage): the storage manager for fetching model data
        ignore_file_type (set(str)): file extension to ignore when loading

    Returns:
        np.ndarray[int32]: the ids, empty when the file is absent or holds no rows.
    """
    recs = read_conditional_vulnerability(storage, ignore_file_type)
    if recs is None or recs.shape[0] == 0:
        return np.zeros(0, dtype=np.int32)
    return unique_sorted(recs['vulnerability_id']).astype(np.int32)


def get_damage_bins(storage: BaseStorage, ignore_file_type=set()):
    """Loads the damage bins from the damage_bin_dict file.

    Args:
        storage (BaseStorage): the storage connector for fetching the model data
        ignore_file_type (set(str)): file extension to ignore when loading

    Returns:
        List[Union[damagebindictionary]]: loaded data from the damage_bin_dict file
    """
    input_files = set(storage.listdir())

    if "damage_bin_dict.bin" in input_files and 'bin' not in ignore_file_type:
        logger.debug(f"loading {storage.get_storage_url('damage_bin_dict.bin', encode_params=False)[1]}")
        with storage.with_fileno("damage_bin_dict.bin") as f:
            return np.fromfile(f, dtype=damagebin_dtype)
    elif "damage_bin_dict.csv" in input_files and 'csv' not in ignore_file_type:
        logger.debug(f"loading {storage.get_storage_url('damage_bin_dict.csv', encode_params=False)[1]}")
        with storage.open("damage_bin_dict.csv") as f:
            return np.loadtxt(f, dtype=damagebin_dtype, skiprows=1, delimiter=',', ndmin=1)
    else:
        raise FileNotFoundError(f"damage_bin_dict file not found at {storage.get_storage_url('', encode_params=False)[1]}")


@nb.njit(cache=True)
def write_cdf_record(int32_mv, cursor, event_id, areaperil_words, vulnerability_id, cdf, n_bins,
                     mean_damage_bin_words, float_scratch, float_scratch_words):
    """Write one cdf record and return the cursor (in int32 words) just past it.

    The record is event_id, areaperil_id, vulnerability_id, number of damage bins, then a
    (prob_to, bin_mean) pair per damage bin. ``areaperil_words`` is the areaperil id viewed as
    oasis_int words. ``cdf`` may be float64: each value is cast to oasis_float through
    ``float_scratch`` (one oasis_float) and copied as its ``float_scratch_words``.

    Floats are copied as words rather than through a float view of the buffer: a view per record
    costs an NRT allocation, and a float view of the whole buffer cannot address a float that
    starts on an odd word (an 8-byte oasis_float after a 5-word header with an 8-byte areaperil id).
    """
    int32_mv[cursor], cursor = event_id, cursor + 1
    for word_i in range(areaperil_int_relative_size):
        int32_mv[cursor + word_i] = areaperil_words[word_i]
    cursor += areaperil_int_relative_size
    int32_mv[cursor], cursor = vulnerability_id, cursor + 1
    int32_mv[cursor], cursor = n_bins, cursor + 1
    for damage_bin_i in range(n_bins):
        float_scratch[0] = cdf[damage_bin_i]
        mean_start = damage_bin_i * oasis_float_relative_size
        for word_i in range(oasis_float_relative_size):
            int32_mv[cursor + word_i] = float_scratch_words[word_i]
            int32_mv[cursor + oasis_float_relative_size + word_i] = mean_damage_bin_words[mean_start + word_i]
        cursor += results_relative_size
    return cursor


@nb.njit(cache=True, fastmath=True)
def doCdf(event_id, footprint,
          areaperil_id_ind, areaperil_to_vulns_idx_array, areaperil_to_vulns,
          vuln_cdf, vuln_cdf_lengths, vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights,
          vulns_id, mean_damage_bin_words, int32_mv, max_result_relative_size,
          pair_use, pair_kept_row, blended_cdf_areaperil_ids, blended_cdf_vuln_idxs, blended_cdf_ja_offsets,
          blended_cdf_ja_pair_idxs, blended_cdf_ja_probabilities,
          pair_to_blended_cdf_ja_offsets, pair_to_blended_cdf_ja_idxs,
          pair_tag, blended_cdf_tag, event_tag, kept_cdfs, kept_lengths, touched):
    """Stream the effective damage cdf of every (areaperil, vulnerability) pair an event reaches.

    A pair's cdf is its vulnerability's damage cdfs weighted by the areaperil's hazard, computed as
    gulmc computes it (``oasislmf.pytools.common.damage_cdf``), so gulpy samples what gulmc samples
    under effective damageability. A blended areaperil's cdf is its live areaperils' cdfs mixed by
    probability, the rest of the mass on damage bin 0; it is streamed after the event's other
    records, in the order its pairs were met: gulpy matches records by (areaperil, vulnerability),
    not by position.

    A pair is one entry of ``areaperil_to_vulns``; ``pair_idx`` is its index there, and every
    per-pair array below is indexed by it.

    Args:
        event_id (int): the event the cdfs are for.
        footprint (np.ndarray): the event's footprint records, grouped by areaperil_id.
        areaperil_id_ind (np.ndarray): id_index structure mapping areaperil_id to dense index.
        areaperil_to_vulns_idx_array (np.ndarray[Index_type]): per areaperil, its run of pairs.
        areaperil_to_vulns (np.ndarray[int32]): per pair, its dense vulnerability index.
        vuln_cdf (np.ndarray[oasis_float]): damage cdf table, [vulnerability, intensity bin, damage bin].
        vuln_cdf_lengths (np.ndarray[int32]): length of each row of ``vuln_cdf``.
        vuln_member_ja_offsets (np.ndarray[oasis_int]): per vulnerability, its run of members.
        vuln_member_ja_rows (np.ndarray[int32]): the ``vuln_cdf`` row of each member.
        vuln_member_ja_weights (np.ndarray[float64]): the weight of each member.
        vulns_id (np.ndarray[int32]): vulnerability id per dense index.
        mean_damage_bin_words (np.ndarray[oasis_int]): the mean of each damage bin, as oasis_float
            viewed as oasis_int words.
        int32_mv (np.ndarray[int32]): int32 view of the output buffer the records are written into.
        max_result_relative_size (int): the largest record, in int32 words.
        pair_use (np.ndarray[int8]): per pair, PAIR_DIRECT when an item uses it directly (streamed),
            PAIR_FEEDS_BLEND when a blended areaperil reads it (kept for mixing), or both.
        pair_kept_row (np.ndarray[int64]): per pair feeding a blend, its row of ``kept_cdfs``.
        blended_cdf_areaperil_ids (np.ndarray[areaperil_int]): per blended cdf, its blended id.
        blended_cdf_vuln_idxs (np.ndarray[int32]): per blended cdf, its dense vulnerability index.
        blended_cdf_ja_offsets (np.ndarray[int64]): per blended cdf, its run of pairs.
        blended_cdf_ja_pair_idxs (np.ndarray[int64]): the pairs each blended cdf mixes.
        blended_cdf_ja_probabilities (np.ndarray[float64]): the probability of each of those pairs.
        pair_to_blended_cdf_ja_offsets (np.ndarray[int64]): per pair, its run of blended cdfs.
        pair_to_blended_cdf_ja_idxs (np.ndarray[int64]): the blended cdfs each pair feeds.
        pair_tag (np.ndarray[int64]): per pair, the event_tag its kept cdf was computed for.
        blended_cdf_tag (np.ndarray[int64]): per blended cdf, the event_tag it was last touched in.
        event_tag (int): distinct for every event, so the tags need no reset.
        kept_cdfs (np.ndarray[oasis_float]): per pair feeding a blend, its cdf this event.
        kept_lengths (np.ndarray[int32]): the length of each kept cdf.
        touched (np.ndarray[int64]): buffer for the blended cdfs the event touches.

    Yields:
        int: the number of bytes written into the buffer, emitted whenever the buffer is full and
            once more at the end of the event (0 when the event produced no result); or, as the last
            value, ``-1 - row`` for a footprint row whose intensity bin is out of range or repeated
            (see ``intensity_bin_is_bad``).
    """
    n_records = footprint.shape[0]
    if n_records == 0:
        return
    num_damage_bins = vuln_cdf.shape[2]
    num_intensity_bins = vuln_cdf.shape[1] - 1  # the table's condition 0 is no damage
    haz_bin_ids = np.empty(num_intensity_bins, dtype=np.int32)
    haz_probs = np.empty(num_intensity_bins, dtype=oasis_float)
    haz_cdf = np.empty(num_intensity_bins, dtype=oasis_float)
    bin_stamps = np.zeros(num_intensity_bins + 1, dtype=areaperil_int)  # this event's, for intensity_bin_is_bad
    cdf_acc = np.empty(num_damage_bins, dtype=np.float64)
    areaperil_id = np.zeros(1, dtype=areaperil_int)
    areaperil_words = areaperil_id.view(oasis_int)
    float_scratch = np.zeros(1, dtype=oasis_float)
    float_scratch_words = float_scratch.view(oasis_int)
    cursor = 0
    n_touched = 0
    ap_hint = 0  # the footprint's areaperils come mostly ascending (see id_index.get_idx_from)

    record_i = 0
    while record_i < n_records:
        areaperil_id[0] = footprint[record_i]['areaperil_id']
        run_start = record_i
        while record_i < n_records and footprint[record_i]['areaperil_id'] == areaperil_id[0]:
            record_i += 1
        areaperil_idx, ap_hint = id_index_get_idx_from(areaperil_id_ind, areaperil_id[0], ap_hint)
        if areaperil_idx == ID_INDEX_NOT_FOUND:
            continue

        # the areaperil's hazard, cut where its cdf reaches 1, as gulmc reads it
        has_hazard = False
        for haz_i in range(record_i - run_start):
            bin_id = footprint[run_start + haz_i]['intensity_bin_id']
            # one bin has nothing to repeat; the branch also spares the loop the per-areaperil setup
            # the stamp check adds, which a one-bin areaperil would pay on every row
            if record_i - run_start == 1:
                if bin_id < 1 or bin_id > num_intensity_bins:
                    yield -1 - (run_start + haz_i)
                    return
            elif intensity_bin_is_bad(bin_id, num_intensity_bins, bin_stamps, areaperil_id[0]):
                yield -1 - (run_start + haz_i)
                return
            haz_bin_ids[haz_i] = bin_id
            haz_probs[haz_i] = footprint[run_start + haz_i]['probability']
            has_hazard |= haz_probs[haz_i] > 0
        if not has_hazard:
            continue
        n_haz = pdf_to_cdf(haz_probs, record_i - run_start, haz_cdf)

        pairs = areaperil_to_vulns_idx_array[areaperil_idx]
        for pair_idx in range(pairs['start'], pairs['end']):
            vuln_i = areaperil_to_vulns[pair_idx]
            n_bins = convolve_damage_cdf(cdf_acc, vuln_cdf, vuln_cdf_lengths, vuln_member_ja_offsets, vuln_member_ja_rows,
                                         vuln_member_ja_weights, vuln_i, haz_bin_ids, haz_probs, n_haz)
            if pair_use[pair_idx] & PAIR_FEEDS_BLEND:
                kept_row = pair_kept_row[pair_idx]
                for damage_bin_i in range(n_bins):
                    kept_cdfs[kept_row, damage_bin_i] = cdf_acc[damage_bin_i]
                kept_lengths[kept_row] = n_bins
                pair_tag[pair_idx] = event_tag
                for pos in range(pair_to_blended_cdf_ja_offsets[pair_idx], pair_to_blended_cdf_ja_offsets[pair_idx + 1]):
                    blended_cdf_idx = pair_to_blended_cdf_ja_idxs[pos]
                    if blended_cdf_tag[blended_cdf_idx] != event_tag:
                        blended_cdf_tag[blended_cdf_idx] = event_tag
                        touched[n_touched] = blended_cdf_idx
                        n_touched += 1
            if pair_use[pair_idx] & PAIR_DIRECT:
                if cursor + max_result_relative_size > buff_int_size:
                    yield cursor * oasis_int_size
                    cursor = 0
                cursor = write_cdf_record(int32_mv, cursor, event_id, areaperil_words, vulns_id[vuln_i],
                                          cdf_acc, n_bins, mean_damage_bin_words, float_scratch, float_scratch_words)

    # each blended cdf this event touched, mixed from its live pairs' kept cdfs as gulmc mixes a
    # blended mixed cdf group's
    for touched_i in range(n_touched):
        blended_cdf_idx = touched[touched_i]
        for damage_bin_i in range(num_damage_bins):
            cdf_acc[damage_bin_i] = 0.
        live_probability = 0.
        n_mixed = 0
        for pos in range(blended_cdf_ja_offsets[blended_cdf_idx], blended_cdf_ja_offsets[blended_cdf_idx + 1]):
            pair_idx = blended_cdf_ja_pair_idxs[pos]
            if pair_tag[pair_idx] != event_tag:
                continue
            kept_row = pair_kept_row[pair_idx]
            probability = blended_cdf_ja_probabilities[pos]
            n_mixed = max(n_mixed, kept_lengths[kept_row])
            live_probability += probability
            add_cdf_row(cdf_acc, probability, kept_cdfs, kept_row, kept_lengths[kept_row], num_damage_bins)
        add_no_loss_mass(cdf_acc, live_probability, n_mixed)
        if cursor + max_result_relative_size > buff_int_size:
            yield cursor * oasis_int_size
            cursor = 0
        areaperil_id[0] = blended_cdf_areaperil_ids[blended_cdf_idx]
        cursor = write_cdf_record(int32_mv, cursor, event_id, areaperil_words, vulns_id[blended_cdf_vuln_idxs[blended_cdf_idx]],
                                  cdf_acc, n_mixed, mean_damage_bin_words, float_scratch,
                                  float_scratch_words)

    yield cursor * oasis_int_size


@nb.njit(cache=True)
def convert_vuln_id_to_index(vuln_map, vuln_map_keys, areaperil_to_vulns):
    hm_info, hm_lookup, hm_index = hm_unpack(vuln_map)
    for i in range(areaperil_to_vulns.shape[0]):
        slot = hm_find_key(hm_info, hm_lookup, hm_index, vuln_map_keys, areaperil_to_vulns[i])
        if slot != HM_NOT_FOUND:
            areaperil_to_vulns[i] = np.int32(hm_index[slot])
        else:
            areaperil_to_vulns[i] = np.int32(-1)


@redirect_logging(exec_name='modelpy')
def run(
    run_dir,
    file_in,
    file_out,
    ignore_file_type,
    data_server,
    peril_filter,
    df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
    analysis_pk=None,
    socket_server='False',
):
    """Runs the main process of the getmodel process.

    Args:
        run_dir (str): the directory of where the process is running
        file_in (Optional[str]): the path to the input directory
        file_out (Optional[str]): the path to the output directory
        ignore_file_type (set(str)): file extension to ignore when loading
        data_server (bool): if set to True runs the data server
        peril_filter (list[int]): list of perils to include in the computation (if None, all perils will be included).
        df_engine (str): The engine to use when loading dataframes
        analysis_pk (int): the analysis primary key reported alongside the completion ping
        socket_server (str): 'False' disables the completion ping that reports the empty events modelpy
            drops (gulpy never sees them, so it cannot count them); a numeric value is the local socket
            server port to send it to.
    """
    model_storage = get_storage_from_config_path(
        os.path.join(run_dir, 'model_storage.json'),
        os.path.join(run_dir, 'static'),
    )
    input_path = os.path.join(run_dir, 'input')
    ignore_file_type = set(ignore_file_type)

    if data_server:
        logger.debug("data server active")
        FootprintLayerClient.register()
        logger.debug("registered with data server")
        atexit.register(FootprintLayerClient.unregister)
    else:
        logger.debug("data server not active")

    with ExitStack() as stack:
        if file_in is None:
            streams_in = sys.stdin.buffer
        else:
            streams_in = stack.enter_context(open(file_in, 'rb'))

        if file_out is None:
            stream_out = sys.stdout.buffer
        else:
            stream_out = stack.enter_context(open(file_out, 'wb'))

        event_id_mv = memoryview(bytearray(4))
        event_ids = np.ndarray(1, buffer=event_id_mv, dtype='i4')

        # --- load or build read-only structures --------------------------------
        from oasislmf.pytools.getmodel.structure import (
            getmodel_structure_exists, load_getmodel_structure, build_structures,
        )
        if getmodel_structure_exists(run_dir):
            logger.info("loading pre-computed getmodel structures (shared memory)")
            structures = load_getmodel_structure(run_dir)
        else:
            logger.info("building getmodel structures from input files")
            structures = build_structures(run_dir, ignore_file_type, peril_filter, df_engine)

        vuln_cdf = structures['vuln_cdf']
        vuln_cdf_lengths = structures['vuln_cdf_lengths']
        vulns_id = structures['vulns_id']
        areaperil_id_ind = structures['areaperil_id_ind']
        areaperil_to_vulns_idx_array = structures['areaperil_to_vulns_idx_array']
        areaperil_to_vulns = structures['areaperil_to_vulns']
        unique_areaperil_ids = structures['unique_areaperil_ids']
        mean_damage_bin_words = np.ascontiguousarray(structures['mean_damage_bins'], dtype=oasis_float).view(oasis_int)
        num_damage_bins = structures['num_damage_bins']
        pair_use = structures['pair_use']
        blended_cdf_areaperil_ids = structures['blended_cdf_areaperil_ids']
        blended_cdf_vuln_idxs = structures['blended_cdf_vuln_idxs']
        blended_cdf_ja_offsets = structures['blended_cdf_ja_offsets']
        blended_cdf_ja_pair_idxs = structures['blended_cdf_ja_pair_idxs']
        blended_cdf_ja_probabilities = structures['blended_cdf_ja_probabilities']
        pair_to_blended_cdf_ja_offsets = structures['pair_to_blended_cdf_ja_offsets']
        pair_to_blended_cdf_ja_idxs = structures['pair_to_blended_cdf_ja_idxs']
        # every vulnerability is read as a member block of itself, weight 1, as gulmc reads an
        # ordinary one
        n_vulns = vuln_cdf.shape[0]
        vuln_member_ja_offsets = np.arange(n_vulns + 1, dtype=oasis_int)
        vuln_member_ja_rows = np.arange(n_vulns, dtype=np.int32)
        vuln_member_ja_weights = np.ones(n_vulns, dtype=np.float64)
        # an event's cdf of each pair a blended areaperil reads, and the blended cdfs it touched
        feeds_blend = (pair_use & PAIR_FEEDS_BLEND) != 0
        pair_kept_row = np.cumsum(feeds_blend) - 1
        kept_cdfs = np.empty((int(feeds_blend.sum()), num_damage_bins), dtype=oasis_float)
        kept_lengths = np.zeros(kept_cdfs.shape[0], dtype=np.int32)
        touched = np.empty(blended_cdf_areaperil_ids.shape[0], dtype=np.int64)
        # per pair and per blended cdf, the event they were last used in; tagged, so never reset
        pair_tag = np.full(pair_use.shape[0], -1, dtype=np.int64)
        blended_cdf_tag = np.full(blended_cdf_areaperil_ids.shape[0], -1, dtype=np.int64)
        event_tag = 0

        logger.debug('init footprint')
        footprint_obj = stack.enter_context(
            Footprint.load(model_storage, ignore_file_type, df_engine=df_engine,
                           areaperil_ids=list(unique_areaperil_ids)))

        if data_server:
            num_intensity_bins: int = FootprintLayerClient.get_number_of_intensity_bins()
            logger.info(f"got {num_intensity_bins} intensity bins from server")

        # even_id, areaperil_id, vulnerability_id, num_result, [oasis_float] * num_result
        max_result_relative_size = 1 + + areaperil_int_relative_size + 1 + 1 + num_damage_bins * results_relative_size
        mv = memoryview(bytearray(buff_size))
        int32_mv = np.ndarray(buff_size // np.int32().itemsize, buffer=mv, dtype=np.int32)

        # header
        stream_out.write(np.uint32(1).tobytes())

        logger.debug('doCdf starting')
        empty_events = 0
        while True:
            len_read = streams_in.readinto(event_id_mv)
            if len_read == 0:
                break

            # get the next event_id from the input stream
            event_id = event_ids[0]

            if data_server:
                event_footprint = FootprintLayerClient.get_event(event_id)
            else:
                event_footprint = footprint_obj.get_event(event_id)

            if event_footprint is not None:
                # compute effective damageability probability distribution
                # stream out: event_id, areaperil_id, number of damage bins, effecive damageability cdf bins (bin_mean and prob_to)
                event_tag += 1
                for cursor_bytes in doCdf(event_id, event_footprint,
                                          areaperil_id_ind, areaperil_to_vulns_idx_array, areaperil_to_vulns,
                                          vuln_cdf, vuln_cdf_lengths, vuln_member_ja_offsets, vuln_member_ja_rows,
                                          vuln_member_ja_weights, vulns_id, mean_damage_bin_words, int32_mv, max_result_relative_size,
                                          pair_use, pair_kept_row, blended_cdf_areaperil_ids, blended_cdf_vuln_idxs,
                                          blended_cdf_ja_offsets, blended_cdf_ja_pair_idxs, blended_cdf_ja_probabilities,
                                          pair_to_blended_cdf_ja_offsets, pair_to_blended_cdf_ja_idxs,
                                          pair_tag, blended_cdf_tag, event_tag, kept_cdfs, kept_lengths, touched):

                    if cursor_bytes < 0:
                        row = event_footprint[-1 - cursor_bytes]
                        raise OasisException(bad_intensity_bin_message(
                            event_id, row['areaperil_id'], row['intensity_bin_id'], vuln_cdf.shape[1] - 1))
                    if cursor_bytes:
                        stream_out.write(mv[:cursor_bytes])
                    else:
                        empty_events += 1
                        break
            else:
                empty_events += 1
        oasis_ping_progress(socket_server, analysis_pk, events_complete=empty_events)
