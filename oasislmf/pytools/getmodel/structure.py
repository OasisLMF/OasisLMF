"""Pre-compute and persist getmodel (modelpy) read-only data structures.

Follows the same pattern as ``oasislmf.pytools.gulmc.structure``:
  - ``create_getmodel_structure`` builds all read-only numpy arrays once and
    saves them as ``.npy`` files.
  - ``load_getmodel_structure`` memory-maps them via ``np.load(mmap_mode='r')``,
    allowing multiple modelpy processes to share physical memory pages through
    the OS page cache.
"""
import logging
import os

import numpy as np
import pandas as pd
from oasis_data_manager.filestore.config import get_storage_from_config_path
from oasislmf.pytools.getmodel.common import Keys
from oasislmf.pytools.common.blended_areaperil import read_blended_areaperil
from oasislmf.pytools.common.data import unique_sorted
from oasislmf.pytools.common.damage_cdf import build_cdf_table, check_zero_loss_bin
from oasislmf.pytools.getmodel.footprint import Footprint, FootprintParquetDynamic
from oasislmf.utils.exceptions import OasisException
from oasislmf.pytools.getmodel.manager import (
    get_items, get_vulns, get_damage_bins, convert_vuln_id_to_index, get_conditional_vuln_ids,
)

logger = logging.getLogger(__name__)

STRUCTURE_DIR = 'getmodel_structure'

ARRAY_FILES = [
    'vuln_cdf',
    'vuln_cdf_lengths',
    'vulns_id',
    'areaperil_id_ind',
    'areaperil_to_vulns_idx_array',
    'areaperil_to_vulns',
    'unique_areaperil_ids',
    'mean_damage_bins',
    'pair_use',
    'blended_cdf_areaperil_ids',
    'blended_cdf_vuln_idxs',
    'blended_cdf_ja_offsets',
    'blended_cdf_ja_pair_idxs',
    'blended_cdf_ja_probabilities',
    'pair_to_blended_cdf_ja_offsets',
    'pair_to_blended_cdf_ja_idxs',
]


def _structure_path(run_dir):
    return os.path.join(run_dir, 'input', STRUCTURE_DIR)


def getmodel_structure_exists(run_dir):
    """Check whether pre-computed getmodel structures exist, every array of them."""
    structure_path = _structure_path(run_dir)
    return all(os.path.isfile(os.path.join(structure_path, f'{name}.npy')) for name in ['metadata'] + ARRAY_FILES)


def build_structures(run_dir, ignore_file_type, peril_filter,
                     model_df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader"):
    """Build all read-only getmodel data structures from input files.

    This extracts the preparation logic from ``manager.run()`` into a
    standalone callable so that it can be invoked once (by
    ``create_getmodel_structure``) rather than repeated in every parallel
    modelpy process.

    Args:
        run_dir (str): path to the run directory.
        ignore_file_type (set[str]): file extensions to ignore when loading.
        peril_filter (list): list of perils to include (empty = all).
        model_df_engine (str): engine for loading model dataframes.

    Returns:
        dict: mapping variable names to numpy arrays / scalars.
    """
    model_storage = get_storage_from_config_path(
        os.path.join(run_dir, 'model_storage.json'),
        os.path.join(run_dir, 'static'),
    )
    input_path = os.path.join(run_dir, 'input')
    ignore_file_type = set(ignore_file_type)

    # --- keys / peril filter ---------------------------------------------------
    if os.path.exists(os.path.join(input_path, 'keys.csv')):
        keys_df = pd.read_csv(os.path.join(input_path, 'keys.csv'), dtype=Keys)
        if peril_filter:
            valid_area_peril_id = unique_sorted(
                keys_df.loc[keys_df['PerilID'].isin(peril_filter), 'AreaPerilID'])
            logger.debug(
                f'Peril specific run: ({peril_filter}), '
                f'{len(valid_area_peril_id)} AreaPerilID included out of {len(keys_df)}')
        else:
            valid_area_peril_id = keys_df['AreaPerilID']
    else:
        valid_area_peril_id = None

    # --- items -----------------------------------------------------------------
    logger.debug('import items')
    # a blended item gets the mixture of its areaperils' cdfs, so their pairs are computed too
    blend = read_blended_areaperil(model_storage, ignore_file_type)
    vuln_map, vuln_map_keys, areaperil_id_ind, areaperil_to_vulns_idx_array, \
        areaperil_to_vulns, unique_areaperil_ids, blended_cdfs = get_items(
            input_path, ignore_file_type,
            valid_area_peril_id if peril_filter else None, blend)

    # --- footprint (temporary open to get num_intensity_bins) ------------------
    logger.debug('import footprint (header only)')
    footprint_obj = Footprint.load(model_storage, ignore_file_type,
                                   df_engine=model_df_engine,
                                   areaperil_ids=list(unique_areaperil_ids))
    # A dynamic footprint carries intensities, not intensity bins: mapping them to bins, with the
    # intensity adjustments and return period protection, is done by gulmc alone. modelpy and gulpy
    # would read every event at bin 0 and report no loss at all rather than fail. Checked on the
    # class Footprint.load picked, before entering it, so the hazard case is not loaded to refuse it.
    if isinstance(footprint_obj, FootprintParquetDynamic):
        raise OasisException(
            "the model has a dynamic footprint, which modelpy and gulpy cannot run: its intensities are "
            "mapped to intensity bins only by gulmc. Run this analysis with the gulmc engine."
        )
    with footprint_obj:
        num_intensity_bins = footprint_obj.num_intensity_bins

    # --- vulnerabilities -------------------------------------------------------
    # A conditional vulnerability is indexed by a source's damage bin, so this engine cannot
    # sample it from the footprint hazard — only gulmc can run such an analysis. Checked here
    # because get_vulns would otherwise fail with a bare "Vulnerability_ids ... are missing".
    conditional_vuln_ids = get_conditional_vuln_ids(model_storage, ignore_file_type)
    if conditional_vuln_ids.size:
        used = np.intersect1d(unique_sorted(np.asarray(vuln_map_keys)), unique_sorted(conditional_vuln_ids), assume_unique=True)
        if used.size:
            raise OasisException(
                f"coverage dependency: item(s) use conditional vulnerability id(s) "
                f"{used[:10].tolist()} from conditional_vulnerability, which is indexed by a source "
                "coverage's damage bin and cannot be sampled from the footprint hazard. Run this "
                "analysis with the gulmc engine."
            )

    logger.debug('import vulnerabilities')
    vuln_array, vulns_id, num_damage_bins = get_vulns(
        model_storage, run_dir, vuln_map, vuln_map_keys,
        num_intensity_bins, ignore_file_type, df_engine=model_df_engine)

    # the damage cdfs the pairs' cdfs are summed from, as gulmc builds them
    vuln_cdf, vuln_cdf_lengths = build_cdf_table(vuln_array)

    # convert vulnerability IDs in areaperil_to_vulns to dense indices
    convert_vuln_id_to_index(vuln_map, vuln_map_keys, areaperil_to_vulns)
    blended_cdf_vuln_idxs = blended_cdfs.pop('blended_cdf_vuln_ids')
    convert_vuln_id_to_index(vuln_map, vuln_map_keys, blended_cdf_vuln_idxs)

    # --- mean damage bins ------------------------------------------------------
    logger.debug('import mean damage bins')
    damage_bins = get_damage_bins(model_storage, ignore_file_type)
    mean_damage_bins = damage_bins['interpolation']
    # a blended item's share no live areaperil carries is streamed as no damage, on damage bin 1
    if blend is not None and blend.table.shape[0] > 0:
        check_zero_loss_bin(damage_bins)

    # --- pack everything into a dict -------------------------------------------
    return {
        'vuln_cdf': vuln_cdf,
        'vuln_cdf_lengths': vuln_cdf_lengths,
        'vulns_id': vulns_id,
        'areaperil_id_ind': areaperil_id_ind,
        'areaperil_to_vulns_idx_array': areaperil_to_vulns_idx_array,
        'areaperil_to_vulns': areaperil_to_vulns,
        'unique_areaperil_ids': unique_areaperil_ids,
        'mean_damage_bins': mean_damage_bins,
        'blended_cdf_vuln_idxs': blended_cdf_vuln_idxs,
        **blended_cdfs,
        # scalars
        'num_damage_bins': num_damage_bins,
        'num_intensity_bins': num_intensity_bins,
    }


def create_getmodel_structure(run_dir, ignore_file_type, peril_filter,
                              model_df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader"):
    """Build and save all read-only getmodel data structures as ``.npy`` files.

    Args:
        run_dir (str): path to the run directory.
        ignore_file_type (set[str]): file extensions to ignore when loading.
        peril_filter (list): list of perils to include (empty = all).
        model_df_engine (str): engine for loading model dataframes.
    """
    structures = build_structures(run_dir, ignore_file_type, peril_filter,
                                  model_df_engine)

    structure_path = _structure_path(run_dir)
    os.makedirs(structure_path, exist_ok=True)

    for name in ARRAY_FILES:
        np.save(os.path.join(structure_path, name), structures[name])

    # save scalar metadata
    metadata = np.array([
        structures['num_damage_bins'],
        structures['num_intensity_bins'],
    ], dtype=np.int64)
    np.save(os.path.join(structure_path, 'metadata'), metadata)

    total_bytes = sum(
        os.path.getsize(os.path.join(structure_path, f'{name}.npy'))
        for name in ARRAY_FILES
    )
    logger.info(f"getmodel structures saved to {structure_path} ({total_bytes / 1024 / 1024:.1f} MB)")


def load_getmodel_structure(run_dir):
    """Load pre-computed getmodel structures via memory-mapped numpy files.

    Each array is loaded with ``mmap_mode='r'`` so that multiple modelpy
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
    result['num_damage_bins'] = int(metadata[0])
    result['num_intensity_bins'] = int(metadata[1])

    return result
