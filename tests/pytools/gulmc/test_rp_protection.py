"""
Tests for the return period (RP) protection feature in the dynamic footprint model.

The RP protection feature zeroes out losses for an item when the event's effective
return period is below the item's RP protection threshold (item_adjustments.csv).

Three levels of coverage:
  1. process_areaperils_in_footprint  – areaperil_to_event_rp is built correctly
  2. reconstruct_coverages            – event_rp is stored in items_event_data
  3. compute_event_losses             – losses are zeroed when event_rp < item_rp
"""
from collections import namedtuple

import numpy as np
from oasislmf.pytools.common.id_index import build as id_index_build
import pytest

from oasislmf.pytools.common.data import areaperil_int, oasis_float, oasis_int, damagebin_dtype
from oasislmf.pytools.common.event_stream import MAX_LOSS_IDX, MEAN_IDX
from oasislmf.pytools.common.id_index import build as id_index_build
from oasislmf.pytools.getmodel.common import EventDynamic
from oasislmf.pytools.gulmc.common import (
    items_MC_data_type, coverage_type, haz_arr_type, gulmc_compute_info_type, NormInversionParameters,
    kept_sample_dtype, listed_item_dtype, listed_sample_dtype, sample_value_dtype,
)
from oasislmf.pytools.gul.core import HERMITE_TERMS
from oasislmf.pytools.gulmc.manager import process_areaperils_in_footprint, compute_event_losses
from oasislmf.pytools.common.damage_cdf import build_cdf_table
from oasislmf.pytools.common.event_stream import PIPE_CAPACITY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PERIL_ID = np.int32(1)
AREAPERIL_ID = np.uint32(10)
VULN_ID = np.int32(1)
COVERAGE_ID = np.uint32(1)
EVENT_ID = np.int32(1)
TIV = np.float64(1000.0)

# A single hazard footprint entry: intensity=100, probability=1.0
HAZ_INTENSITY = np.int32(100)
HAZ_BIN_ID = np.int32(1)

# RP values used in tests
ITEM_RP_PROTECTION = np.int32(25)   # item's protection threshold
EVENT_RP_BELOW = np.int32(12)       # event RP below threshold → zero loss
EVENT_RP_ABOVE = np.int32(50)       # event RP at or above threshold → normal loss


def _make_event_footprint(areaperil_id=AREAPERIL_ID, return_period=EVENT_RP_BELOW,
                          intensity=HAZ_INTENSITY, probability=1.0):
    """Build a minimal EventDynamic footprint array (1 record per areaperil)."""
    ev = np.zeros(1, dtype=EventDynamic)
    ev[0]['areaperil_id'] = areaperil_id
    ev[0]['return_period'] = return_period
    ev[0]['intensity'] = intensity
    ev[0]['intensity_bin_id'] = HAZ_BIN_ID
    ev[0]['probability'] = probability
    return ev


def _make_present_areaperils(*areaperil_ids):
    """Build an id_index for the given areaperil_ids."""
    keys = np.array(sorted(areaperil_ids), dtype=areaperil_int)
    return id_index_build(keys)


def _table_args(vuln_array, conditional_vuln_array, vuln_idx_to_cond_idx):
    """The damage cdf tables and one single-member block per vulnerability, as build_structures makes them."""
    vuln_cdf, vuln_cdf_lengths = build_cdf_table(vuln_array)
    cond_cdf, cond_cdf_lengths = build_cdf_table(conditional_vuln_array)
    n_vulns = vuln_array.shape[0]
    vuln_member_ja_offsets = np.arange(n_vulns + 1, dtype=oasis_int)
    vuln_member_ja_rows = np.where(vuln_idx_to_cond_idx >= 0, vuln_idx_to_cond_idx, np.arange(n_vulns)).astype(np.int32)
    vuln_member_ja_weights = np.ones(n_vulns, dtype=np.float64)
    return (vuln_cdf, vuln_cdf_lengths, cond_cdf, cond_cdf_lengths,
            vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights)


def _make_items_array(intensity_adjustment=0, return_period=0):
    """
    Build the fully-merged items structured array that compute_event_losses expects.

    Includes all fields added by the successive join_by calls in run():
      items_dtype + correlations + vulnerability_idx + dynamic footprint fields
      + group_seq_id + hazard_group_seq_id
    """
    full_dtype = np.dtype([
        ('item_id', np.int32),
        ('coverage_id', np.uint32),
        ('areaperil_id', np.uint32),
        ('vulnerability_id', np.int32),
        ('group_id', np.uint32),
        ('peril_correlation_group', np.int32),
        ('damage_correlation_value', np.float32),
        ('hazard_group_id', np.int32),
        ('hazard_correlation_value', np.float32),
        ('vulnerability_idx', oasis_int),
        ('blended_areaperil_idx', oasis_int),
        ('intensity_adjustment', np.int32),
        ('return_period', np.int32),
        ('peril_id', np.int32),
        ('group_seq_id', np.int32),
        ('hazard_group_seq_id', np.int32),
    ])
    items = np.zeros(1, dtype=full_dtype)
    items[0]['item_id'] = 1
    items[0]['coverage_id'] = COVERAGE_ID
    items[0]['areaperil_id'] = AREAPERIL_ID
    items[0]['vulnerability_id'] = VULN_ID
    items[0]['group_id'] = 1
    items[0]['vulnerability_idx'] = 0
    items[0]['peril_id'] = PERIL_ID
    items[0]['intensity_adjustment'] = intensity_adjustment
    items[0]['return_period'] = return_period
    items[0]['group_seq_id'] = 0
    items[0]['hazard_group_seq_id'] = 0
    return items


# compute_event_losses' sparse-sample arguments, in its order (see prepare_event_samples)
_SparseSamples = namedtuple('_SparseSamples', ['listed_samples', 'sample_values', 'kept_samples', 'listed_items',
                                               'placement_offsets', 'placement_areaperil_j'])
# no item computes only its live samples; the one blended areaperil is a base one, of one placement
_NO_SPARSE_SAMPLES = _SparseSamples(listed_samples=np.zeros(0, dtype=listed_sample_dtype),
                                    sample_values=np.zeros(0, dtype=sample_value_dtype),
                                    kept_samples=np.zeros(0, dtype=kept_sample_dtype),
                                    listed_items=np.zeros(0, dtype=listed_item_dtype),
                                    placement_offsets=np.array([0, 1], dtype=oasis_int),
                                    placement_areaperil_j=np.zeros(1, dtype=np.int32))


def _per_run_scratch(intensity_bins, max_areaperils_per_item=1):
    """compute_event_losses' scratch allocated once per run: bin slots and the per-areaperil arrays."""
    return (np.full(intensity_bins.max() + 1 if intensity_bins.size > 0 else 1, -1, dtype=np.int64),
            np.empty(max_areaperils_per_item, dtype=np.bool_), np.full(max_areaperils_per_item, -1, dtype=np.int64),
            np.empty(max_areaperils_per_item, dtype=np.int64), np.empty(max_areaperils_per_item, dtype=np.int64),
            np.empty(max_areaperils_per_item, dtype=np.int32))


def _haz_group_areaperils(group_areaperil_ja_offsets):
    """The event's group areaperils with hazard, ascending, and each group's run of them: every group
    areaperil here has hazard, so a group's run is its whole range (see reconstruct_coverages)."""
    offsets = group_areaperil_ja_offsets.astype(np.int64)
    return np.arange(offsets[-1], dtype=np.int64), offsets[:-1].copy(), offsets[1:].copy()


def _no_norm_rows(vuln_rndms_base, haz_rndms_base):
    """The base rows' normal-space copies and their flags, none filled yet."""
    return (np.empty_like(vuln_rndms_base), np.zeros(vuln_rndms_base.shape[0], dtype=np.bool_),
            np.empty_like(haz_rndms_base), np.zeros(haz_rndms_base.shape[0], dtype=np.bool_))


def _make_compute_event_losses_args(event_rp, item_rp, item_intensity_adjustment=0,
                                    sample_size=0, n_haz_records=1, dependent=False):
    """
    Build the full argument set for a single-item, single-coverage call to
    compute_event_losses. Defaults give sample_size=0 and effective_damageability=True.

    Args:
        event_rp (int): the event's effective return period for the item's areaperil.
        item_rp (int): the item's RP protection threshold (0 = unprotected).
        item_intensity_adjustment (int): dynamic-footprint intensity shift.
        sample_size (int): number of samples; > 0 switches to full Monte Carlo
          (effective_damageability=False) with deterministic spread-out random values.
        n_haz_records (int): number of footprint hazard records for the item's areaperil.
          More than one takes the multi-hazard-bin path.
        dependent (bool): make the coverage a coverage-dependency dependent at depth 1, driven
          by a fully damaged source held on the depth-0 stacks via an identity conditional matrix.

    Returns (args_tuple, losses_array) where losses_array is the buffer
    that will be written by the function.
    """
    Ndamage_bins = 2
    Nintensity_bins = 1

    # --- compute_info ---
    compute_info = np.zeros(1, dtype=gulmc_compute_info_type)[0]
    compute_info['event_id'] = EVENT_ID
    compute_info['Ndamage_bins_max'] = Ndamage_bins
    compute_info['loss_threshold'] = 0.0
    compute_info['alloc_rule'] = 0
    compute_info['effective_damageability'] = 0 if sample_size > 0 else 1
    compute_info['do_coverage_dependency'] = 1 if dependent else 0
    compute_info['do_correlation'] = 0
    compute_info['do_haz_correlation'] = 0
    compute_info['debug'] = 0
    # byte buffer: generous upper bound
    compute_info['max_bytes_per_item'] = 2048
    compute_info['cursor'] = 0
    compute_info['coverage_i'] = 0
    compute_info['coverage_n'] = 1
    # the cdf cache's counter starts past its one slot, so the groups' tags, all 0, read as expired (see run)
    compute_info['mixed_cdf_cache_ctr'] = 2

    # --- coverages ---
    coverages = np.zeros(2, dtype=coverage_type)  # index 0 unused; 1 is our coverage
    coverages[COVERAGE_ID]['tiv'] = TIV
    coverages[COVERAGE_ID]['max_items'] = 1
    coverages[COVERAGE_ID]['start_items'] = 0
    coverages[COVERAGE_ID]['cur_items'] = 1

    # coverage_ids (compute) array – contains the one coverage to process
    coverage_ids = np.array([COVERAGE_ID], dtype=np.uint32)

    # --- items_event_data ---
    items_event_data = np.zeros(1, dtype=items_MC_data_type)
    items_event_data['listed'] = -1   # computed for every sample, not listed (see prepare_event_samples)
    items_event_data[0]['item_id'] = 1
    items_event_data[0]['item_idx'] = 0       # index into items array
    items_event_data[0]['rng_index'] = 0
    items_event_data[0]['hazard_rng_index'] = 0
    items_event_data[0]['intensity_adjustment'] = item_intensity_adjustment
    items_event_data[0]['return_period'] = item_rp
    items_event_data[0]['packed_buildings'] = 1   # one building: the unpacked identity

    # --- group areaperils: the item is its own group and reads one areaperil (K = 1) ---
    item_mixed_cdf_groups = np.zeros(1, dtype=np.int32)
    item_areaperil_ja_offsets = np.array([0, 1], dtype=oasis_int)
    item_areaperil_ja_cell_groups = np.zeros(1, dtype=np.int32)                  # its own areaperil's group
    item_areaperil_ja_member_blocks = np.zeros(1, dtype=np.int32)                # vulnerability 0, single
    item_areaperil_haz_arr_i = np.ones(1, dtype=oasis_int)                        # areaperil 1 of haz_arr_ptr
    item_areaperil_event_rp = np.array([event_rp], dtype=np.int32)
    # a base areaperil: one placement, read by every sample
    blended_areaperil_ja_offsets = np.array([0, 1], dtype=oasis_int)
    blended_areaperil_ja_probabilities = np.ones(1, dtype=np.float64)

    # --- items ---
    items = _make_items_array(intensity_adjustment=item_intensity_adjustment, return_period=item_rp)

    # --- haz_pdf: n_haz_records entries (intensity=100), probability split evenly ---
    haz_pdf = np.zeros(n_haz_records, dtype=haz_arr_type)
    haz_pdf['probability'] = 1.0 / n_haz_records
    haz_pdf['intensity_bin_id'] = HAZ_BIN_ID
    haz_pdf['intensity'] = HAZ_INTENSITY

    haz_arr_ptr = np.array([0, 0, n_haz_records], dtype=np.int64)  # the event's areaperils numbered from 1

    # --- vulnerability array: shape (1, Ndamage_bins, Nintensity_bins) ---
    # All probability in damage bin 1 (index 1) → always max damage
    vuln_array = np.zeros((1, Ndamage_bins, Nintensity_bins), dtype=oasis_float)
    vuln_array[0, 1, 0] = 1.0  # P(damage bin index 1) = 1.0 at intensity bin 0
    # coverage dependency: an identity conditional matrix (source damage bin k -> dependent bin k)
    # and the item's vuln marked conditional; otherwise no conditional vulns and all vulns normal.
    if dependent:
        conditional_vuln_array = np.zeros((1, Ndamage_bins, Ndamage_bins), dtype=oasis_float)
        for damage_bin_i in range(Ndamage_bins):
            conditional_vuln_array[0, damage_bin_i, damage_bin_i] = 1.0
        vuln_idx_to_cond_idx = np.zeros(vuln_array.shape[0], dtype=np.int64)
    else:
        conditional_vuln_array = np.zeros((0, Ndamage_bins, Ndamage_bins), dtype=oasis_float)
        vuln_idx_to_cond_idx = np.full(vuln_array.shape[0], -1, dtype=np.int64)

    # --- damage_bins ---
    damage_bins = np.zeros(Ndamage_bins, dtype=damagebin_dtype)
    damage_bins[0]['bin_from'] = 0.0
    damage_bins[0]['bin_to'] = 0.5
    damage_bins[0]['interpolation'] = 0.25
    damage_bins[0]['damage_type'] = 0
    damage_bins[1]['bin_from'] = 0.5
    damage_bins[1]['bin_to'] = 1.0
    damage_bins[1]['interpolation'] = 0.75
    damage_bins[1]['damage_type'] = 0

    table_args = _table_args(vuln_array, conditional_vuln_array, vuln_idx_to_cond_idx)

    # --- losses buffer ---
    losses = np.zeros((sample_size + 6, 1), dtype=oasis_float)  # 6 = NUM_IDX + 1

    # --- random arrays (stubs when sample_size=0; a deterministic spread otherwise) ---
    # one row of S per rng group, which is also a packed item's first building; the seeds and
    # scratch below are allocated but never read, nothing here being packed
    _S = max(sample_size, 1)
    vuln_rndms_base = np.zeros((1, _S), dtype=np.float64)
    haz_rndms_base = np.zeros((1, _S), dtype=np.float64)
    vuln_seeds = np.zeros(8, dtype=np.int64)
    haz_seeds = np.zeros(8, dtype=np.int64)
    vuln_draw_scratch = np.zeros(_S, dtype=np.float64)
    haz_draw_scratch = np.zeros(_S, dtype=np.float64)
    perm_scratch = np.zeros(_S, dtype=np.float64)
    if sample_size > 0:
        vuln_rndms_base[0, :] = np.linspace(0.05, 0.95, sample_size)
        haz_rndms_base[0, :] = np.linspace(0.05, 0.95, sample_size)
    vuln_adj = np.ones(1, dtype=oasis_float)      # no per-vulnerability adjustment
    haz_eps_ij = np.zeros((1, max(sample_size, 1)), dtype=np.float64)
    damage_eps_ij = np.zeros((1, max(sample_size, 1)), dtype=np.float64)

    # NormInversionParameters (unused when do_correlation=False)
    norm_inv_parameters = np.zeros(1, dtype=NormInversionParameters)[0]
    norm_inv_cdf = np.zeros(1, dtype=np.float64)
    norm_cdf = np.zeros(1, dtype=np.float64)
    vuln_z_unif = np.zeros(max(sample_size, 1), dtype=np.float64)
    haz_z_unif = np.zeros(max(sample_size, 1), dtype=np.float64)

    # --- output byte buffer ---
    byte_mv = np.zeros(PIPE_CAPACITY * 2, dtype='b')

    # --- intensity bin lookup arrays: peril_ids and 2D bins ---
    intensity_bin_peril_ids = np.array([PERIL_ID], dtype=np.int32)
    intensity_bins = np.zeros((1, int(HAZ_INTENSITY) + 1), dtype=np.int32)
    intensity_bins[0, HAZ_INTENSITY] = HAZ_BIN_ID

    dynamic_footprint = True  # truthy, enables dynamic footprint path

    # one block per building; a single building here, so this is the unpacked N == 1 case
    # the coverage's sample losses: one run of S per item, the first item's at 0
    sample_losses = np.zeros(max(sample_size, 1) * losses.shape[1], dtype=oasis_float)
    # float64 to match the precision write_losses accumulates a summed item at
    # only a summed, correlated item reads these; the RP path never does
    loss_correlation_by_item = np.zeros(losses.shape[1], dtype=oasis_float)
    hermite_coeffs = np.zeros(HERMITE_TERMS, dtype=np.float64)

    # coverage dependency: depth 1 with a fully damaged source on the depth-0 stacks when
    # `dependent`, otherwise depth 0 (all roots) with unused single-depth stacks.
    Ndepths = 2 if dependent else 1
    compute_depth = np.full(len(coverage_ids), 1 if dependent else 0, dtype=np.int32)
    # per coverage_id, whether anything below reads its sampled bins. This harness exists to
    # exercise the source stacks, so the coverage is treated as having dependents; whether the
    # stacks are actually touched is then decided by do_coverage_dependency alone.
    coverage_has_dependents = np.ones(len(coverages), dtype=np.int8)
    source_damage_bin_stack = np.zeros((Ndepths, 1, max(sample_size, 1)), dtype=np.int32)
    source_eff_damage_cdf_stack = np.zeros((Ndepths, 1, Ndamage_bins), dtype=oasis_float)
    source_eff_damage_cdf_len_stack = np.zeros((Ndepths, 1), dtype=np.int64)
    if dependent:
        # source's effective damage cdf [0, 1]: all mass in the last damage bin (full damage)
        source_eff_damage_cdf_stack[0, 0, Ndamage_bins - 1] = 1.
        source_eff_damage_cdf_len_stack[0, 0] = Ndamage_bins
        source_damage_bin_stack[0, 0, :] = Ndamage_bins - 1

    args = (
        compute_info, coverages, coverage_ids, items_event_data, items, item_mixed_cdf_groups,
        item_areaperil_ja_offsets, item_areaperil_ja_cell_groups, item_areaperil_ja_member_blocks,
        item_areaperil_haz_arr_i, item_areaperil_event_rp, *_haz_group_areaperils(item_areaperil_ja_offsets),
        blended_areaperil_ja_offsets, blended_areaperil_ja_probabilities,
        np.zeros(item_mixed_cdf_groups.shape[0], dtype=np.int64), np.empty((1, Ndamage_bins), dtype=oasis_float), np.zeros(1, dtype=np.int32),
        np.zeros((0, 2, HERMITE_TERMS)), 1,
        sample_size, haz_pdf, haz_arr_ptr, *table_args, damage_bins,
        losses, vuln_adj,
        haz_eps_ij, damage_eps_ij,
        norm_inv_parameters, norm_inv_cdf, norm_cdf, vuln_z_unif, haz_z_unif,
        byte_mv, dynamic_footprint, intensity_bin_peril_ids, intensity_bins,
        sample_losses, loss_correlation_by_item, hermite_coeffs,
        vuln_rndms_base, haz_rndms_base, *_no_norm_rows(vuln_rndms_base, haz_rndms_base),
        vuln_seeds, haz_seeds, vuln_draw_scratch, haz_draw_scratch, perm_scratch,
        *_NO_SPARSE_SAMPLES, *_per_run_scratch(intensity_bins),
        coverage_has_dependents, compute_depth, source_damage_bin_stack, source_eff_damage_cdf_stack,
        source_eff_damage_cdf_len_stack,
    )
    return args, losses, sample_losses


# ---------------------------------------------------------------------------
# Tests: process_areaperils_in_footprint
# ---------------------------------------------------------------------------

def _make_fp_buffers(n):
    """Pre-allocate reusable per-event footprint buffers for n areaperils.
    The first buffer holds dense areaperil indices (uint32), not raw IDs."""
    return (
        np.empty(n, dtype=np.uint32),
        np.empty(n, dtype=np.int32),
        np.empty(n + 1, dtype=np.int64),
    )


def test_process_areaperils_builds_event_rp_dict():
    """event_rps array is populated from EventDynamic return_period values."""
    ev = np.zeros(2, dtype=EventDynamic)
    ev[0]['areaperil_id'] = 1
    ev[0]['return_period'] = 20
    ev[0]['probability'] = 1.0
    ev[0]['intensity_bin_id'] = 1
    ev[0]['intensity'] = 100
    ev[1]['areaperil_id'] = 2
    ev[1]['return_period'] = 50
    ev[1]['probability'] = 1.0
    ev[1]['intensity_bin_id'] = 2
    ev[1]['intensity'] = 200

    present = _make_present_areaperils(1, 2)
    fp_ap_inds, fp_event_rps, fp_haz_arr_ptr = _make_fp_buffers(2)
    N, _ = process_areaperils_in_footprint(ev, present, True, fp_ap_inds, fp_event_rps, fp_haz_arr_ptr)

    assert N == 2
    assert int(fp_event_rps[0]) == 20
    assert int(fp_event_rps[1]) == 50


def test_process_areaperils_event_rp_empty_when_non_dynamic():
    """No areaperils with event_rp are populated for non-dynamic footprints (dynamic_footprint=None)."""
    ev = np.zeros(1, dtype=EventDynamic)
    ev[0]['areaperil_id'] = 1
    ev[0]['return_period'] = 30
    ev[0]['probability'] = 1.0
    ev[0]['intensity_bin_id'] = 1
    ev[0]['intensity'] = 0

    present = _make_present_areaperils(1)
    fp_ap_inds, fp_event_rps, fp_haz_arr_ptr = _make_fp_buffers(1)
    N, _ = process_areaperils_in_footprint(ev, present, None, fp_ap_inds, fp_event_rps, fp_haz_arr_ptr)

    # event_rps is not written for non-dynamic, N tells us how many areaperils were found
    assert N == 1


def test_process_areaperils_excludes_absent_areaperil():
    """Areaperils not in present_areaperils are excluded."""
    ev = np.zeros(2, dtype=EventDynamic)
    ev[0]['areaperil_id'] = 1
    ev[0]['return_period'] = 20
    ev[0]['probability'] = 1.0
    ev[0]['intensity_bin_id'] = 1
    ev[0]['intensity'] = 100
    ev[1]['areaperil_id'] = 2  # NOT in present
    ev[1]['return_period'] = 50
    ev[1]['probability'] = 1.0
    ev[1]['intensity_bin_id'] = 2
    ev[1]['intensity'] = 200

    present = _make_present_areaperils(1)  # only areaperil 1
    fp_ap_inds, fp_event_rps, fp_haz_arr_ptr = _make_fp_buffers(2)
    N, _ = process_areaperils_in_footprint(ev, present, True, fp_ap_inds, fp_event_rps, fp_haz_arr_ptr)

    assert N == 1
    # AP 1 in an id_index built from [1] has dense index 0
    assert fp_ap_inds[0] == 0


def test_process_areaperils_multi_bin_areaperil_uses_first_record_rp():
    """When an areaperil has multiple probability records, the RP is taken from the first record."""
    ev = np.zeros(3, dtype=EventDynamic)
    # areaperil 1 has 2 records (different intensity bins, same RP)
    ev[0]['areaperil_id'] = 1
    ev[0]['return_period'] = 25
    ev[0]['probability'] = 0.6
    ev[0]['intensity_bin_id'] = 1
    ev[0]['intensity'] = 80
    ev[1]['areaperil_id'] = 1
    ev[1]['return_period'] = 25
    ev[1]['probability'] = 0.4
    ev[1]['intensity_bin_id'] = 2
    ev[1]['intensity'] = 120
    # areaperil 2 has 1 record
    ev[2]['areaperil_id'] = 2
    ev[2]['return_period'] = 100
    ev[2]['probability'] = 1.0
    ev[2]['intensity_bin_id'] = 3
    ev[2]['intensity'] = 200

    present = _make_present_areaperils(1, 2)
    fp_ap_inds, fp_event_rps, fp_haz_arr_ptr = _make_fp_buffers(2)
    N, haz_pdf = process_areaperils_in_footprint(ev, present, True, fp_ap_inds, fp_event_rps, fp_haz_arr_ptr)

    assert N == 2
    assert int(fp_event_rps[0]) == 25
    assert int(fp_event_rps[1]) == 100
    # Both probability records for areaperil 1 should be in haz_pdf
    assert len(haz_pdf) == 3


# ---------------------------------------------------------------------------
# Tests: compute_event_losses RP protection
# ---------------------------------------------------------------------------

def test_rp_protection_zeros_all_losses_when_event_rp_below_item_rp():
    """
    When event_rp (12) < item return_period (25), all losses for that item
    must be zero regardless of the vulnerability function.
    """
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_BELOW,     # 12
        item_rp=ITEM_RP_PROTECTION,  # 25
    )
    compute_event_losses(*args)

    # Every row of the losses column for item_j=0 must be 0
    assert np.all(losses[:, 0] == 0.0), (
        f"Expected all-zero losses for RP-protected item, got {losses[:, 0]}"
    )


def test_rp_protection_does_not_zero_losses_when_event_rp_equals_item_rp():
    """When event_rp == item_rp the protection does not trigger; losses are non-zero."""
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=ITEM_RP_PROTECTION,  # 25 == 25
        item_rp=ITEM_RP_PROTECTION,   # 25
    )
    compute_event_losses(*args)

    # At least the mean loss should be non-zero (vulnerability always produces max damage)
    assert np.any(losses[:, 0] != 0.0), (
        f"Expected non-zero losses when event_rp == item_rp, got {losses[:, 0]}"
    )


def test_rp_protection_does_not_zero_losses_when_event_rp_above_item_rp():
    """When event_rp (50) > item_rp (25) the protection does not trigger."""
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_ABOVE,     # 50
        item_rp=ITEM_RP_PROTECTION,  # 25
    )
    compute_event_losses(*args)

    assert np.any(losses[:, 0] != 0.0), (
        f"Expected non-zero losses when event_rp > item_rp, got {losses[:, 0]}"
    )


def test_rp_protection_does_not_trigger_when_item_rp_is_zero():
    """When item return_period is 0 (no protection configured), losses are non-zero."""
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_BELOW,  # 12 — would trigger if item_rp > 0
        item_rp=np.int32(0),      # no protection
    )
    compute_event_losses(*args)

    assert np.any(losses[:, 0] != 0.0), (
        f"Expected non-zero losses when item_rp=0, got {losses[:, 0]}"
    )


def test_rp_protection_only_affects_protected_items():
    """
    In a two-item coverage, only the item with event_rp < item_rp gets zeroed;
    the other item retains its losses.
    """
    sample_size = 0
    Ndamage_bins = 2
    Nintensity_bins = 1

    compute_info = np.zeros(1, dtype=gulmc_compute_info_type)[0]
    compute_info['event_id'] = EVENT_ID
    compute_info['Ndamage_bins_max'] = Ndamage_bins
    compute_info['loss_threshold'] = 0.0
    compute_info['alloc_rule'] = 0
    compute_info['effective_damageability'] = 1
    compute_info['max_bytes_per_item'] = 2048
    compute_info['cursor'] = 0
    compute_info['coverage_i'] = 0
    compute_info['coverage_n'] = 1
    # the cdf cache's counter starts past its one slot, so the groups' tags, all 0, read as expired (see run)
    compute_info['mixed_cdf_cache_ctr'] = 2

    coverages = np.zeros(2, dtype=coverage_type)
    coverages[COVERAGE_ID]['tiv'] = TIV
    coverages[COVERAGE_ID]['max_items'] = 2
    coverages[COVERAGE_ID]['start_items'] = 0
    coverages[COVERAGE_ID]['cur_items'] = 2

    coverage_ids = np.array([COVERAGE_ID], dtype=np.uint32)

    full_dtype = np.dtype([
        ('item_id', np.int32), ('coverage_id', np.uint32), ('areaperil_id', np.uint32),
        ('vulnerability_id', np.int32), ('group_id', np.uint32),
        ('peril_correlation_group', np.int32), ('damage_correlation_value', np.float32),
        ('hazard_group_id', np.int32), ('hazard_correlation_value', np.float32),
        ('vulnerability_idx', oasis_int),
        ('blended_areaperil_idx', oasis_int),
        ('intensity_adjustment', np.int32),
        ('return_period', np.int32), ('peril_id', np.int32),
        ('group_seq_id', np.int32), ('hazard_group_seq_id', np.int32),
    ])
    items = np.zeros(2, dtype=full_dtype)
    for i in range(2):
        items[i]['item_id'] = i + 1
        items[i]['coverage_id'] = COVERAGE_ID
        items[i]['areaperil_id'] = AREAPERIL_ID
        items[i]['vulnerability_id'] = VULN_ID
        items[i]['group_id'] = 1
        items[i]['vulnerability_idx'] = 0
        items[i]['peril_id'] = PERIL_ID
        items[i]['group_seq_id'] = 0
        items[i]['hazard_group_seq_id'] = 0
    # Item 0: RP-protected (event_rp=12 < item_rp=25) → zero loss
    items[0]['return_period'] = ITEM_RP_PROTECTION  # 25
    # Item 1: not protected (event_rp=12, item_rp=0) → non-zero loss
    items[1]['return_period'] = 0

    items_event_data = np.zeros(2, dtype=items_MC_data_type)
    items_event_data['listed'] = -1   # computed for every sample, not listed (see prepare_event_samples)
    items_event_data['packed_buildings'] = 1      # one building each: the unpacked identity
    items_event_data[0]['item_id'] = 1
    items_event_data[0]['item_idx'] = 0
    items_event_data[0]['return_period'] = ITEM_RP_PROTECTION
    items_event_data[1]['item_id'] = 2
    items_event_data[1]['item_idx'] = 1
    items_event_data[1]['return_period'] = 0

    # each item its own group, of one group areaperil (K = 1), both on the same areaperil
    item_mixed_cdf_groups = np.arange(2, dtype=np.int32)
    item_areaperil_ja_offsets = np.array([0, 1, 2], dtype=oasis_int)
    item_areaperil_ja_cell_groups = np.arange(2, dtype=np.int32)
    item_areaperil_ja_member_blocks = np.zeros(2, dtype=np.int32)
    item_areaperil_haz_arr_i = np.ones(2, dtype=oasis_int)  # both read areaperil 1
    # 12 < 25, so item 0 is protected; irrelevant for item 1, whose item_rp is 0
    item_areaperil_event_rp = np.full(2, EVENT_RP_BELOW, dtype=np.int32)
    blended_areaperil_ja_offsets = np.array([0, 1], dtype=oasis_int)
    blended_areaperil_ja_probabilities = np.ones(1, dtype=np.float64)

    haz_pdf = np.zeros(1, dtype=haz_arr_type)
    haz_pdf[0]['probability'] = 1.0
    haz_pdf[0]['intensity_bin_id'] = HAZ_BIN_ID
    haz_pdf[0]['intensity'] = HAZ_INTENSITY
    haz_arr_ptr = np.array([0, 0, 1], dtype=np.int64)  # the event's areaperils numbered from 1

    vuln_array = np.zeros((1, Ndamage_bins, Nintensity_bins), dtype=oasis_float)
    vuln_array[0, 1, 0] = 1.0
    conditional_vuln_array = np.zeros((0, Ndamage_bins, Ndamage_bins), dtype=oasis_float)
    # int64 as build_structures produces it, so this exercises the specialisation the engine compiles
    vuln_idx_to_cond_idx = np.full(vuln_array.shape[0], -1, dtype=np.int64)

    damage_bins = np.zeros(Ndamage_bins, dtype=damagebin_dtype)
    damage_bins[0] = (0, 0.0, 0.5, 0.25, 0)
    damage_bins[1] = (0, 0.5, 1.0, 0.75, 0)

    table_args = _table_args(vuln_array, conditional_vuln_array, vuln_idx_to_cond_idx)

    losses = np.zeros((sample_size + 6, 2), dtype=oasis_float)

    vuln_adj = np.ones(1, dtype=oasis_float)
    haz_eps_ij = np.zeros((1, 1), dtype=np.float64)
    damage_eps_ij = np.zeros((1, 1), dtype=np.float64)
    norm_inv_parameters = np.zeros(1, dtype=NormInversionParameters)[0]
    norm_inv_cdf = np.zeros(1, dtype=np.float64)
    norm_cdf = np.zeros(1, dtype=np.float64)
    vuln_z_unif = np.zeros(1, dtype=np.float64)
    haz_z_unif = np.zeros(1, dtype=np.float64)
    byte_mv = np.zeros(PIPE_CAPACITY * 2, dtype='b')

    intensity_bin_peril_ids = np.array([PERIL_ID], dtype=np.int32)
    intensity_bins = np.zeros((1, int(HAZ_INTENSITY) + 1), dtype=np.int32)
    intensity_bins[0, HAZ_INTENSITY] = HAZ_BIN_ID

    # one block per building; a single building here, so this is the unpacked N == 1 case
    # the coverage's sample losses: one run of S per item, the first item's at 0
    sample_losses = np.zeros(max(sample_size, 1) * losses.shape[1], dtype=oasis_float)
    # float64 to match the precision write_losses accumulates a summed item at
    # only a summed, correlated item reads these; the RP path never does
    loss_correlation_by_item = np.zeros(losses.shape[1], dtype=oasis_float)
    hermite_coeffs = np.zeros(HERMITE_TERMS, dtype=np.float64)
    # the draws are materialised per rng group; the seeds and
    # scratch below are allocated but never read
    vuln_rndms_base = np.zeros((1, max(sample_size, 1)), dtype=np.float64)
    haz_rndms_base = np.zeros((1, max(sample_size, 1)), dtype=np.float64)
    vuln_seeds = np.zeros(8, dtype=np.int64)
    haz_seeds = np.zeros(8, dtype=np.int64)
    vuln_draw_scratch = np.zeros(max(sample_size, 1), dtype=np.float64)
    haz_draw_scratch = np.zeros(max(sample_size, 1), dtype=np.float64)
    perm_scratch = np.zeros(max(sample_size, 1), dtype=np.float64)

    # coverage dependency inactive (do_coverage_dependency defaults to 0): depth 0, empty stacks
    compute_depth = np.zeros(len(coverage_ids), dtype=np.int32)
    coverage_has_dependents = np.zeros(len(coverages), dtype=np.int8)
    source_damage_bin_stack = np.zeros((1, 1, max(sample_size, 1)), dtype=np.int32)
    source_eff_damage_cdf_stack = np.zeros((1, 1, Ndamage_bins), dtype=oasis_float)
    source_eff_damage_cdf_len_stack = np.zeros((1, 1), dtype=np.int64)

    compute_event_losses(
        compute_info, coverages, coverage_ids, items_event_data, items, item_mixed_cdf_groups,
        item_areaperil_ja_offsets, item_areaperil_ja_cell_groups, item_areaperil_ja_member_blocks,
        item_areaperil_haz_arr_i, item_areaperil_event_rp, *_haz_group_areaperils(item_areaperil_ja_offsets),
        blended_areaperil_ja_offsets, blended_areaperil_ja_probabilities,
        np.zeros(item_mixed_cdf_groups.shape[0], dtype=np.int64), np.empty((1, Ndamage_bins), dtype=oasis_float), np.zeros(1, dtype=np.int32),
        np.zeros((0, 2, HERMITE_TERMS)), 1,
        sample_size, haz_pdf, haz_arr_ptr, *table_args, damage_bins,
        losses, vuln_adj,
        haz_eps_ij, damage_eps_ij,
        norm_inv_parameters, norm_inv_cdf, norm_cdf, vuln_z_unif, haz_z_unif,
        byte_mv, True, intensity_bin_peril_ids, intensity_bins,
        sample_losses, loss_correlation_by_item, hermite_coeffs,
        vuln_rndms_base, haz_rndms_base, *_no_norm_rows(vuln_rndms_base, haz_rndms_base),
        vuln_seeds, haz_seeds, vuln_draw_scratch, haz_draw_scratch, perm_scratch,
        *_NO_SPARSE_SAMPLES, *_per_run_scratch(intensity_bins),
        coverage_has_dependents, compute_depth, source_damage_bin_stack, source_eff_damage_cdf_stack,
        source_eff_damage_cdf_len_stack,
    )

    # Item 0 (RP-protected): all losses must be zero
    assert np.all(losses[:, 0] == 0.0), (
        f"Expected zero losses for RP-protected item 0, got {losses[:, 0]}"
    )
    # Item 1 (not protected): mean loss must be non-zero
    assert np.any(losses[:, 1] != 0.0), (
        f"Expected non-zero losses for unprotected item 1, got {losses[:, 1]}"
    )


# ---------------------------------------------------------------------------
# Tests: RP protection interaction with coverage dependency
# ---------------------------------------------------------------------------

def test_rp_protection_records_no_damage_source_state_for_dependents():
    """
    A protected item is skipped before both source-state recording sites (sample_item_losses and
    the effective-damage-CDF block), but a dependent coverage below it in the DFS still reads
    ``source_*_stack[depth, item_j]``. The protected item must therefore leave "no damage" there
    (per-sample damage bin 0, point-mass CDF on bin 0) rather than whatever the previously
    processed coverage wrote.
    """
    args, losses, sample_losses = _make_compute_event_losses_args(event_rp=EVENT_RP_BELOW, item_rp=ITEM_RP_PROTECTION)
    compute_info = args[0]
    compute_info['do_coverage_dependency'] = 1

    source_damage_bin_stack, source_eff_damage_cdf_stack, source_eff_damage_cdf_len_stack = args[-3:]
    # stale state from a previously processed coverage at the same (depth, item_j)
    source_damage_bin_stack[0, 0, :] = 1
    source_eff_damage_cdf_stack[0, 0, :] = [0.0, 1.0]
    source_eff_damage_cdf_len_stack[0, 0] = 2

    assert compute_event_losses(*args) is True
    assert np.all(losses == 0.0), "protected item still yields zero losses"
    assert np.all(sample_losses == 0.0), "protected item still yields zero samples"

    assert np.all(source_damage_bin_stack[0, 0, :] == 0), \
        "protected source must expose damage bin 0 to its dependents, not the stale bin"
    assert source_eff_damage_cdf_len_stack[0, 0] == 1
    np.testing.assert_allclose(source_eff_damage_cdf_stack[0, 0, 0], 1.0)


def test_rp_protection_leaves_source_stacks_untouched_without_dependency():
    """Without coverage dependency the stacks are unused, so the protected path must not touch
    them (they are dummy-sized arrays in that configuration)."""
    args, _, _ = _make_compute_event_losses_args(event_rp=EVENT_RP_BELOW, item_rp=ITEM_RP_PROTECTION)
    assert args[0]['do_coverage_dependency'] == 0

    source_damage_bin_stack, source_eff_damage_cdf_stack, source_eff_damage_cdf_len_stack = args[-3:]
    source_damage_bin_stack[0, 0, :] = 7
    source_eff_damage_cdf_len_stack[0, 0] = 2

    assert compute_event_losses(*args) is True
    assert np.all(source_damage_bin_stack[0, 0, :] == 7)
    assert source_eff_damage_cdf_len_stack[0, 0] == 2


@pytest.mark.parametrize("n_haz_records", [1, 2], ids=["single-hazard-bin", "multi-hazard-bin"])
def test_rp_protection_zeros_samples_and_analytics_whatever_the_bin_count(n_haz_records):
    """A protected item is skipped whole: the samples AND the analytic sidx (mean, std dev, max
    loss) are all zero. The return period is a per-item-event value, not a per-hazard-bin one, so
    the number of footprint hazard records for the item's areaperil must not change this.
    """
    sample_size = 8
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_BELOW, item_rp=ITEM_RP_PROTECTION,
        sample_size=sample_size, n_haz_records=n_haz_records)
    assert compute_event_losses(*args) is True
    assert np.all(losses == 0.0), f"protected item reported {losses[:, 0]}"
    assert np.all(sample_losses == 0.0), f"protected item reported samples {sample_losses[:sample_size]}"

    # the same item unprotected does have losses, so the assertion above is not vacuous
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_BELOW, item_rp=0,
        sample_size=sample_size, n_haz_records=n_haz_records)
    assert compute_event_losses(*args) is True
    assert (sample_losses[:sample_size] > 0).all()
    assert losses[MEAN_IDX, 0] > 0 and losses[MAX_LOSS_IDX, 0] > 0


@pytest.mark.parametrize("n_haz_records", [1, 2], ids=["single-hazard-bin", "multi-hazard-bin"])
def test_rp_protection_applies_to_a_dependent_item(n_haz_records):
    """RP protection is upstream of how an item's damage is computed, so a dependent coverage's own
    return period protects it just like any other item's — even though its hazard axis is its
    source's damage bins rather than the footprint's, and whatever the footprint record count.
    """
    sample_size = 8
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_BELOW, item_rp=ITEM_RP_PROTECTION,
        sample_size=sample_size, n_haz_records=n_haz_records, dependent=True)
    assert compute_event_losses(*args) is True
    assert np.all(losses == 0.0), f"protected dependent reported {losses[:, 0]}"
    assert np.all(sample_losses == 0.0), f"protected dependent reported samples {sample_losses[:sample_size]}"

    # unprotected, the dependent is driven by its fully damaged source and does have losses
    args, losses, sample_losses = _make_compute_event_losses_args(
        event_rp=EVENT_RP_BELOW, item_rp=0,
        sample_size=sample_size, n_haz_records=n_haz_records, dependent=True)
    assert compute_event_losses(*args) is True
    assert (sample_losses[:sample_size] > 0).all()
