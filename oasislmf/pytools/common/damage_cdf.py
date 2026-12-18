"""Effective damage cdfs, as gulmc and getmodel compute them.

Both engines take an areaperil's damage distribution for an event from the same pieces, so the cdf
gulpy reads from getmodel is the one gulmc samples under effective damageability:

- ``build_cdf_table``: the vulnerability pdfs as damage cdfs, one contiguous row per (vulnerability,
  intensity bin), built once.
- ``pdf_to_cdf``: the areaperil's hazard records, cut where their cumulative probability reaches 1.
- ``convolve_damage_cdf``: the damage cdf rows weighted by that hazard.
- ``add_cdf_row`` and ``add_no_loss_mass``: a blended areaperil's cdf, its live areaperils' cdfs
  weighted by probability and the rest of the mass on damage bin index 0 (bin_index 1).

A ``cdf_table`` is one of the two tables ``build_cdf_table`` makes, ``cdf_table[row, condition, damage_bin]``:
``vuln_cdf``, whose condition is the intensity bin id, or ``cond_cdf`` (coverage dependency), whose
condition is the source coverage's damage bin id. Its ``cdf_table_lengths[row, condition]`` give each
row's length as a cdf.

A vulnerability is read through a member block: ``vuln_member_ja_offsets[block]`` to
``[block + 1]`` index ``vuln_member_ja_rows`` (rows of the ``cdf_table``) and ``vuln_member_ja_weights``.
An ordinary vulnerability is the block holding itself with weight 1, an aggregate one its members
with their weights.
"""
import numba as nb
import numpy as np

from oasislmf.pytools.common.data import oasis_float
from oasislmf.utils.exceptions import OasisException

# a cumulative probability at or above this has reached 1, to float32 precision
CDF_ONE = 0.999999940


@nb.njit(cache=True, fastmath=True)
def get_last_non_empty(cdf, bin_i):
    """Remove empty bucket from the end

    Args:
        cdf: cumulative distribution
        bin_i: last valid bin index

    Returns:
        last bin index with an increased in the cdf
    """
    last_prob = cdf[bin_i]
    while bin_i > 0 and cdf[bin_i - 1] == last_prob:
        bin_i -= 1
    return bin_i


@nb.njit(cache=True, fastmath=True)
def pdf_to_cdf(pdf, n_pdf, cdf):
    """Write the cumulative distribution of ``pdf[:n_pdf]`` into ``cdf`` and return its valid length.

    The cdf stops once it reaches 1 (to float32 precision) and drops trailing bins that add no
    probability, so the returned length can be shorter than ``n_pdf``. It returns a length rather
    than a ``cdf[:n]`` slice so the per-item loop creates no array view (see the refcount note in common/event_stream.py).
    """
    cumsum = np.float64(0.)
    i = 0
    while i < n_pdf:
        cumsum += pdf[i]
        cdf[i] = cumsum
        i += 1
        if cumsum >= CDF_ONE:
            break
    return get_last_non_empty(cdf, i - 1) + 1


@nb.njit(cache=True)
def build_cdf_table(pdf):
    """Turn damage pdfs into damage cdfs, one row per condition.

    ``pdf[v, d, c]`` is the probability of damage bin ``d`` for vulnerability ``v`` under condition
    ``c + 1``: intensity bin id ``c + 1`` for a vulnerability, source damage bin id ``c + 1`` for a
    conditional one. The table is ``cdf[v, c, d]``, the damage axis last so a row is contiguous, and
    is indexed by the condition id itself: its condition 0 is no damage, which a dynamic footprint
    gives an intensity its intensity_bin_dict leaves without a bin. A row is the running sum over
    the whole damage axis, so it can be read at any bin; no damage, and a condition with no
    probability at all, is a point mass on damage bin index 0 (bin_index 1), which must be the zero-damage bin.

    The second array is each row's length as a cdf: up to the first bin that reaches 1 to float
    precision, less the bins it ends flat on. Sampling searches no further.
    """
    n_rows, n_damage_bins, n_conditions = pdf.shape
    cdf = np.ones((n_rows, n_conditions + 1, max(n_damage_bins, 1)), dtype=oasis_float)
    lengths = np.ones((n_rows, n_conditions + 1), dtype=np.int32)
    for v in range(n_rows):
        for c in range(n_conditions):
            total = np.float64(0.)
            for d in range(n_damage_bins):
                total += pdf[v, d, c]
            if total <= 0.:
                continue
            cumsum = np.float64(0.)
            length = -1
            for d in range(n_damage_bins):
                cumsum += pdf[v, d, c]
                cdf[v, c + 1, d] = cumsum
                if length < 0 and cumsum >= CDF_ONE:
                    length = d
            if length < 0:
                length = n_damage_bins - 1
            lengths[v, c + 1] = get_last_non_empty(cdf[v, c + 1], length) + 1
    return cdf, lengths


@nb.njit(cache=True, fastmath=True, inline='always')
def cdf_length(cdf, n_bins):
    """The length of a cdf held in its first ``n_bins`` entries.

    Up to the first bin that reaches 1 to float precision, less the bins it ends flat on: the rule
    ``pdf_to_cdf`` applies, for a cdf summed over its whole width.
    """
    bin_i = 0
    while bin_i < n_bins - 1 and cdf[bin_i] < CDF_ONE:
        bin_i += 1
    return get_last_non_empty(cdf, bin_i) + 1


@nb.njit(cache=True, fastmath=True, inline='always')
def add_member_cdfs(acc, weight, cdf_table, vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights, block, condition,
                    n_bins):
    """Add ``weight`` times a member block's damage cdf under one condition into the first ``n_bins`` of ``acc``.

    ``cdf_table`` is ``vuln_cdf`` or ``cond_cdf`` (see the module docstring), and ``condition`` its condition id.
    """
    for member in range(vuln_member_ja_offsets[block], vuln_member_ja_offsets[block + 1]):
        member_weight = weight * vuln_member_ja_weights[member]
        row = vuln_member_ja_rows[member]
        for damage_bin_i in range(n_bins):
            acc[damage_bin_i] += member_weight * cdf_table[row, condition, damage_bin_i]


@nb.njit(cache=True, fastmath=True, inline='always')
def convolve_damage_cdf(acc, cdf_table, cdf_table_lengths, vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights,
                        block, condition_ids, condition_probs, n_conditions):
    """Write into ``acc`` a member block's damage cdf weighted by a distribution over its conditions; return its length.

    A condition is an intensity bin for a vulnerability (the distribution is the areaperil's hazard)
    or a source damage bin for a conditional one (the source's damage pmf). ``condition_ids`` are
    the ids, intensity bin or source damage bin, which index ``cdf_table`` as they are (see
    ``build_cdf_table``). The sum runs only as far as the longest cdf in it: past its length every
    row has reached 1, so the result can end no later. Only that many entries of ``acc`` are written.
    """
    n_bins = 1
    for condition_i in range(n_conditions):
        if condition_probs[condition_i] > 0.:
            condition = condition_ids[condition_i]
            for member in range(vuln_member_ja_offsets[block], vuln_member_ja_offsets[block + 1]):
                n_bins = max(n_bins, cdf_table_lengths[vuln_member_ja_rows[member], condition])
    for damage_bin_i in range(n_bins):
        acc[damage_bin_i] = 0.
    for condition_i in range(n_conditions):
        probability = condition_probs[condition_i]
        if probability > 0.:
            add_member_cdfs(acc, probability, cdf_table, vuln_member_ja_offsets, vuln_member_ja_rows, vuln_member_ja_weights,
                            block, condition_ids[condition_i], n_bins)
    return cdf_length(acc, n_bins)


@nb.njit(cache=True, fastmath=True, inline='always')
def add_cdf_row(acc, weight, cdf_rows, row, row_bins, n_bins):
    """Add ``weight`` times a stored cdf into the first ``n_bins`` of ``acc``.

    The cdf is ``cdf_rows[row]``, valid for its first ``row_bins`` entries; past them it reads as its
    last value, the 1 it reached.
    """
    for damage_bin_i in range(n_bins):
        acc[damage_bin_i] += weight * cdf_rows[row, min(damage_bin_i, row_bins - 1)]


def check_zero_loss_bin(damage_bins):
    """Refuse a damage bin dictionary whose damage bin 1 is not the zero-loss bin [0, 0].

    For a model that can give no damage: a blended areaperil's share no live areaperil carries, or a
    dynamic footprint's intensity bin 0. Both engines put that mass on damage bin 1
    (``add_no_loss_mass``), which would otherwise lose money where it should lose nothing.
    """
    if not (damage_bins[0]['bin_from'] == 0. and damage_bins[0]['bin_to'] == 0.):
        raise OasisException(
            "this model can give no damage, which must then be damage bin 1 of the damage_bin_dict, a zero-damage "
            f"bin [0, 0], but it is [{damage_bins[0]['bin_from']}, {damage_bins[0]['bin_to']}].")


@nb.njit(cache=True, fastmath=True, inline='always')
def add_no_loss_mass(acc, live_probability, n_bins):
    """Close a blended areaperil's cdf: the mass no live areaperil carries goes on damage bin index 0 (bin_index 1).

    ``acc`` holds its live areaperils' cdfs weighted by probability (``add_cdf_row``), summing to
    ``live_probability``. The rest -- dead areaperils, placements no areaperil covers, a float weight
    shortfall -- loses nothing. **Damage bin index 0 (bin_index 1) must therefore be the zero-loss
    bin** of the damage bin dictionary, which is the convention every Oasis model follows.
    """
    for damage_bin_i in range(n_bins):
        acc[damage_bin_i] += 1. - live_probability
