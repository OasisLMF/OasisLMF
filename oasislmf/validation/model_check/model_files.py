__all__ = [
    'VulnerabilityData',
    'FootprintSummary',
    'check_damage_bins',
    'load_vulnerability',
    'check_vulnerability',
    'scan_footprint',
    'check_event_files',
    'check_aggregate_vulnerability',
    'read_lossfactor_amplification_ids',
]

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pyarrow.parquet as pq

from ...pytools.aal.manager import event_id_dtype
from ...pytools.common.data import areaperil_int, vulnerability_bin_header_type, vulnerability_dtype
from ...pytools.common.input_files import read_occurrence_bin, read_periods, read_returnperiods
from ...pytools.getmodel.common import (footprint_index_filename, incomplete_zvuln_pair_msg, zfootprint_index_filename,
                                        zvulnerability_filename, zvulnerability_index_filename)
from ...pytools.getmodel.footprint import (Footprint, FootprintBin, FootprintBinZ, FootprintParquet, FootprintParquetChunk,
                                           FootprintParquetDynamic)
from ...pytools.getmodel.manager import VulnerabilityIndex_dtype, VulnerabilityRow_dtype, decompress_vulns_bin_idx, get_damage_bins
from ...pytools.getmodel.vulnerability import parquetvulnerability_meta_filename, vulnerability_dataset
from ...pytools.gulmc.aggregate import read_aggregate_vulnerability, read_vulnerability_weights
from ...pytools.gulmc.common import DAMAGE_TYPE_DEFAULT, VALID_DAMAGE_TYPE
from ...pytools.pla.structure import read_lossfactors
from .report import ERROR, INFO, WARNING

PROB_TOLERANCE = 1e-4
# given the areaperils to read, these keep only their rows; the binary and csv footprints only skip events that have none
ROW_FILTERING_FOOTPRINTS = (FootprintParquet, FootprintParquetChunk)


class _Collector:
    """Count occurrences of a problem and keep the first few examples."""

    def __init__(self, max_examples=10):
        self.count = 0
        self.examples = []
        self.max_examples = max_examples

    def add(self, examples, count=None):
        count = len(examples) if count is None else count
        self.count += count
        room = self.max_examples - len(self.examples)
        if room > 0:
            self.examples.extend(list(examples)[:room])

    def report(self, report, level, check, message):
        if self.count:
            report.add(level, check, message, self.examples, count=self.count)
        else:
            report.ok(check)


@dataclass
class VulnerabilityData:
    source: str
    available_ids: np.ndarray
    num_damage_bins: int = None
    rows: np.ndarray = None


@dataclass
class FootprintSummary:
    num_intensity_bins: int = None
    events_checked: int = 0
    sampled: bool = False
    missing_events: list = field(default_factory=list)
    hit_areaperils: np.ndarray = None
    hit_intensity_bins: np.ndarray = None
    areaperil_ids: np.ndarray = None
    areaperil_hit_bins: np.ndarray = None


def check_damage_bins(report, storage):
    """Check the damage bin dictionary against what the kernels assume.

    Reports:
        ``damage_bin_dict.exists``: no damage_bin_dict file (error).
        ``damage_bin_dict.contiguous``: ``bin_index`` is not 1..N in row order; the runtime indexes by row (error).
        ``damage_bin_dict.from_to``: ``bin_from`` > ``bin_to`` (error).
        ``damage_bin_dict.interpolation``: interpolation outside ``[bin_from, bin_to]`` (error).
        ``damage_bin_dict.overlap``: a bin starts below the previous bin of the same ``damage_type`` (warning).
        ``damage_bin_dict.damage_type``: unknown ``damage_type``, which the run reads as 0 (warning).
        ``damage_bin_dict.zero_bin``: bin 1 is not the point bin ``[0, 0]``, so intensities a function leaves undefined give inf or
        zeroed losses (warning).
        ``damage_bin_dict.zero_bin_per_type``: a later ``damage_type`` block does not start with ``[0, 0]`` (info).

    The two block checks read an unknown ``damage_type`` as 0, as the run does; such values are often the legacy ktools
    ``interval_type`` codes (1200 to 1203).

    Args:
        report (CheckReport): report the findings are added to.
        storage (BaseStorage): storage for the model data.

    Returns:
        np.ndarray | None: the damage bins, or None if the file is missing.
    """
    try:
        bins = get_damage_bins(storage)
    except FileNotFoundError as e:
        report.error('damage_bin_dict.exists', str(e))
        return None

    n = len(bins)
    row_ids = np.arange(1, n + 1)
    misplaced = bins['bin_index'] != row_ids
    report.missing('damage_bin_dict.contiguous',
                   'bin_index is not 1..N in row order; the runtime indexes damage bins by row position',
                   [f'row {r}: bin_index {b}' for r, b in zip(row_ids[misplaced], bins['bin_index'][misplaced])])
    report.missing('damage_bin_dict.from_to', 'bin_from is greater than bin_to',
                   bins['bin_index'][bins['bin_from'] > bins['bin_to']].tolist())
    outside = (bins['interpolation'] < bins['bin_from'] - PROB_TOLERANCE) | (bins['interpolation'] > bins['bin_to'] + PROB_TOLERANCE)
    report.missing('damage_bin_dict.interpolation', 'interpolation lies outside [bin_from, bin_to]',
                   bins['bin_index'][outside].tolist())
    known_type = np.isin(bins['damage_type'], list(VALID_DAMAGE_TYPE))
    damage_type = np.where(known_type, bins['damage_type'], DAMAGE_TYPE_DEFAULT)
    type_order = np.argsort(damage_type, kind='stable')
    by_type, sorted_type = bins[type_order], damage_type[type_order]
    same_type = sorted_type[1:] == sorted_type[:-1]
    overlap = same_type & (by_type['bin_from'][1:] < by_type['bin_to'][:-1] - PROB_TOLERANCE)
    report.missing('damage_bin_dict.overlap', 'bin_from is below the previous bin_to of the same damage_type (bins overlap)',
                   by_type['bin_index'][1:][overlap].tolist(), level=WARNING)
    report.missing('damage_bin_dict.damage_type',
                   f'damage_type is not one of {sorted(VALID_DAMAGE_TYPE)}; the run reads it as {DAMAGE_TYPE_DEFAULT}, so losses are a '
                   'fraction of TIV when the last damage bin a function reaches has bin_to <= 1, and absolute otherwise',
                   bins['bin_index'][~known_type].tolist(), level=WARNING)
    if n and not (bins['bin_from'][0] == 0 and bins['bin_to'][0] == 0):
        report.warning('damage_bin_dict.zero_bin',
                       'first damage bin is not the point bin [0, 0]; an intensity a vulnerability function leaves undefined then gives inf '
                       'losses (gul alloc rule 0) or zeroes the losses of its coverage (rules 1 and 2) instead of zero loss')
    else:
        report.ok('damage_bin_dict.zero_bin')
    _, first_of_type = np.unique(damage_type, return_index=True)
    first_of_type = first_of_type[first_of_type > 0]
    not_point = (bins['bin_from'][first_of_type] != 0) | (bins['bin_to'][first_of_type] != 0)
    report.missing('damage_bin_dict.zero_bin_per_type',
                   'first bin of a damage_type block is not the point bin [0, 0]; functions on that block cannot give exactly zero loss',
                   [f'damage_type {t}: bin {b}' for t, b in zip(damage_type[first_of_type][not_point],
                                                                bins['bin_index'][first_of_type][not_point])], level=INFO)
    return bins


def _rows_from_idx(report, vulns_bin, vulns_idx, header_size):
    row_size = VulnerabilityRow_dtype.itemsize
    starts = (vulns_idx['offset'].astype(np.int64) - header_size) // row_size
    counts = vulns_idx['size'].astype(np.int64) // row_size
    bad = ((vulns_idx['offset'].astype(np.int64) - header_size) % row_size != 0) | (starts < 0) | (starts + counts > len(vulns_bin))
    report.missing('vulnerability.idx_range', 'vulnerability.idx entries point outside vulnerability.bin; is the idx stale?',
                   np.unique(vulns_idx['vulnerability_id'][bad]).tolist())
    parts = []
    for entry, start, count in zip(vulns_idx[~bad], starts[~bad], counts[~bad]):
        part = np.empty(count, dtype=vulnerability_dtype)
        chunk = vulns_bin[start: start + count]
        part['vulnerability_id'] = entry['vulnerability_id']
        for col in ('intensity_bin_id', 'damage_bin_id', 'probability'):
            part[col] = chunk[col]
        parts.append(part)
    return np.concatenate(parts) if parts else np.empty(0, dtype=vulnerability_dtype)


def _rows_from_parquet(df, num_damage_bins, num_intensity_bins):
    parts = []
    for vuln_id, arr in zip(df['vulnerability_id'].to_numpy(), df['vuln_array'].to_numpy()):
        arr = np.asarray(arr).reshape(num_damage_bins, num_intensity_bins)
        damage_i, intensity_i = np.nonzero(arr)
        part = np.empty(len(damage_i), dtype=vulnerability_dtype)
        part['vulnerability_id'] = vuln_id
        part['intensity_bin_id'] = intensity_i + 1
        part['damage_bin_id'] = damage_i + 1
        part['probability'] = arr[damage_i, intensity_i]
        parts.append(part)
    return np.concatenate(parts) if parts else np.empty(0, dtype=vulnerability_dtype)


def load_vulnerability(report, model_storage, vuln_ids=None):
    """Load vulnerability rows for ``vuln_ids`` (all rows if None) from whichever format a run would pick.

    Formats are tried in run order: parquet dataset, the zipped ``vulnerability.bin.z`` and ``vulnerability.idx.z`` pair,
    ``vulnerability.bin`` with or without ``vulnerability.idx``, then csv. Compressed rows are decompressed as the run does.

    Reports:
        ``vulnerability.exists``: no vulnerability file in any format (error).
        ``vulnerability.zipped_pair``: only one of ``vulnerability.bin.z`` / ``vulnerability.idx.z``, which the run ignores (warning).
        ``vulnerability.format``: compressed rows that do not decompress, or a bin size that is not a whole number of rows (error).
        ``vulnerability.idx_range``: idx entries pointing outside ``vulnerability.bin``, e.g. a stale idx (error).

    Args:
        report (CheckReport): report the findings are added to.
        model_storage (BaseStorage): storage for the model data.
        vuln_ids (array-like, optional): vulnerability ids to load rows for; None loads every row.

    Returns:
        VulnerabilityData | None: the available ids and loaded rows, or None if nothing could be read.
    """
    header_size = vulnerability_bin_header_type.itemsize
    files = set(model_storage.listdir())
    wanted = None if vuln_ids is None else np.unique(np.asarray(vuln_ids, dtype=vulnerability_dtype['vulnerability_id']))

    if vulnerability_dataset in files:
        with model_storage.open(parquetvulnerability_meta_filename, 'r') as f:
            meta = json.load(f)
        available = np.unique(pq.read_table(vulnerability_dataset, filesystem=model_storage.fs,
                                            columns=['vulnerability_id']).column('vulnerability_id').to_numpy())
        filters = None if wanted is None else [('vulnerability_id', 'in', wanted.tolist())]
        df = pq.read_table(vulnerability_dataset, filesystem=model_storage.fs, columns=['vulnerability_id', 'vuln_array'],
                           filters=filters).to_pandas()
        rows = _rows_from_parquet(df, meta['num_damage_bins'], meta['num_intensity_bins'])
        return VulnerabilityData(vulnerability_dataset, available, meta['num_damage_bins'], rows)

    # zipped files use the ktools names and take priority; a lone half of the pair is ignored, as by get_vulns
    has_zvuln = zvulnerability_filename in files and zvulnerability_index_filename in files
    incomplete_zvuln = incomplete_zvuln_pair_msg(zvulnerability_filename in files, zvulnerability_index_filename in files)
    if incomplete_zvuln:
        report.warning('vulnerability.zipped_pair', f'{incomplete_zvuln}; the run ignores the zipped vulnerability files')
    if has_zvuln or 'vulnerability.bin' in files:
        bin_name, idx_name = ((zvulnerability_filename, zvulnerability_index_filename) if has_zvuln
                              else ('vulnerability.bin', 'vulnerability.idx'))
        source = f'{bin_name}+{idx_name}'
        bin_size = model_storage.fs.size(bin_name)
        with model_storage.open(bin_name, 'rb') as f:
            num_damage_bins = int(np.frombuffer(f.read(header_size), dtype=vulnerability_bin_header_type)['max_damage_bin_idx'][0])
        if has_zvuln or idx_name in files:
            with model_storage.open(idx_name, 'rb') as f:
                vulns_idx = np.frombuffer(f.read(), dtype=VulnerabilityIndex_dtype)
            available = np.unique(vulns_idx['vulnerability_id'])
            # original_size is only set on compressed entries, whatever the file names (see get_vulns)
            if len(vulns_idx) and (vulns_idx['original_size'] > 0).any():
                needed = available if wanted is None else np.intersect1d(available, wanted)
                try:
                    vulns_bin, vulns_idx = decompress_vulns_bin_idx(model_storage, bin_name, vulns_idx, set(needed.tolist()))
                except Exception as e:
                    report.error('vulnerability.format', f'{bin_name} could not be decompressed as the run does: {e}')
                    return VulnerabilityData(source, available, num_damage_bins)
                return VulnerabilityData(source, available, num_damage_bins, _rows_from_idx(report, vulns_bin, vulns_idx, header_size))
            if wanted is not None:
                vulns_idx = vulns_idx[np.isin(vulns_idx['vulnerability_id'], wanted)]
            if (bin_size - header_size) % VulnerabilityRow_dtype.itemsize:
                report.error('vulnerability.format', f'{bin_name} size is not a whole number of 12-byte rows but {idx_name} is '
                             'present; is the idx stale next to a flat 16-byte-row file?')
                return VulnerabilityData(source, available, num_damage_bins)
            with model_storage.with_fileno(bin_name) as f:
                vulns_bin = np.memmap(f, dtype=VulnerabilityRow_dtype, offset=header_size, mode='r')
                rows = _rows_from_idx(report, vulns_bin, vulns_idx, header_size)
            return VulnerabilityData(source, available, num_damage_bins, rows)

        if (bin_size - header_size) % vulnerability_dtype.itemsize:
            report.error('vulnerability.format', f'vulnerability.bin size is not a whole number of {vulnerability_dtype.itemsize}-byte rows')
            return None
        with model_storage.with_fileno('vulnerability.bin') as f:
            vulns = np.memmap(f, dtype=vulnerability_dtype, offset=header_size, mode='r')
            available = np.unique(vulns['vulnerability_id'])
            rows = np.array(vulns if wanted is None else vulns[np.isin(vulns['vulnerability_id'], wanted)])
        return VulnerabilityData('vulnerability.bin', available, num_damage_bins, rows)

    if 'vulnerability.csv' in files:
        with model_storage.open('vulnerability.csv', 'r') as f:
            rows = np.loadtxt(f, dtype=vulnerability_dtype, delimiter=',', skiprows=1, ndmin=1)
        available = np.unique(rows['vulnerability_id'])
        if wanted is not None:
            rows = rows[np.isin(rows['vulnerability_id'], wanted)]
        return VulnerabilityData('vulnerability.csv', available, int(rows['damage_bin_id'].max()) if len(rows) else 0, rows)

    report.error('vulnerability.exists', 'no vulnerability file (parquet dataset, bin or csv) found in the model data')
    return None


def check_vulnerability(report, vuln, damage_bins, num_intensity_bins, zero_bin_is_point=True, hit_intensity_bins=None, sampled=False):
    """Check vulnerability rows against the damage bins and the footprint intensity bins.

    Reports:
        ``vulnerability.damage_bin_min`` / ``vulnerability.intensity_bin_min``: ids below 1, which the run rejects (error).
        ``vulnerability.damage_bin_header``: ``damage_bin_id`` above the count in the vulnerability header (error).
        ``vulnerability.damage_bin_dict``: ``damage_bin_id`` beyond the damage_bin_dict rows (error).
        ``vulnerability.intensity_bin_max``: ``intensity_bin_id`` above the footprint's intensity bins; ignored at run time (warning).
        ``vulnerability.probability_range``: probability outside ``[0, 1]`` (error).
        ``vulnerability.duplicates``: repeated ``(vulnerability_id, intensity_bin_id, damage_bin_id)`` rows (error).
        ``vulnerability.probability_sum``: probabilities per ``(vulnerability_id, intensity_bin_id)`` do not sum to 1 (error).
        ``vulnerability.intensity_coverage``: functions that leave some intensity bins undefined; info when damage bin 1 is
        ``[0, 0]`` (zero loss) or no event hits an item using the function on an undefined bin, warning when only a sample of
        events was checked and none of them does, error otherwise (inf losses, or zeroed coverage losses, depending on the
        gul allocation rule).

    Args:
        report (CheckReport): report the findings are added to.
        vuln (VulnerabilityData): the loaded vulnerability data.
        damage_bins (np.ndarray | None): the damage bin dictionary.
        num_intensity_bins (int | None): intensity bins in the footprint.
        zero_bin_is_point (bool): whether damage bin 1 is the point bin ``[0, 0]``.
        hit_intensity_bins (dict | np.ndarray, optional): the intensity bins the checked footprint rows hit for each vulnerability
            id, through the items that use it (an id missing from it is hit on none, an id mapped to None on every bin), or one
            array of bins for every function; None takes every bin as hit.
        sampled (bool): whether the footprint was checked for a sample of the events only, so others may hit what these miss.
    """
    rows = vuln.rows
    if rows is None or len(rows) == 0:
        return
    v, i, d, p = rows['vulnerability_id'], rows['intensity_bin_id'], rows['damage_bin_id'], rows['probability']

    def flag(mask, check, message, level=ERROR):
        if mask.any():
            report.add(level, check, message,
                       [f'vuln {a} intensity {b} damage {c}' for a, b, c in zip(v[mask][:10], i[mask][:10], d[mask][:10])],
                       count=int(mask.sum()))
        else:
            report.ok(check)

    flag(d < 1, 'vulnerability.damage_bin_min', 'damage_bin_id < 1 (the run raises)')
    flag(d > vuln.num_damage_bins, 'vulnerability.damage_bin_header',
         f'damage_bin_id above the {vuln.num_damage_bins} damage bins declared in the vulnerability header (run raises)')
    flag(i < 1, 'vulnerability.intensity_bin_min', 'intensity_bin_id < 1 (the run raises)')
    flag((p < 0) | (p > 1), 'vulnerability.probability_range', 'probability outside [0, 1]')
    if damage_bins is not None:
        flag(d > len(damage_bins), 'vulnerability.damage_bin_dict',
             f'damage_bin_id beyond the {len(damage_bins)} rows of damage_bin_dict (out-of-bounds read at run time)')
    if num_intensity_bins is not None:
        flag(i > num_intensity_bins, 'vulnerability.intensity_bin_max',
             f'intensity_bin_id above the footprint\'s {num_intensity_bins} intensity bins; these rows are silently ignored', WARNING)

    order = np.lexsort((d, i, v))
    sv, si, sd, sp = v[order], i[order], d[order], p[order].astype(np.float64)
    vi_change = (sv[1:] != sv[:-1]) | (si[1:] != si[:-1])
    dup = ~vi_change & (sd[1:] == sd[:-1])
    report.missing('vulnerability.duplicates', 'duplicate (vulnerability_id, intensity_bin_id, damage_bin_id) rows; the last one wins',
                   [f'vuln {a} intensity {b} damage {c}' for a, b, c in zip(sv[1:][dup], si[1:][dup], sd[1:][dup])])

    starts = np.r_[0, np.flatnonzero(vi_change) + 1]
    sums = np.add.reduceat(sp, starts)
    bad = np.abs(sums - 1) > PROB_TOLERANCE
    report.missing('vulnerability.probability_sum', f'probabilities per (vulnerability_id, intensity_bin_id) do not sum to 1 (tol {PROB_TOLERANCE})',
                   [f'vuln {a} intensity {b}: {s:.6f}' for a, b, s in zip(sv[starts][bad], si[starts][bad], sums[bad])])

    if num_intensity_bins is not None:
        in_range = (si[starts] >= 1) & (si[starts] <= num_intensity_bins)
        ids, covered = np.unique(sv[starts][in_range], return_counts=True)
        incomplete = ids[covered < num_intensity_bins]
        msg = f'vulnerability functions do not define all {num_intensity_bins} intensity bins; '
        if zero_bin_is_point:
            report.missing('vulnerability.intensity_coverage', msg + 'undefined intensities give zero loss', incomplete.tolist(), level=INFO)
            return
        # an undefined bin gives an all-zero damage cdf, from which gulmc samples damage bin 1 and divides by its zero height
        all_bins = np.arange(1, num_intensity_bins + 1)
        defined_ids, defined_bins = sv[starts][in_range], si[starts][in_range]
        unsafe = [vid for vid, first, last in zip(incomplete.tolist(), np.searchsorted(defined_ids, incomplete),
                                                  np.searchsorted(defined_ids, incomplete, side='right'))
                  if len(np.setdiff1d(_hit_bins(hit_intensity_bins, vid, all_bins), defined_bins[first:last]))]
        not_hit = np.setdiff1d(incomplete, unsafe)
        if len(unsafe):
            report.error('vulnerability.intensity_coverage', msg + 'the checked events hit items using them on undefined intensities, where '
                         'gulmc samples damage bin 1, which is not [0, 0], from an empty distribution: each sample is inf under gul alloc '
                         'rule 0, and under rules 1 and 2 zeroes the losses of every item on its coverage', unsafe)
        if len(not_hit) and sampled:
            report.warning('vulnerability.intensity_coverage', msg + 'none of the sampled events hits an item using them on an undefined '
                           'intensity, but an unchecked event may, which gives inf or zeroed losses because damage bin 1 is not [0, 0] '
                           '(--check-max-events 0 checks every event)', not_hit.tolist())
        elif len(not_hit):
            report.info('vulnerability.intensity_coverage', msg + 'no event hits an item using them on an undefined intensity, which '
                        'would give inf or zeroed losses because damage bin 1 is not [0, 0]', not_hit.tolist())
        if not len(incomplete):
            report.ok('vulnerability.intensity_coverage')


def _hit_bins(hit_intensity_bins, vulnerability_id, all_bins):
    """The intensity bins of ``all_bins`` that ``check_vulnerability``'s ``hit_intensity_bins`` gives as hit for a function."""
    if isinstance(hit_intensity_bins, dict):
        hit_intensity_bins = hit_intensity_bins.get(vulnerability_id, ())
    if hit_intensity_bins is None:
        return all_bins
    return np.intersect1d(hit_intensity_bins, all_bins)


def _footprint_class(model_storage):
    """The footprint class ``Footprint.load`` picks for the model data, without opening it, or None if there is none."""
    for footprint_class in Footprint.get_footprint_fmt_priorities():
        if all(model_storage.exists(filename) for filename in footprint_class.footprint_filenames):
            return footprint_class
    return None


def _check_footprint_index(report, footprint):
    """Check the event index a binary footprint was opened with, which its ``get_event`` searches with ``np.searchsorted``."""
    if isinstance(footprint, FootprintBinZ):
        index_filename = zfootprint_index_filename
    elif isinstance(footprint, FootprintBin):
        index_filename = footprint_index_filename
    else:
        return
    idx_event_ids = footprint.footprint_index['event_id']
    unsorted = np.flatnonzero(idx_event_ids[1:] < idx_event_ids[:-1])
    report.missing('footprint.index_sorted',
                   f'{index_filename} is not sorted by event_id; events after the break are never found (silent zero loss)',
                   idx_event_ids[unsorted + 1].tolist())
    report.missing('footprint.index_unique', f'{index_filename} has duplicate event_ids',
                   np.unique(idx_event_ids[1:][idx_event_ids[1:] == idx_event_ids[:-1]]).tolist())


def _check_index_without_events(report, model_storage, footprint_class):
    """Check a binary footprint's event index when no events file resolved, so the events are not read."""
    if footprint_class not in (FootprintBin, FootprintBinZ):
        return
    try:
        with Footprint.load(model_storage) as footprint:
            _check_footprint_index(report, footprint)
    except Exception as e:
        report.error('footprint.load', f'{type(e).__name__}: {e}')


def _mark_hit_bins(hit_bins, rows, intensity_bins):
    """Set the bit of each ``intensity_bins`` entry in the ``rows`` of ``hit_bins``, one ``np.packbits`` row per areaperil."""
    np.bitwise_or.at(hit_bins, (rows, intensity_bins >> 3), (0x80 >> (intensity_bins & 7)).astype(np.uint8))


def scan_footprint(report, model_storage, run_dir, event_ids, portfolio_areaperils=None, dynamic=False, max_events=None, full_model=False,
                   gulmc=True):
    """Read the footprint for each selected event and check its rows, as the run would read them.

    Only the rows of ``portfolio_areaperils`` are checked, as the run reads no others, unless ``full_model`` is set or no
    portfolio is given. A parquet footprint, which the run opens with the portfolio's areaperils, has the other rows dropped
    before any check, as the run drops them.

    Reports:
        ``footprint.index_sorted`` / ``footprint.index_unique``: the event index of a binary footprint (``footprint.idx`` or
        ``footprint.idx.z``, whichever the run reads) is unsorted or has duplicate events (error). Checked even when no
        events file resolved.
        ``footprint.events``: no events file resolved, so contents are not checked (warning).
        ``footprint.sample``: only ``max_events`` evenly spaced events were checked (info).
        ``footprint.load``: the footprint could not be opened (error).
        ``footprint.event_read``: the footprint opened, but an event could not be read from it (error).
        ``footprint.dynamic_engine``: the model data has a dynamic footprint but ``gulmc`` is off (error); nothing else is checked.
        ``footprint.dynamic_option``: the model data has a dynamic footprint but ``dynamic`` is off (error).
        ``footprint.areaperil_contiguous``: an areaperil's rows are split within an event (error).
        ``footprint.areaperil_zero``: events contain areaperil 0, which the kernels skip; only when every row is checked (warning).
        ``footprint.probability_sum``: probabilities per ``(event, areaperil)`` do not sum to 1 (error).
        ``footprint.intensity_range``: ``intensity_bin_id`` outside the footprint's bins (error).
        ``footprint.duplicates``: repeated ``(areaperil_id, intensity_bin_id)`` rows within an event (error).
        ``footprint.events_present``: selected events with no footprint (warning).
        ``footprint.events_outside_portfolio``: for a dynamic footprint, checked events that affect none of the portfolio's
        sections, in place of the three checks above: its rows all have ``intensity_bin_id`` 0, binned at run time, and it
        builds an event only for the sections it affects. Info when some events do affect the portfolio; when none does,
        every loss is zero: an error if every event was checked, a warning if only a sample was.

    Args:
        report (CheckReport): report the findings are added to.
        model_storage (BaseStorage): storage for the model data.
        run_dir (str): run directory; the dynamic footprint reads ``input/`` files relative to it.
        event_ids (np.ndarray | None): events in the selected event set.
        portfolio_areaperils (np.ndarray, optional): areaperils used by the items, to record which are hit.
        dynamic (bool): whether the run sets ``dynamic_footprint``. Whether the footprint is dynamic is read from the model data.
        max_events (int, optional): check at most this many events.
        full_model (bool): check the rows of every areaperil, not just ``portfolio_areaperils``.
        gulmc (bool): whether the run uses gulmc, not modelpy and gulpy.

    Returns:
        FootprintSummary: intensity bin count, events checked, the areaperils and intensity bins the checked rows hit, and,
        for a static footprint and a portfolio, which intensity bins they hit on each of ``portfolio_areaperils``
        (``areaperil_hit_bins``: per ``areaperil_ids`` entry, a row of ``num_intensity_bins + 1`` bit flags packed with
        ``np.packbits``, bit ``b`` for intensity bin ``b``).
    """
    summary = FootprintSummary()
    footprint_class = _footprint_class(model_storage)

    if footprint_class is FootprintParquetDynamic and not gulmc:
        report.error('footprint.dynamic_engine', 'the model data has a dynamic footprint, which modelpy and gulpy cannot run (the run '
                     'raises); use gulmc')
        return summary
    if event_ids is None:
        report.warning('footprint.events', 'no events file resolved, footprint contents not checked')
        _check_index_without_events(report, model_storage, footprint_class)
        return summary
    event_ids = np.asarray(event_ids)
    if max_events and len(event_ids) > max_events:
        event_ids = event_ids[np.linspace(0, len(event_ids) - 1, max_events).astype(np.int64)]
        summary.sampled = True
        report.info('footprint.sample', f'checked a sample of {max_events} events')

    noncontiguous, ap_zero, bad_intensity, bad_sum, dups = (_Collector() for _ in range(5))
    portfolio_aps = None if portfolio_areaperils is None else np.unique(portfolio_areaperils)
    scope = None if full_model else portfolio_aps
    drop_out_of_scope = scope is not None and footprint_class in ROW_FILTERING_FOOTPRINTS
    hits = []
    intensity_bins_hit = []
    outside_portfolio = []
    dynamic_data = False
    cwd = os.getcwd()
    try:
        # the dynamic footprint reads input/sections.csv relative to the run directory. It is given the areaperils, as gulmc
        # gives them; without them it reads input/keys.csv, which is not there when the keys are written as parquet
        os.chdir(run_dir)
        dynamic_areaperils = portfolio_aps if footprint_class is FootprintParquetDynamic else None
        with Footprint.load(model_storage, areaperil_ids=dynamic_areaperils) as footprint:
            nib = summary.num_intensity_bins = int(footprint.num_intensity_bins)
            # a dynamic footprint gives every row intensity_bin_id 0 and bins the intensity at run time
            dynamic_data = isinstance(footprint, FootprintParquetDynamic)
            _check_footprint_index(report, footprint)
            if portfolio_aps is not None and not dynamic_data:
                summary.areaperil_ids = portfolio_aps
                summary.areaperil_hit_bins = np.zeros((len(portfolio_aps), nib // 8 + 1), dtype=np.uint8)
            for event_id in event_ids:
                event = footprint.get_event(event_id)
                if event is None or len(event) == 0:
                    # a dynamic footprint only builds an event for the portfolio's sections it affects
                    (outside_portfolio if dynamic_data else summary.missing_events).append(int(event_id))
                    continue
                summary.events_checked += 1
                if drop_out_of_scope:
                    event = event[np.isin(event['areaperil_id'], scope)]
                    if not len(event):
                        continue
                ap, ib, pr = event['areaperil_id'], event['intensity_bin_id'], event['probability']
                starts = np.r_[0, np.flatnonzero(ap[1:] != ap[:-1]) + 1]
                unique_ap = np.unique(ap)
                in_scope = np.ones(len(ap), dtype=bool) if scope is None else np.isin(ap, scope)
                # gulmc stores an areaperil's rows once per run of them, so a split is corrupt even when the rows
                # between are for areaperils the portfolio does not use
                run_aps = np.sort(ap[starts])
                split = run_aps[1:][run_aps[1:] == run_aps[:-1]]
                if len(split if scope is None else np.intersect1d(split, scope)):
                    noncontiguous.add([int(event_id)])
                if scope is None and unique_ap[0] == 0:
                    ap_zero.add([int(event_id)])
                if not dynamic_data:
                    bad = ((ib < 1) | (ib > nib)) & in_scope
                    if bad.any():
                        bad_intensity.add([f'event {event_id} areaperil {a} intensity {b}' for a, b in zip(ap[bad][:3], ib[bad][:3])], int(bad.sum()))
                sums = np.add.reduceat(pr.astype(np.float64), starts)
                bad = (np.abs(sums - 1) > PROB_TOLERANCE) & in_scope[starts]
                if bad.any():
                    bad_sum.add([f'event {event_id} areaperil {a}: {s:.6f}' for a, s in zip(ap[starts][bad][:3], sums[bad][:3])], int(bad.sum()))
                if not dynamic_data:
                    order = np.lexsort((ib, ap))
                    dup = (ap[order][1:] == ap[order][:-1]) & (ib[order][1:] == ib[order][:-1]) & in_scope[order][1:]
                    if dup.any():
                        dups.add([f'event {event_id} areaperil {a}' for a in ap[order][1:][dup][:3]], int(dup.sum()))
                if portfolio_aps is not None:
                    hits.append(np.intersect1d(unique_ap, portfolio_aps, assume_unique=True))
                intensity_bins_hit.append(np.unique(ib[in_scope & (pr > 0)]))
                if summary.areaperil_hit_bins is not None:
                    hit = (pr > 0) & (ib >= 1) & (ib <= nib) & (in_scope if scope is not None else np.isin(ap, portfolio_aps))
                    _mark_hit_bins(summary.areaperil_hit_bins, np.searchsorted(portfolio_aps, ap[hit]), ib[hit])
    except Exception as e:
        opened = summary.num_intensity_bins is not None
        report.error('footprint.event_read' if opened else 'footprint.load', f'{type(e).__name__}: {e}')
        return summary
    finally:
        os.chdir(cwd)

    if dynamic_data and not dynamic:
        report.error('footprint.dynamic_option',
                     'the model data has a dynamic footprint but dynamic_footprint is off, so the run reads every row as '
                     'intensity_bin_id 0, which wraps to the last intensity bin (wrong losses); set dynamic_footprint for the run, '
                     'and for the check if it was not given it')
    noncontiguous.report(report, ERROR, 'footprint.areaperil_contiguous',
                         'rows for an areaperil are not contiguous within an event (corrupts gulmc item buffers)')
    if scope is None:
        ap_zero.report(report, WARNING, 'footprint.areaperil_zero', 'events contain areaperil_id 0, which the kernels skip')
    bad_sum.report(report, ERROR, 'footprint.probability_sum',
                   f'probabilities per (event, areaperil) do not sum to 1 (tol {PROB_TOLERANCE})')
    if dynamic_data:
        if outside_portfolio and not summary.events_checked and portfolio_aps is not None and len(portfolio_aps):
            if summary.sampled:
                report.warning('footprint.events_outside_portfolio', f'none of the {len(event_ids)} sampled events affects the portfolio\'s '
                               'sections (--check-max-events 0 checks every event)', outside_portfolio)
            else:
                report.error('footprint.events_outside_portfolio', 'no event affects the portfolio\'s sections: every loss will be zero',
                             outside_portfolio)
        elif outside_portfolio:
            report.info('footprint.events_outside_portfolio',
                        'checked events that affect none of the portfolio\'s sections, so give it no loss', outside_portfolio)
    else:
        bad_intensity.report(report, ERROR, 'footprint.intensity_range',
                             f'intensity_bin_id outside 1..{summary.num_intensity_bins} (out-of-bounds read at run time)')
        dups.report(report, ERROR, 'footprint.duplicates', 'duplicate (areaperil_id, intensity_bin_id) rows within an event')
        report.missing('footprint.events_present', f'{len(summary.missing_events)} of the {len(event_ids)} checked events in the '
                       'selected event set have no footprint (they produce no loss)', summary.missing_events, level=WARNING)
    if portfolio_aps is not None:
        summary.hit_areaperils = np.unique(np.concatenate(hits)) if hits else np.empty(0, dtype=areaperil_int)
    # a dynamic footprint's bins are only known at run time
    if intensity_bins_hit and not dynamic_data:
        summary.hit_intensity_bins = np.unique(np.concatenate(intensity_bins_hit))
    return summary


def check_event_files(report, run_files):
    """Check the resolved events, occurrence, periods and return periods files.

    Reports:
        ``events.duplicates``: repeated event ids, so losses are counted twice (error).
        ``events.positive``: event ids <= 0 (error).
        ``events.empty``: the events file is empty (error).
        ``occurrence.format``: the occurrence file cannot be read (error).
        ``occurrence.period_range``: ``period_no`` outside 1..no_of_periods (error).
        ``occurrence.events_covered``: events with no occurrence rows, absent from ALT/PLT/EPT outputs (warning).
        ``occurrence.events_in_event_set``: occurrence rows for events not in the events file (info).
        ``periods.format`` / ``periods.weights_sum``: periods file unreadable (error) or weights not summing to 1 (warning).
        ``returnperiods.format``: the return periods file cannot be read (error).

    Args:
        report (CheckReport): report the findings are added to.
        run_files (dict): resolved file paths from ``resolve_run_files``.

    Returns:
        np.ndarray | None: the event ids, or None if there is no events file.
    """
    event_ids = None
    input_dir = os.path.dirname(next(iter(run_files.values()))) if run_files else None
    if 'events' in run_files:
        event_ids = np.fromfile(run_files['events'], dtype=event_id_dtype)
        sorted_ids = np.sort(event_ids)
        report.missing('events.duplicates', 'duplicate event ids in the events file (losses counted twice)',
                       np.unique(sorted_ids[1:][sorted_ids[1:] == sorted_ids[:-1]]).tolist())
        report.missing('events.positive', 'event ids must be positive', event_ids[event_ids <= 0].tolist())
        if len(event_ids) == 0:
            report.error('events.empty', 'the events file is empty')

    if 'occurrence' in run_files:
        try:
            occ, _, _, no_of_periods = read_occurrence_bin(input_dir, 'occurrence.bin')
        except RuntimeError as e:
            report.error('occurrence.format', str(e))
            return event_ids
        bad = (occ['period_no'] < 1) | (occ['period_no'] > no_of_periods)
        report.missing('occurrence.period_range', f'period_no outside 1..{no_of_periods} (out-of-bounds writes in LEC/PLT)',
                       [f'event {e} period {p}' for e, p in zip(occ['event_id'][bad], occ['period_no'][bad])])
        if event_ids is not None:
            report.missing('occurrence.events_covered', 'events with no occurrence rows are absent from ALT/PLT/EPT outputs',
                           np.setdiff1d(event_ids, occ['event_id']).tolist(), level=WARNING)
            report.missing('occurrence.events_in_event_set',
                           'occurrence rows reference events not in the events file (they never produce loss; is the occurrence file '
                           'paired with the right event set?)', np.setdiff1d(occ['event_id'], event_ids).tolist(), level=INFO)
        try:
            weights = read_periods(no_of_periods, input_dir)
            report.ok('periods.format')
            total = float(weights['weighting'].sum())
            if 'periods' in run_files and abs(total - 1) > PROB_TOLERANCE:
                report.warning('periods.weights_sum', f'period weights sum to {total:.6f}, not 1')
        except RuntimeError as e:
            report.error('periods.format', str(e))

    if 'returnperiods' in run_files:
        try:
            read_returnperiods(True, input_dir)
            report.ok('returnperiods.format')
        except RuntimeError as e:
            report.error('returnperiods.format', str(e))
    return event_ids


def check_aggregate_vulnerability(report, model_storage, vuln_available_ids, used_vuln_ids=None):
    """Check aggregate vulnerabilities and their weights.

    Reports:
        ``aggregate_vulnerability.weights``: aggregates exist but there is no weights file (error).
        ``aggregate_vulnerability.id_collision``: aggregate ids that are also vulnerability ids (warning).
        ``aggregate_vulnerability.sub_ids``: sub-vulnerability ids used by the portfolio missing from the vulnerability file (error).

    Args:
        report (CheckReport): report the findings are added to.
        model_storage (BaseStorage): storage for the model data.
        vuln_available_ids (np.ndarray): ids present in the vulnerability file.
        used_vuln_ids (array-like, optional): vulnerability ids used by the items; None checks every aggregate.

    Returns:
        dict: aggregate id -> sub-vulnerability ids (empty if the model has none).
    """
    agg = read_aggregate_vulnerability(model_storage)
    weights = read_vulnerability_weights(model_storage)
    if agg is None:
        return {}
    if weights is None:
        report.error('aggregate_vulnerability.weights', 'aggregate_vulnerability is present but weights.bin/csv is missing (gulmc raises)')

    agg_map = {}
    for agg_id, sub_id in zip(agg['aggregate_vulnerability_id'], agg['vulnerability_id']):
        agg_map.setdefault(int(agg_id), []).append(int(sub_id))

    agg_ids = np.array(sorted(agg_map))
    report.missing('aggregate_vulnerability.id_collision',
                   'aggregate ids also exist as vulnerability ids; items using them are treated as aggregates',
                   np.intersect1d(agg_ids, vuln_available_ids).tolist(), level=WARNING)
    used = set(agg_map) if used_vuln_ids is None else set(agg_map) & {int(x) for x in used_vuln_ids}
    missing_used = sorted({s for a in used for s in agg_map[a]} - set(vuln_available_ids.tolist()))
    report.missing('aggregate_vulnerability.sub_ids',
                   'aggregate sub-vulnerability ids used by this portfolio are missing from the vulnerability file', missing_used)
    return agg_map


def read_lossfactor_amplification_ids(static_dir):
    fp = os.path.join(static_dir, 'lossfactors.bin')
    if not os.path.exists(fp):
        return None
    return np.unique(np.array([amp for _, amp in read_lossfactors(static_dir, set(['csv'])).keys()], dtype=np.int64))
