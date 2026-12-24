from collections import namedtuple
from contextlib import ExitStack
import json
import logging
import sys
import zlib
import numba as nb
import numpy as np
from pathlib import Path

from oasislmf.pytools.common.data import (COVERAGE_BUILDINGS_FILE, coverage_buildings_dtype,
                                          coverage_buildings_headers,
                                          oasis_int, oasis_float,
                                          areaperil_int, load_as_ndarray, correlations_headers, correlations_dtype, coverages_headers,
                                          occurrence_dtype, occurrence_granular_dtype, periods_dtype, quantile_dtype,
                                          quantile_interval_dtype, returnperiods_dtype,
                                          )
from oasislmf.pytools.common.event_stream import mv_read
from oasislmf.utils.exceptions import OasisException
from oasislmf.pytools.common.id_index import build as _id_index_build, get_idx as _id_index_get_idx, NOT_FOUND as _OCC_IDX_NOT_FOUND


logger = logging.getLogger(__name__)


OccurrenceCSR = namedtuple('OccurrenceCSR', ['event_id_index', 'occ_offsets', 'occ_flat'])

# Input file names (input/<file_name>)
AMPLIFICATIONS_FILE = "amplifications.bin"
CORRELATIONS_FILENAME = "correlations.bin"
COVERAGES_FILE = "coverages.bin"
EVENTRATES_FILE = "event_rates.csv"
FMPOLICYTC_FILE = "fm_policytc.bin"
FMPROGRAMME_FILE = "fm_programme.bin"
FMPROFILE_FILE = "fm_profile.bin"
FMSUMMARYXREF_FILE = "fmsummaryxref.bin"
FMXREF_FILE = "fmxref.bin"
GULSUMMARYXREF_FILE = "gulsummaryxref.bin"
ITEMS_FILE = "items.bin"
OCCURRENCE_FILE = "occurrence.bin"
OCCURRENCE_INDEX_SOURCE_FILE = "source.json"  # in the occurrence index dir: size and CRC32 of the indexed file
PERIODS_FILE = "periods.bin"
QUANTILE_FILE = "quantile.bin"
RETURNPERIODS_FILE = "returnperiods.bin"


KEYS_DTYPE = np.dtype([('LocID', np.int32), ('PerilID', 'U3'), ('CoverageTypeID', np.int32),
                       ('AreaPerilID', areaperil_int), ('VulnerabilityID', np.int32)])


def filter_area_peril_id(keys_tb, peril_filter):
    """Select the area perils a peril specific run covers.

    Args:
        keys_tb (numpy.ndarray): the keys table, in `KEYS_DTYPE`
        peril_filter (iterable): the peril ids the run is restricted to

    Returns:
        numpy.ndarray: the distinct AreaPerilIDs of the keys rows whose PerilID is in
        `peril_filter`, in ascending order. Empty rather than absent when nothing matches.
    """
    # peril_filter is listed because np.isin treats a bare string as a sequence of characters,
    # and an empty keys table must still give an integer array for the indexing below to work
    return np.unique(keys_tb['AreaPerilID'][np.isin(keys_tb['PerilID'], list(peril_filter))])


@nb.njit(cache=True)
def _check_amplifications_contiguous(item_ids):
    """Early-exit contiguity check — O(1) memory, no temporaries."""
    for i in range(1, len(item_ids)):
        if item_ids[i] - item_ids[i - 1] != 1:
            return False
    return True


def read_amplifications(run_dir="", filename=AMPLIFICATIONS_FILE, use_stdin=False, raw=False):
    """Get array of amplification IDs from amplifications.bin, where index
    corresponds to item ID.

    amplifications.bin is binary file with layout:
        reserved header (4-byte int),
        item ID 1 (4-byte int), amplification ID a_1 (4-byte int),
        ...
        item ID n (4-byte int), amplification ID a_n (4-byte int)

    Args:
        run_dir (str): path to amplifications.bin file
        filename (str | os.PathLike): amplifications file name
        use_stdin (bool): Use standard input for file data, ignores run_dir/filename. Defaults to False.
        raw (bool): If True, return the validated flat int32 array (zero-copy memmap for file
            inputs) instead of building the 1-based lookup copy. Intended for sequential
            read paths (e.g. bintocsv) where random access by item_id is not needed.

    Returns:
        items_amps (numpy.ndarray): If raw=False (default), a 1-based lookup array of
            amplification IDs where index corresponds to item ID. If raw=True, the flat
            validated int32 array of interleaved (item_id, amplification_id) pairs.
    """
    header_size = 4
    if use_stdin:
        flat = np.frombuffer(sys.stdin.buffer.read(), dtype=np.int32, offset=header_size)
    else:
        amplification_file = Path(run_dir, filename)
        if not amplification_file.exists():
            raise FileNotFoundError('amplifications file not found.')
        flat = np.memmap(amplification_file, dtype=np.int32, offset=header_size, mode="r")

    pairs = flat.reshape(len(flat) // 2, 2)

    # Check item IDs start from 1 and are contiguous
    if pairs[0, 0] != 1:
        raise ValueError(f'First item ID is {pairs[0, 0]}. Expected 1.')
    if not _check_amplifications_contiguous(np.ascontiguousarray(pairs[:, 0])):
        raise ValueError('Item IDs in amplifications file are not contiguous')

    if raw:
        return flat

    result = np.empty(len(pairs) + 1, dtype=np.int32)
    result[0] = 0
    result[1:] = pairs[:, 1]
    return result


def _stale_correlations_msg(path):
    """Message for a correlations.bin written against an older record layout.

    The record has gained a field before (source_item_id), so the message names the layout
    expected now rather than any particular older size.
    """
    return (
        f"{path} does not match the current correlations record layout "
        f"({correlations_dtype.itemsize} bytes: {', '.join(correlations_headers)}). It was most "
        f"likely written by an earlier version, before the record gained one of these fields. "
        f"Regenerate the oasis files."
    )


def read_correlations(run_dir, ignore_file_type=set(), filename=CORRELATIONS_FILENAME):
    """Load the correlations from the correlations file.

    Args:
        run_dir (str): path to correlations file
        ignore_file_type (Set[str]): file extension to ignore when loading.
        filename (str | os.PathLike): correlations file name

    Returns:
        numpy.array[correlations_dtype]: one row per item, holding item_id,
            peril_correlation_group, damage_correlation_value, hazard_group_id,
            hazard_correlation_value and source_item_id. A memmap when read from the binary
            file.

    Raises:
        OasisException: if the binary file was not written by the current record layout.
        FileNotFoundError: if no correlations file is found with a non-ignored extension
    """
    for ext in ["bin", "csv"]:
        if ext in ignore_file_type:
            continue

        correlations_file = Path(run_dir, filename).with_suffix("." + ext)
        if not correlations_file.exists():
            continue
        logger.debug(f"loading {correlations_file}")

        if ext == "csv":
            with open(correlations_file, "r") as fin:
                first_line_elements = [header.strip() for header in fin.readline().strip().split(',')]
            return np.loadtxt(
                correlations_file,
                dtype=correlations_dtype,
                delimiter=",",
                skiprows=1 if first_line_elements == correlations_headers else 0,
                ndmin=1
            )

        if correlations_file.stat().st_size == 0:
            # numpy.memmap cannot map an empty file, and no csv is written beside it to fall back to
            return np.empty(0, dtype=correlations_dtype)
        try:
            correlations = np.memmap(correlations_file, dtype=correlations_dtype, mode='r')
        except ValueError:  # not a whole number of records
            raise OasisException(_stale_correlations_msg(correlations_file))
        # A whole number of records is not proof of the layout: an older record file whose count
        # divides evenly by the current itemsize too (a 20- or 24-byte record file holding a
        # multiple of 7 records, against today's 28) parses silently into the wrong number of
        # records, with other fields' bytes read as the new one.
        #
        # The check is on field PLAUSIBILITY, not on the id scheme. Requiring a dense 1..N would
        # reject a valid table whose ids are sparse -- with a message telling the user to
        # regenerate files that are in fact current. A misparse scrambles every field, so there is
        # plenty to catch it on: ids stop ascending and the correlation floats leave [0, 1].
        item_id = correlations["item_id"]
        if len(item_id):
            plausible = item_id.min() >= 1 and np.all(np.diff(item_id.astype('int64')) > 0)
            for field in ("damage_correlation_value", "hazard_correlation_value"):
                values = correlations[field]
                plausible = plausible and bool(np.all(np.isfinite(values))
                                               and values.min() >= 0.0 and values.max() <= 1.0)
            if not plausible:
                raise OasisException(_stale_correlations_msg(correlations_file))
        return correlations

    raise FileNotFoundError(f'correlations file not found at {run_dir}. Ignoring files with ext {ignore_file_type}.')


def read_coverage_buildings(run_dir="", ignore_file_type=set(), filename=COVERAGE_BUILDINGS_FILE):
    """Load the per-coverage building count, or an all-ones stand-in when the file is absent.

    A file of its own rather than a field on coverages.bin, which is a published format that
    third-party models parse directly -- see the note on coverage_buildings_dtype.

    Absent is the ordinary case, not an error: every input set generated before building packing
    has none, and so does every unpacked run. The caller gets ones back and takes the one-building
    path, which is the same path packing uses with N == 1.

    Args:
        run_dir (str): path to the coverage buildings file
        ignore_file_type (Set[str]): file extension to ignore when loading.
        filename (str | os.PathLike): coverage buildings file name

    Returns:
        numpy.array[coverage_buildings_dtype]: ``coverage_id`` and the signed ``n_building``,
            empty when the file is absent.

    Raises:
        OasisException: if the binary file is not a whole number of records, or its coverage_ids
            are not the dense 1..N the writer produces.
    """
    for ext in ["bin", "csv"]:
        if ext in ignore_file_type:
            continue
        path = Path(run_dir, filename).with_suffix("." + ext)
        if not path.exists():
            continue
        if ext == "bin":
            size = path.stat().st_size
            if size % coverage_buildings_dtype.itemsize:
                raise OasisException(
                    f"{path} is {size} bytes, not a multiple of the "
                    f"{coverage_buildings_dtype.itemsize}-byte record "
                    f"({', '.join(coverage_buildings_headers)}). Regenerate the oasis files."
                )
            if size == 0:
                continue
            data = np.memmap(path, dtype=coverage_buildings_dtype, mode='r')
        else:
            with open(path, "r") as fin:
                lines = fin.readlines()
            if not lines:
                continue
            has_header = [h.strip() for h in lines[0].strip().split(',')] == coverage_buildings_headers
            data_lines = lines[1:] if has_header else lines
            if not data_lines:
                continue
            data = np.loadtxt(data_lines, dtype=coverage_buildings_dtype, delimiter=",", ndmin=1)

        # The writer emits one row per coverage in coverage_id order, so anything else is a file
        # that has been truncated, concatenated or hand-edited -- and the consumers scatter by
        # coverage_id into an array sized from the coverages, where a stale id would land in the
        # wrong slot or out of range.
        ids = data['coverage_id']
        if ids.shape[0] and (ids[0] != 1 or not np.array_equal(ids, np.arange(1, ids.shape[0] + 1))):
            raise OasisException(
                f"{path} does not hold a dense 1..{ids.shape[0]} coverage_id sequence "
                f"(first {int(ids[0])}, last {int(ids[-1])}). Regenerate the oasis files."
            )
        return data

    return np.empty(0, dtype=coverage_buildings_dtype)


def read_coverages(run_dir="", ignore_file_type=set(), filename=COVERAGES_FILE, use_stdin=False):
    """Load the coverages from the coverages file.

    Args:
        run_dir (str): path to coverages file
        ignore_file_type (Set[str]): file extension to ignore when loading.
        filename (str | os.PathLike): coverages file name
        use_stdin (bool): Use standard input for file data, ignores run_dir/filename. Defaults to False.

    Returns:
        numpy.array[oasis_float]: the tiv for each coverage, indexed by ``coverage_id - 1``.
            coverages.bin is a published format read by third-party models, so it stays a bare
            array of tiv; the building count lives in its own file, see read_coverage_buildings.
    """
    supported_exts = ["bin", "csv"]

    def read_csv_lines(lines):
        # Check for header
        first_line_elements = [header.strip() for header in lines[0].strip().split(',')]
        has_header = first_line_elements == coverages_headers
        data_lines = lines[1:] if has_header else lines
        raw = np.loadtxt(data_lines, dtype=oasis_float, delimiter=",", ndmin=2)
        if raw.shape[0] == 0:        # a header with no rows is well-formed, not malformed
            return np.empty(0, dtype=oasis_float)
        return raw[:, 1]

    # STDIN
    if use_stdin:
        for ext in supported_exts:
            if ext in ignore_file_type:
                continue
            if ext == "bin":
                return np.frombuffer(sys.stdin.buffer.read(), dtype=oasis_float)
            elif ext == "csv":
                lines = sys.stdin.readlines()
                return read_csv_lines(lines)
            else:
                raise RuntimeError(f"Cannot read coverages file of type {ext}. Not Implemented.")
        raise RuntimeError(
            f'coverages data not readable with use_stdin={use_stdin}, run_dir={run_dir}, filename={filename}. Ignoring files with ext {ignore_file_type}.')

    # FILE
    for ext in supported_exts:
        if ext in ignore_file_type:
            continue

        coverages_file = Path(run_dir, filename).with_suffix("." + ext)
        if not coverages_file.exists():
            continue

        if ext == "bin":
            if coverages_file.stat().st_size == 0:
                logger.debug("binary coverages file is empty, falling back to the csv.")
                continue
            return np.memmap(coverages_file, dtype=oasis_float, mode='r')
        elif ext == "csv":
            with ExitStack() as stack:
                fin = stack.enter_context(open(coverages_file, "r"))
                lines = fin.readlines()
            return read_csv_lines(lines)
        else:
            raise RuntimeError(f"Cannot read coverages file of type {ext}. Not Implemented.")

    raise RuntimeError(
        f'coverages data not readable with use_stdin={use_stdin}, run_dir={run_dir}, filename={filename}. Ignoring files with ext {ignore_file_type}.')


def read_event_rates(run_dir, filename=EVENTRATES_FILE):
    """Reads event rates from a CSV file

    Args:
        run_dir (str | os.PathLike): Path to input files dir
        filename (str | os.PathLike): event rates csv file name

    Returns:
        unique_event_ids (ndarray[oasis_int]): unique event ids
        event_rates (ndarray[oasis_float]): event rates
    """
    event_rate_file = Path(run_dir, filename)
    data = load_as_ndarray(
        run_dir,
        filename[:-4],
        np.dtype([('event_id', oasis_int), ('rate', oasis_float)]),
        must_exist=False,
        col_map={"event_id": "EventIds", "rate": "Event_rates"}
    )
    if data is None or data.size == 0:
        logger.info(f"Event rate file {event_rate_file} is empty, proceeding without event rates.")
        return np.array([], dtype=oasis_int), np.array([], dtype=oasis_float)
    unique_event_ids = data['event_id']
    event_rates = data['rate']

    # Make sure event_ids are sorted
    sort_idx = np.argsort(unique_event_ids)
    unique_event_ids = unique_event_ids[sort_idx]
    event_rates = event_rates[sort_idx]
    return unique_event_ids, event_rates


def read_quantile(sample_size, run_dir, filename=QUANTILE_FILE, return_empty=False):
    """Generate a quantile interval Dictionary based on sample size and quantile binary file

    Args:
        sample_size (int): Sample size
        run_dir (str | os.PathLike): Path to input files dir
        filename (str | os.PathLike): quantile binary file name
        return_empty (bool): return an empty intervals array regardless of the existence of the quantile binary

    Returns:
        Numpy array of quantile intervals (``quantile_interval_dtype``), emulating a
        dictionary for numba.
    """
    intervals = []

    if return_empty:
        return np.array([], dtype=quantile_interval_dtype)
    data = load_as_ndarray(run_dir, filename[:-4], quantile_dtype, must_exist=True)
    for row in data:
        q = row["quantile"]
        # Calculate interval index and fractional part
        pos = (sample_size - 1) * q + 1
        integer_part = int(pos)
        fractional_part = pos - integer_part
        intervals.append((q, integer_part, fractional_part))

    # Convert to numpy array
    intervals = np.array(intervals, dtype=quantile_interval_dtype)
    return intervals


def read_occurrence_bin(run_dir="", filename=OCCURRENCE_FILE, use_stdin=False):
    """Read the occurrence binary file and returns the occurrence records with their header options

    Args:
        run_dir (str | os.PathLike): Path to input files dir
        filename (str | os.PathLike): occurrence binary file name
        use_stdin (bool): Use standard input for file data, ignores run_dir/filename. Defaults to False.

    Returns:
        Tuple[numpy.array, int, int, int]:
            - occ_arr: the occurrence records, of occurrence_dtype or, when the dates are granular,
              occurrence_granular_dtype
            - date_algorithm: date algorithm flag read from the file header
            - granular_date: granular date flag read from the file header
            - no_of_periods: number of periods read from the file header

    Raises:
        RuntimeError: if the file is truncated or the date algorithm is unknown
    """
    occurrence_fp = Path(run_dir, filename)
    if use_stdin:
        fin = np.frombuffer(sys.stdin.buffer.read(), dtype="u1")
    else:
        fin = np.memmap(occurrence_fp, mode="r", dtype="u1")
    cursor = 0
    valid_buff = len(fin)

    if valid_buff - cursor < np.dtype(np.int32).itemsize:
        raise RuntimeError("Error: broken occurrence file, not enough data")
    date_opts, cursor = mv_read(fin, cursor, np.int32, np.dtype(np.int32).itemsize)

    date_algorithm = date_opts & 1
    granular_date = date_opts >> 1

    # (event_id: int, period_no: int, occ_date_id: int)
    record_size = np.dtype(np.int32).itemsize * 3
    # (event_id: int, period_no: int, occ_date_id: long long)
    if granular_date:
        record_size = np.dtype(np.int32).itemsize * 2 + np.dtype(np.int64).itemsize
    # Should not get here
    if not date_algorithm and granular_date:
        raise RuntimeError("FATAL: Unknown date algorithm")

    # Extract no_of_periods
    if valid_buff - cursor < np.dtype(np.int32).itemsize:
        raise RuntimeError("Error: broken occurrence file, not enough data")
    no_of_periods, cursor = mv_read(fin, cursor, np.int32, np.dtype(np.int32).itemsize)

    num_records = (valid_buff - cursor) // record_size
    if (valid_buff - cursor) % record_size != 0:
        logger.warning(
            f"Occurrence File size (num_records: {num_records}) does not align with expected record size (record_size: {record_size})"
        )

    occ_dtype = occurrence_dtype
    if granular_date:
        occ_dtype = occurrence_granular_dtype
    occ_arr = np.zeros(0, dtype=occ_dtype)

    if num_records > 0:
        occ_arr = np.frombuffer(fin[cursor:cursor + num_records * record_size], dtype=occ_dtype)

    return occ_arr, date_algorithm, granular_date, no_of_periods


def _occ_flat_valtype(granular_date):
    occ_date_np_type = np.int64 if granular_date else np.int32
    return np.dtype([("period_no", np.int32), ("occ_date_id", occ_date_np_type)])


def _build_occ_id_index_csr(occ_arr, granular_date):
    """Build an id_index-backed CSR from an occurrence record array.

    Returns (event_id_index, occ_offsets, occ_flat) where:
      - event_id_index  uint32 array built by id_index.build()
      - occ_offsets     int64 offsets of length n_unique_events + 1
      - occ_flat        structured array [(period_no, occ_date_id)] sorted by event_id
    """
    valtype = _occ_flat_valtype(granular_date)
    if len(occ_arr) == 0:
        return OccurrenceCSR(_id_index_build(np.zeros(0, dtype=np.int32)), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=valtype))

    sort_idx = np.argsort(occ_arr["event_id"], kind="stable")
    sorted_event_ids = occ_arr["event_id"][sort_idx].astype(np.int32)

    occ_flat = np.empty(len(occ_arr), dtype=valtype)
    occ_flat["period_no"] = occ_arr["period_no"][sort_idx]
    occ_flat["occ_date_id"] = occ_arr["occ_date_id"][sort_idx]

    unique_ids, counts = np.unique(sorted_event_ids, return_counts=True)
    occ_offsets = np.zeros(len(unique_ids) + 1, dtype=np.int64)
    np.cumsum(counts, out=occ_offsets[1:])

    return OccurrenceCSR(_id_index_build(unique_ids), occ_offsets, occ_flat)


def read_occurrence(run_dir, filename=OCCURRENCE_FILE):
    """Read the occurrence binary file and return an id_index-backed CSR map.

    If write_occurrence_index has saved an index for this exact occurrence file, it is memory-mapped
    (shared by every process) instead of being built again.

    Returns:
        occ_csr (OccurrenceCSR): id_index-backed CSR occurrence map
        date_algorithm (int): date algorithm flag
        granular_date (int): granular date flag
        no_of_periods (int): number of periods

    Raises:
        OasisException: if a period_no is outside 1..no_of_periods
    """
    occ_arr, date_algorithm, granular_date, no_of_periods = read_occurrence_bin(run_dir, filename=filename)
    check_occurrence_periods(occ_arr, no_of_periods, Path(run_dir, filename))
    occ_csr = _load_occurrence_index(run_dir, filename)
    if occ_csr is None:
        occ_csr = _build_occ_id_index_csr(occ_arr, granular_date)
    return occ_csr, date_algorithm, granular_date, no_of_periods


def check_occurrence_periods(occ_arr, no_of_periods, occurrence_fp):
    """Refuse occurrences whose period_no is outside 1..no_of_periods.

    The output tools index their period arrays by ``period_no - 1``, without bounds checks, so a
    period 0 reads and writes index -1: its losses are silently merged into the last period, and a
    period beyond no_of_periods writes past the end. A file numbering its periods from 0 is the
    usual cause.
    """
    period_no = occ_arr['period_no']
    bad = (period_no < 1) | (period_no > no_of_periods)
    if bad.any():
        first = occ_arr[np.flatnonzero(bad)[0]]
        raise OasisException(
            f"{occurrence_fp}: {int(bad.sum())} occurrence(s) with a period_no outside 1..{no_of_periods} "
            f"(periods {int(period_no.min())}..{int(period_no.max())}; e.g. event {first['event_id']} in period "
            f"{first['period_no']}). Periods are numbered from 1 and the header holds their number: a file "
            f"numbered from 0 puts its period 0 losses in the last period.")


def _occurrence_index_dir(run_dir, filename=OCCURRENCE_FILE):
    return Path(run_dir, Path(filename).stem + "_index")


def _occurrence_file_signature(occurrence_fp):
    """Size and CRC32 of the occurrence file, identifying the file an index was built from."""
    occ_bytes = np.memmap(occurrence_fp, mode="r", dtype="u1")
    return {"size": int(occ_bytes.size), "crc32": zlib.crc32(occ_bytes)}


def _load_occurrence_index(run_dir, filename=OCCURRENCE_FILE):
    """Memory-map the index saved by write_occurrence_index.

    Returns:
        OccurrenceCSR, or None if there is no complete index for the current occurrence file
    """
    index_dir = _occurrence_index_dir(run_dir, filename)
    source_fp = Path(index_dir, OCCURRENCE_INDEX_SOURCE_FILE)
    try:
        with open(source_fp) as f:
            source = json.load(f)
        if source != _occurrence_file_signature(Path(run_dir, filename)):
            logger.info(f"occurrence index {index_dir} is out of date, building the index in memory")
            return None
        return OccurrenceCSR(*(np.load(Path(index_dir, f"{name}.npy"), mmap_mode="r") for name in OccurrenceCSR._fields))
    except (OSError, ValueError):
        return None


def write_occurrence_index(run_dir, filename=OCCURRENCE_FILE):
    """Build the occurrence CSR once and save it beside the occurrence file, so that every
    process reading occurrences maps one shared copy instead of building its own.

    The size and CRC32 of the occurrence file are saved last, so read_occurrence only uses a
    complete index built from the same file.

    Args:
        run_dir (str | os.PathLike): directory holding the occurrence file
        filename (str): occurrence file name
    """
    occurrence_fp = Path(run_dir, filename)
    index_dir = _occurrence_index_dir(run_dir, filename)
    source_fp = Path(index_dir, OCCURRENCE_INDEX_SOURCE_FILE)
    source_fp.unlink(missing_ok=True)

    occ_arr, _, granular_date, _ = read_occurrence_bin(run_dir, filename=filename)
    occ_csr = _build_occ_id_index_csr(occ_arr, granular_date)
    index_dir.mkdir(exist_ok=True)
    for name in OccurrenceCSR._fields:
        np.save(Path(index_dir, f"{name}.npy"), getattr(occ_csr, name))
    with open(source_fp, "w") as f:
        json.dump(_occurrence_file_signature(occurrence_fp), f)


@nb.njit(cache=True)
def occ_max_records_per_event(occ_offsets):
    """Largest number of occurrences of any one event, without allocating np.diff(occ_offsets)."""
    max_records = 0
    for i in range(len(occ_offsets) - 1):
        if occ_offsets[i + 1] - occ_offsets[i] > max_records:
            max_records = occ_offsets[i + 1] - occ_offsets[i]
    return max_records


@nb.njit(cache=True)
def occ_range(occ_csr, event_id):
    """Return the (start, end) index range of event_id's records in ``occ_csr.occ_flat``.

    Returns (0, 0) if the event is not in the occurrence file. Prefer this to ``occ_get`` in
    per-value loops: indexing ``occ_flat`` over the range creates no array view (see the refcount note in common/event_stream.py).
    """
    i = _id_index_get_idx(occ_csr.event_id_index, nb.int32(event_id))
    if i == _OCC_IDX_NOT_FOUND:
        return 0, 0
    return occ_csr.occ_offsets[i], occ_csr.occ_offsets[i + 1]


@nb.njit(cache=True)
def occ_get(occ_csr, event_id):
    """Return the occ_flat slice for event_id, or an empty slice on miss.

    The caller iterates the result directly; the loop body is skipped if the
    event is not present in the occurrence file.
    """
    start, end = occ_range(occ_csr, event_id)
    return occ_csr.occ_flat[start:end]


@nb.njit(cache=True)
def occ_get_date(occ_date_id, granular_date):
    """Returns date as year, month, day, hour, minute from occ_date_id

    Args:
        occ_date_id (np.int32 | np.int64): occurrence file date id (int64 for granular dates)
        granular_date (bool): boolean for whether granular date should be extracted or not

    Returns:
        (oasis_int, oasis_int, oasis_int, oasis_int, oasis_int): Returns year, month, date, hour, minute
    """
    days = occ_date_id / (1440 - 1439 * (not granular_date))

    # Function void d(long long g, int& y, int& mm, int& dd) taken from pltcalc.cpp
    y = (10000 * days + 14780) // 3652425
    ddd = days - (365 * y + y // 4 - y // 100 + y // 400)
    if ddd < 0:
        y = y - 1
        ddd = days - (365 * y + y // 4 - y // 100 + y // 400)
    mi = (100 * ddd + 52) // 3060
    mm = (mi + 2) % 12 + 1
    y = y + (mi + 2) // 12
    dd = ddd - (mi * 306 + 5) // 10 + 1

    minutes = (occ_date_id % 1440) * granular_date
    occ_hour = minutes // 60
    occ_minutes = minutes % 60

    return y, mm, dd, occ_hour, occ_minutes


def read_periods(no_of_periods, run_dir, filename=PERIODS_FILE):
    """Returns an array of period weights for each period between 1 and no_of_periods inclusive (with no gaps).

    Args:
        no_of_periods (int): Number of periods
        run_dir (str | os.PathLike): Path to input files dir
        filename (str | os.PathLike): periods binary file name

    Returns:
        Period weights as ``ndarray[periods_dtype]``.
    """
    periods_fp = Path(run_dir, filename)

    if not periods_fp.exists():
        # If no periods binary file found, the revert to using period weights reciprocal to no_of_periods
        logger.warning(f"Periods file not found at {periods_fp}, using reciprocal calculated period weights based on no_of_periods {no_of_periods}")
        period_weights = np.array(
            [(i + 1, 1 / no_of_periods) for i in range(no_of_periods)],
            dtype=periods_dtype
        )
        return period_weights

    data = load_as_ndarray(run_dir, filename[:-4], periods_dtype, must_exist=True)
    # Less data than no_of_periods
    if len(data) != no_of_periods:
        raise RuntimeError(f"ERROR: no_of_periods does not match total period_no in period binary file {periods_fp}.")

    # Sort by period_no
    period_weights = np.sort(data, order="period_no")

    # Identify any missing periods
    expected_periods = np.arange(1, no_of_periods + 1)
    actual_periods = period_weights['period_no']
    missing_periods = np.setdiff1d(expected_periods, actual_periods)
    if len(missing_periods) > 0:
        raise RuntimeError(f"ERROR: Missing period_no in period binary file {periods_fp}.")
    return period_weights


def read_returnperiods(use_return_period_file, run_dir, filename=RETURNPERIODS_FILE):
    """Returns an array of return periods decreasing order with no duplicates.

    Args:
        use_return_period_file (bool): Bool to use Return Period File
        run_dir (str | os.PathLike): Path to input files dir
        filename (str | os.PathLike): return periods binary file name

    Returns:
        return_periods (ndarray[np.int32]): Return Periods
        use_return_period_file (bool): Bool to use Return Period File
    """
    if not use_return_period_file:
        return np.array([], dtype=returnperiods_dtype)["return_period"], use_return_period_file
    returnperiods_fp = Path(run_dir, filename)

    if not returnperiods_fp.exists():
        raise RuntimeError(f"ERROR: Return Periods file not found at {returnperiods_fp}.")

    returnperiods = load_as_ndarray(
        run_dir,
        filename[:-4],
        returnperiods_dtype,
        must_exist=False
    )

    if len(returnperiods) == 0:
        logger.warning(f"WARNING: Empty return periods file at {returnperiods_fp}. Running without defined return periods option")
        return None, False

    # Check return periods validity
    # Return periods should be unique and decreasing in order
    if len(returnperiods) != len(np.unique(returnperiods)):
        raise RuntimeError(f"ERROR: Invalid return periods file. Duplicate return periods found: {returnperiods}")
    lastrp = -1
    for rp in returnperiods["return_period"]:
        if lastrp != -1 and lastrp <= rp:
            raise RuntimeError(f"ERROR: Invalid return periods file. Non-decreasing return periods found: {returnperiods}")
        lastrp = rp

    return returnperiods["return_period"], use_return_period_file
