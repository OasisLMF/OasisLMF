"""Blended areaperil table: model data saying where in a location's extent a building may stand.

A blended areaperil is an ``AreaPerilID`` the key server returns for a location it cannot pin to
one hazard cell. It names a set of candidate positions with weights (its *placement scheme*) and,
for each position, the real cell that covers it for this peril. Every blended id of one location
names the same scheme, so a position chosen once per building and sample is read consistently by
all its perils and coverage types.

The table is model data, ``blended_areaperil_id.bin`` or ``.csv`` beside the footprint, with one
row per (blended id, position)::

    blended_areaperil_id, placement_scheme_id, placement_id, [weight], areaperil_id

A ``placement_id`` is an identifier, not an index: any distinct values will do, so a model can
number its positions before, and independently of, its blended areaperils (one id per address
point across the whole model, say). The blended ids of a scheme list the same placement ids, and
each blended id's placements are taken in ascending ``placement_id`` order, so a placement index
means the same position for every peril of the scheme.

Weight types
------------
A model writes weights in whichever form it holds, and all three select through the same rule:
the uniform is scaled by ``max(1, total weight)`` and searched in the running weights
(``placement_scale`` and ``select_placement``):

``WEIGHT_FLOAT``
    probabilities. They may sum to less than 1, and the shortfall is the chance the building is
    outside every modelled position. They total at most 1, so the scale is **1.0**, never the sum.
``WEIGHT_COUNT``
    non-negative integer counts (address points, pixels, buildings). Scaled by their total, so
    there is no shortfall; "not at risk" is a row with ``areaperil_id = 0``.
``WEIGHT_EQUAL``
    no weight column. Every position has weight 1, scaled by the number of positions.

Damage bin 0
------------
A sample whose placement has no hazard behind it -- an areaperil with no footprint for the event,
``areaperil_id = 0``, a float weight shortfall, or (dynamic footprint) an areaperil where the event
is within the item's standard of protection -- loses nothing. Where that has to be expressed as a
damage distribution (the analytic mean and std in gulmc, the cdf getmodel streams to gulpy), the
mass goes to **damage bin 0, which is assumed to be the zero-loss bin** of the damage bin
dictionary. See ``oasislmf.pytools.common.damage_cdf.add_no_loss_mass``.

The trap is the float scale. One routine that divides every mode by its total looks tidier, and
silently turns "10% of this postcode is outside the model" into "all of it is inside".

Binary layout
-------------
A single int32 header, ``record_type``, then records of that type's layout (``record_dtype``).
The record types are the weight types: ``WEIGHT_EQUAL`` (0), ``WEIGHT_COUNT`` (1) and
``WEIGHT_FLOAT`` (2).

The record type is in the header rather than inferred from the file size: a record count can be
divisible by more than one record size, which is how a stale ``correlations.bin`` once parsed
cleanly into the wrong fields. It is also how the layout evolves, in place of a version number: a
changed record layout gets a new code, which an older oasislmf rejects as unknown rather than
misreading.

As in the other model files, the areaperil id fields follow ``OASIS_AREAPERIL_TYPE``, and the file
does not record which width it was written with.

In the CSV form the weight type is read from the file: no ``weight`` column is equal weights, an
integer column is counts and a decimal column is probabilities. Unknown columns are rejected,
because a misspelt ``weight`` header would otherwise read as equal weights without complaint.
"""
import logging
from typing import NamedTuple

import numba as nb
import numpy as np
import pandas as pd

from oasislmf.pytools.common.data import (
    areaperil_int, oasis_int, isin_sorted, unique_sorted,
    blended_areaperil_count_dtype, blended_areaperil_count_fmt, blended_areaperil_count_headers,
    blended_areaperil_equal_dtype, blended_areaperil_equal_fmt, blended_areaperil_equal_headers,
    blended_areaperil_float_dtype, blended_areaperil_float_fmt, blended_areaperil_float_headers,
)
from oasislmf.utils.exceptions import OasisException

logger = logging.getLogger(__name__)

BLENDED_AREAPERIL_FILE = 'blended_areaperil_id'

WEIGHT_EQUAL = 0
WEIGHT_COUNT = 1
WEIGHT_FLOAT = 2
WEIGHT_TYPE_NAMES = {WEIGHT_EQUAL: 'equal', WEIGHT_COUNT: 'count', WEIGHT_FLOAT: 'float'}

blend_header_dtype = np.dtype([('record_type', np.int32)])

# Float weights may sum to slightly over 1 from decimal rounding in the file.
FLOAT_SUM_TOLERANCE = 1e-6

_RECORD = {
    WEIGHT_EQUAL: (blended_areaperil_equal_dtype, blended_areaperil_equal_headers, blended_areaperil_equal_fmt),
    WEIGHT_COUNT: (blended_areaperil_count_dtype, blended_areaperil_count_headers, blended_areaperil_count_fmt),
    WEIGHT_FLOAT: (blended_areaperil_float_dtype, blended_areaperil_float_headers, blended_areaperil_float_fmt),
}

# In memory every weight type is held in one layout, with equal weights stored as 1.0. Counts
# fit f8 exactly up to 2**53, so the count type keeps its exactness.
blend_table_dtype = blended_areaperil_float_dtype


class BlendTable(NamedTuple):
    """A loaded blended areaperil table.

    ``table`` is in ``blend_table_dtype``, sorted by (blended_areaperil_id, placement_id), so each
    blended id's positions are one contiguous run in ascending placement id order. A position's
    rank in that run is the placement index the engine draws.
    """
    table: np.ndarray
    weight_type: int


def record_dtype(weight_type):
    """On-disk record layout, CSV headers and CSV row format for a weight type."""
    if weight_type not in _RECORD:
        raise OasisException(
            f"Unknown blended areaperil record type {weight_type}; this oasislmf reads {sorted(WEIGHT_TYPE_NAMES)}. "
            f"The file may have been written by a newer oasislmf.")
    return _RECORD[weight_type]


def to_blend_table(records, weight_type):
    """Widen on-disk records of any weight type to ``blend_table_dtype``, in file order."""
    table = np.empty(len(records), dtype=blend_table_dtype)
    for name in blend_table_dtype.names:
        if name == 'weight':
            table[name] = 1.0 if weight_type == WEIGHT_EQUAL else records[name]
        else:
            table[name] = records[name]
    return table


def to_records(table, weight_type):
    """Narrow a ``blend_table_dtype`` array to the on-disk layout of ``weight_type``."""
    dtype, _, _ = record_dtype(weight_type)
    records = np.empty(len(table), dtype=dtype)
    for name in dtype.names:
        records[name] = table[name]
    return records


# ---------------------------------------------------------------------------------------------
# Binary
# ---------------------------------------------------------------------------------------------

def write_bin(file_out, table, weight_type):
    """Write the header and records to an open binary file."""
    header = np.zeros(1, dtype=blend_header_dtype)
    header['record_type'] = weight_type
    file_out.write(header.tobytes())
    file_out.write(to_records(table, weight_type).tobytes())


def _keep_blended_ids(records, blended_areaperil_ids, label):
    """The rows of ``records`` whose blended id is in ``blended_areaperil_ids`` (all rows when None), in file order."""
    if blended_areaperil_ids is None:
        return records
    kept = records[isin_sorted(records['blended_areaperil_id'], np.asarray(blended_areaperil_ids, dtype=areaperil_int))]
    logger.info(f"{label}: kept {len(kept)} of {len(records)} rows, those of the blended ids the run reads")
    return kept


def read_bin(file_in, label='blended areaperil file', blended_areaperil_ids=None):
    """Read a binary blended areaperil table from an open binary file.

    Args:
        file_in: open binary file.
        label (str): name used in messages.
        blended_areaperil_ids (array-like, optional): keep only these blended ids' rows. None keeps all.

    Returns:
        BlendTable: rows in file order (not sorted; ``validate`` sorts).
    """
    raw = file_in.read()
    if len(raw) < blend_header_dtype.itemsize:
        raise OasisException(f"{label} is too short to hold its {blend_header_dtype.itemsize}-byte header")
    header = np.frombuffer(raw, dtype=blend_header_dtype, count=1)[0]
    weight_type = int(header['record_type'])
    dtype, _, _ = record_dtype(weight_type)
    body = len(raw) - blend_header_dtype.itemsize
    if body % dtype.itemsize:
        raise OasisException(
            f"{label} holds {body} bytes of records, not a whole number of {dtype.itemsize}-byte "
            f"{WEIGHT_TYPE_NAMES[weight_type]}-weight records; the file is truncated or corrupt")
    records = np.frombuffer(raw, dtype=dtype, offset=blend_header_dtype.itemsize)
    records = _keep_blended_ids(records, blended_areaperil_ids, label)
    return BlendTable(to_blend_table(records, weight_type), weight_type)


# ---------------------------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------------------------

def read_csv(file_in, label='blended areaperil csv', blended_areaperil_ids=None):
    """Read a CSV blended areaperil table, taking the weight type from its columns.

    Args:
        file_in: path or open text file, as accepted by ``pandas.read_csv``.
        label (str): name used in error messages.
        blended_areaperil_ids (array-like, optional): keep only these blended ids' rows. None keeps all.

    Returns:
        BlendTable: rows in file order (not sorted; ``validate`` sorts).
    """
    id_cols = {name: blended_areaperil_equal_dtype[name] for name in blended_areaperil_equal_headers}
    try:
        df = pd.read_csv(file_in, dtype=id_cols)
    except pd.errors.EmptyDataError:
        raise OasisException(f"{label} is empty; it needs at least a header row")
    except ValueError as e:  # an id column that does not parse as its integer type
        raise OasisException(f"{label}: {e}") from e
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in id_cols if c not in df.columns]
    unknown = [c for c in df.columns if c not in id_cols and c != 'weight']
    if missing or unknown:
        raise OasisException(
            f"{label} has columns {list(df.columns)}: "
            + (f"missing {missing}" if missing else "")
            + ("; " if missing and unknown else "")
            + (f"unknown {unknown}" if unknown else "")
            + f". Expected {blended_areaperil_equal_headers} with an optional 'weight' column.")

    if 'weight' not in df.columns:
        weight_type = WEIGHT_EQUAL
    else:
        kind = df['weight'].dtype.kind
        if kind in 'iu':
            weight_type = WEIGHT_COUNT
            info = np.iinfo(blended_areaperil_count_dtype['weight'])
            if len(df) and (df['weight'].min() < info.min or df['weight'].max() > info.max):
                raise OasisException(f"{label}: integer weights must fit {blended_areaperil_count_dtype['weight']}")
        elif kind == 'f':
            weight_type = WEIGHT_FLOAT
            if df['weight'].isna().any():
                rows = (np.flatnonzero(df['weight'].isna().to_numpy())[:5] + 2).tolist()
                raise OasisException(f"{label}: weight is empty on line(s) {rows}")
        else:
            raise OasisException(f"{label}: weight column must hold integers or decimals, found {df['weight'].dtype}")

    dtype, _, _ = record_dtype(weight_type)
    records = np.empty(len(df), dtype=dtype)
    for name in dtype.names:
        records[name] = df[name].to_numpy()
    records = _keep_blended_ids(records, blended_areaperil_ids, label)
    return BlendTable(to_blend_table(records, weight_type), weight_type)


# ---------------------------------------------------------------------------------------------
# Model storage
# ---------------------------------------------------------------------------------------------

def read_blended_areaperil(storage, ignore_file_type=set(), blended_areaperil_ids=None):
    """Load and validate the model's blended areaperil table, if it has one.

    The binary form is preferred when both are present, as for the other model files.

    A run passes the ``areaperil_id`` values of its items as ``blended_areaperil_ids``, and only
    their rows are kept, before the table is sorted and validated. A model's table can hold tens of
    millions of rows for blended ids a portfolio never reads, and sorting and checking all of them
    was most of the time and memory of reading it. ``validate`` then checks the rows kept; csvtobin
    checks the whole table when it writes the binary.

    Args:
        storage (BaseStorage): model data storage.
        ignore_file_type (Set[str]): file extensions not to load.
        blended_areaperil_ids (array-like, optional): the ids a run reads; ids not in the table are
            ordinary areaperils and simply match no row. None keeps the whole table.

    Returns:
        BlendTable | None: the validated, sorted table; None when the model has no blended
        areaperils, which is the ordinary case, or the run reads none of them.
    """
    files = set(storage.listdir())
    for ext in ('bin', 'csv'):
        name = f'{BLENDED_AREAPERIL_FILE}.{ext}'
        if name not in files or ext in ignore_file_type:
            continue
        logger.debug(f"loading {storage.get_storage_url(name, encode_params=False)}")
        if ext == 'bin':
            with storage.open(name, 'rb') as f:
                blend = read_bin(f, label=name, blended_areaperil_ids=blended_areaperil_ids)
        else:
            with storage.open(name) as f:
                blend = read_csv(f, label=name, blended_areaperil_ids=blended_areaperil_ids)
        if blended_areaperil_ids is not None and len(blend.table) == 0:
            return None  # the run reads no blended id: as for a model without the table
        return validate(blend, label=name)
    return None


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------

def _ids(values, limit=5):
    values = np.unique(values)
    shown = ', '.join(str(v) for v in values[:limit])
    return shown + (f' ... ({len(values)} in all)' if len(values) > limit else '')


def validate(blend, label='blended areaperil table'):
    """Check the table's internal consistency and return it sorted by (blended id, placement).

    Checked, raising with the offending ids named:

    - every blended id names one ``placement_scheme_id``;
    - a blended id lists a ``placement_id`` once. The ids are identifiers, so any distinct values
      do; they need not start at 0 or be contiguous;
    - within a scheme every blended id lists the same placement ids, and a placement has one
      weight whichever blended id carries it -- the weights describe where the building is, not
      which grid is looking at it;
    - weights are finite and non-negative, and a count or equal scheme has a positive total;
    - float weights sum to at most 1 (within ``FLOAT_SUM_TOLERANCE``). Less than 1 is legal and
      means the building may be outside every position; more than 1 cannot mean anything, since
      positions past a cumulative weight of 1 would never be selected;
    - no blended id is also used as an ``areaperil_id``.

    Not checked, deliberately: that an ``areaperil_id`` exists in the model. A cell the footprint
    does not provide behaves as no hazard, which a model may use on purpose, and the engine only
    loads the footprint rows a run needs. Nor that a location's blended ids share a scheme: the
    table has no locations in it, so gulmc checks that when it builds its structures.

    Args:
        blend (BlendTable): table as read, in any row order.
        label (str): name used in messages.

    Returns:
        BlendTable: the same rows, sorted.
    """
    table, weight_type = blend
    record_dtype(weight_type)
    table = table[np.lexsort((table['placement_id'], table['blended_areaperil_id']))]
    n = len(table)
    if n == 0:
        logger.warning(f"{label} has no rows")
        return BlendTable(table, weight_type)

    blended = table['blended_areaperil_id']
    scheme = table['placement_scheme_id']
    placement = table['placement_id'].astype(np.int64)
    weight = table['weight']

    group_start = np.flatnonzero(np.r_[True, blended[1:] != blended[:-1]])
    group_size = np.diff(np.r_[group_start, n])
    first = np.repeat(group_start, group_size)        # row index of each row's group start

    bad = scheme != scheme[first]
    if bad.any():
        raise OasisException(f"{label}: blended_areaperil_id {_ids(blended[bad])} name more than one placement_scheme_id")

    bad = (blended[1:] == blended[:-1]) & (placement[1:] == placement[:-1])
    if bad.any():
        raise OasisException(f"{label}: blended_areaperil_id {_ids(blended[1:][bad])} list a placement_id more than once")

    # every blended id of a scheme lists the placements of the scheme's first blended id: same
    # count, then, row by row in placement order, the same id
    group_scheme = scheme[group_start]
    _, scheme_first_group = np.unique(group_scheme, return_index=True)
    _, group_scheme_idx = np.unique(group_scheme, return_inverse=True)
    reference_group = scheme_first_group[group_scheme_idx]
    bad_groups = group_size != group_size[reference_group]
    if not bad_groups.any():
        group_of_row = np.repeat(np.arange(group_start.shape[0]), group_size)
        reference_row = group_start[reference_group][group_of_row] + (np.arange(n) - first)
        bad_groups[group_of_row[placement != placement[reference_row]]] = True
    if bad_groups.any():
        raise OasisException(
            f"{label}: blended ids of placement_scheme_id {_ids(group_scheme[bad_groups])} list different placement_id "
            f"values (blended_areaperil_id {_ids(blended[group_start][bad_groups])}); every blended id of a scheme must "
            f"list the same placements")

    if weight_type != WEIGHT_EQUAL:
        bad = ~np.isfinite(weight) | (weight < 0)
        if bad.any():
            raise OasisException(f"{label}: blended_areaperil_id {_ids(blended[bad])} have negative or non-finite weights")
        order = np.lexsort((placement, scheme))
        s, p, w = scheme[order], placement[order], weight[order]
        bad = (s[1:] == s[:-1]) & (p[1:] == p[:-1]) & (w[1:] != w[:-1])
        if bad.any():
            raise OasisException(
                f"{label}: placement_scheme_id {_ids(s[1:][bad])} give one placement_id different weights in "
                f"different blended ids; a position's weight must be the same for every peril reading it")

    totals = np.add.reduceat(weight, group_start)
    if weight_type == WEIGHT_FLOAT:
        over = totals > 1.0 + FLOAT_SUM_TOLERANCE
        if over.any():
            raise OasisException(
                f"{label}: float weights of placement_scheme_id {_ids(group_scheme[over])} sum to more than 1 "
                f"(up to {totals[over].max():.6g}); positions past a cumulative weight of 1 would never be "
                f"selected. Use integer counts for relative weights, or rescale the weights to probabilities")
    else:
        bad = totals <= 0
        if bad.any():
            raise OasisException(
                f"{label}: placement_scheme_id {_ids(group_scheme[bad])} have a total weight of 0; with "
                f"{WEIGHT_TYPE_NAMES[weight_type]} weights no position could ever be selected")

    nested = isin_sorted(blended[group_start], table['areaperil_id'])
    if nested.any():
        raise OasisException(
            f"{label}: blended_areaperil_id {_ids(blended[group_start][nested])} also appear as areaperil_id; "
            f"blended ids and real cell ids must not overlap")

    return BlendTable(table, weight_type)


# ---------------------------------------------------------------------------------------------
# Blended areaperils of a run
# ---------------------------------------------------------------------------------------------

def build_blended_areaperils(items, blend=None):
    """Give every distinct item ``areaperil_id`` its blended areaperil.

    A blended areaperil is what an item's ``areaperil_id`` names: weighted placements, each read
    through one footprint areaperil. An id listed in the blend table takes its placements from
    there. Any other id is the size-1 case -- one placement of weight 1, read through the id
    itself -- so ordinary items take the same path as blended ones with K = 1.

    The K footprint areaperils of a blended areaperil are its distinct non-zero ``areaperil_id``
    values, in order of first placement, and ``areaperil_j`` maps each placement to one of them
    (-1 for ``areaperil_id = 0``, a placement this peril does not cover). A blended areaperil whose
    placements are all uncovered has K = 0: its items read no hazard and never produce a loss.

    Args:
        items (np.ndarray): items table with 'areaperil_id'.
        blend (BlendTable, optional): the validated blend table, sorted by (blended id,
            placement), or None when the model has none.

    Returns:
        tuple: ``items_blended_areaperil_idx`` (dense blended areaperil index per item), then the
        blended areaperil arrays: ``blended_areaperil_ja_offsets``,
        ``blended_areaperil_ja_areaperil_ids``, ``blended_areaperil_ja_probabilities``,
        ``blended_areaperil_placement_ja_offsets``, ``blended_areaperil_placement_ja_cum_weights``,
        ``blended_areaperil_placement_ja_areaperil_j``, and ``blended_areaperil_placement_schemes``,
        the ``placement_scheme_id`` of each blended areaperil (-1 for an id not in the blend table).
        The ids and the schemes are needed only while the structures are built; the event loop
        works with areaperil_j.
    """
    blended_ids, items_blended_areaperil_idx = np.unique(items['areaperil_id'], return_inverse=True)
    n_blended = blended_ids.shape[0]

    # rows of each id in the blend table; an id with none is a base areaperil
    if blend is None or blend.table.shape[0] == 0:
        row_start = row_end = np.zeros(n_blended, dtype=np.int64)
        table = None
    else:
        table = blend.table
        row_start = np.searchsorted(table['blended_areaperil_id'], blended_ids, side='left')
        row_end = np.searchsorted(table['blended_areaperil_id'], blended_ids, side='right')
        n_listed = len(unique_sorted(table['blended_areaperil_id']))
        n_used = int(np.count_nonzero(row_end > row_start))
        logger.info(f"blended areaperils: {n_used} of the {n_listed} in the blend table loaded are used by items")
    is_blended = row_end > row_start

    # per blended areaperil: its areaperils and placements, built as lists for the blended ones
    k = np.ones(n_blended, dtype=np.int64)
    n_placements = np.ones(n_blended, dtype=np.int64)
    blended_parts = {}
    blended_areaperil_placement_schemes = np.full(n_blended, -1, dtype=np.int64)
    for b in np.flatnonzero(is_blended):
        rows = table[row_start[b]:row_end[b]]
        blended_areaperil_placement_schemes[b] = rows['placement_scheme_id'][0]
        areaperil_ids = rows['areaperil_id']
        covered = areaperil_ids != 0
        _, first_seen, sorted_j = np.unique(areaperil_ids[covered], return_index=True, return_inverse=True)
        # j numbers the distinct areaperils in order of first placement: rank each sorted id's first row
        first_order = np.argsort(first_seen, kind='stable')
        distinct = areaperil_ids[covered][first_seen[first_order]]
        j_of_sorted = np.empty(first_order.shape[0], dtype=np.int32)
        j_of_sorted[first_order] = np.arange(first_order.shape[0], dtype=np.int32)
        areaperil_j = np.full(rows.shape[0], -1, dtype=np.int32)
        areaperil_j[covered] = j_of_sorted[sorted_j.reshape(-1)]
        cum_weights = np.cumsum(rows['weight'], dtype=np.float64)
        scale = placement_scale(cum_weights)
        probabilities = np.bincount(areaperil_j[covered], weights=rows['weight'][covered].astype(np.float64),
                                    minlength=distinct.shape[0]) / scale
        if cum_weights[-1] < 1.:
            # Float weights falling short of 1: the shortfall is a placement of its own, covered by
            # no areaperil, so it is drawn like any other -- even when the scheme has a single real
            # placement. Its index is the one the search returns past the last real placement, so
            # the draws are the same as without it.
            cum_weights = np.append(cum_weights, 1.)
            areaperil_j = np.append(areaperil_j, np.int32(-1))
        blended_parts[b] = (distinct, probabilities, cum_weights, areaperil_j, scale)
        k[b] = distinct.shape[0]
        n_placements[b] = cum_weights.shape[0]

    blended_areaperil_ja_offsets = np.zeros(n_blended + 1, dtype=oasis_int)
    np.cumsum(k, out=blended_areaperil_ja_offsets[1:])
    blended_areaperil_placement_ja_offsets = np.zeros(n_blended + 1, dtype=oasis_int)
    np.cumsum(n_placements, out=blended_areaperil_placement_ja_offsets[1:])

    # base areaperils first, all at once: one areaperil (the id itself), one placement of weight 1
    blended_areaperil_ja_areaperil_ids = np.empty(blended_areaperil_ja_offsets[-1], dtype=areaperil_int)
    blended_areaperil_ja_probabilities = np.ones(blended_areaperil_ja_offsets[-1], dtype=np.float64)
    blended_areaperil_placement_ja_cum_weights = np.ones(blended_areaperil_placement_ja_offsets[-1], dtype=np.float64)
    blended_areaperil_placement_ja_areaperil_j = np.zeros(blended_areaperil_placement_ja_offsets[-1], dtype=np.int32)
    base = ~is_blended
    blended_areaperil_ja_areaperil_ids[blended_areaperil_ja_offsets[:-1][base]] = blended_ids[base]

    for b, (distinct, probabilities, cum_weights, areaperil_j, scale) in blended_parts.items():
        ap = slice(blended_areaperil_ja_offsets[b], blended_areaperil_ja_offsets[b + 1])
        pl = slice(blended_areaperil_placement_ja_offsets[b], blended_areaperil_placement_ja_offsets[b + 1])
        blended_areaperil_ja_areaperil_ids[ap] = distinct
        blended_areaperil_ja_probabilities[ap] = probabilities
        blended_areaperil_placement_ja_cum_weights[pl] = cum_weights
        blended_areaperil_placement_ja_areaperil_j[pl] = areaperil_j

    return (items_blended_areaperil_idx.astype(oasis_int),
            blended_areaperil_ja_offsets,
            blended_areaperil_ja_areaperil_ids,
            blended_areaperil_ja_probabilities,
            blended_areaperil_placement_ja_offsets,
            blended_areaperil_placement_ja_cum_weights,
            blended_areaperil_placement_ja_areaperil_j,
            blended_areaperil_placement_schemes)


# ---------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------

@nb.njit(cache=True)
def placement_scale(cumulative):
    """What the placement uniform is multiplied by: the total weight, but never less than 1.

    That one rule serves every weight type. Counts and equal weights total at least 1, so they
    scale by their total. Float weights sum to at most 1 (the load validation refuses more, within
    its tolerance), so they scale by 1: a sum below 1 then leaves that share of samples unplaced,
    which is how a model says part of a location is outside every modelled position. Scaling float
    weights by their sum instead would silently normalise that shortfall away.
    """
    return max(1.0, cumulative[-1])


@nb.njit(cache=True)
def placement_point(cumulative, u):
    """Where uniform ``u`` in [0, 1] falls on the running weight: ``u`` scaled, kept below the scale.

    The Latin Hypercube generator returns values in (0, 1], so u can be exactly 1; and u just below
    1 can round u * scale up to the total. Either way it belongs to the top of the range, which is
    the last position, or unplaced when float weights fall short of 1.
    """
    scale = placement_scale(cumulative)
    x = u * scale
    if x >= scale:
        x = np.nextafter(scale, 0.0)
    return x


@nb.njit(cache=True)
def select_placement(cumulative, u):
    """Position selected by uniform ``u`` in [0, 1], or ``len(cumulative)`` when unplaced.

    ``cumulative`` is the running weight of the positions in placement order, scaled as
    ``placement_scale`` says. Unplaced happens only for float weights summing to less than 1, and
    means the building is outside every modelled position for that sample. Positions of zero weight
    are never selected.
    """
    return np.searchsorted(cumulative, placement_point(cumulative, u), side='right')


@nb.njit(cache=True)
def build_placement_guide(cumulative, guide):
    """Fill ``guide`` for ``select_placement_guided``.

    Entry g is ``select_placement``'s answer at the start of the g-th of ``len(guide)`` equal slices
    of the scaled range.
    """
    scale = placement_scale(cumulative)
    n_guide = guide.shape[0]
    i = 0
    for g in range(n_guide):
        x = g * scale / n_guide
        while i < cumulative.shape[0] and cumulative[i] <= x:
            i += 1
        guide[g] = i


@nb.njit(cache=True)
def select_placement_guided(cumulative, guide, u):
    """``select_placement``, in a few steps rather than a binary search over every position.

    The guide (``build_placement_guide``) gives the answer at the start of the slice ``u`` falls
    in; a scan from there finds it. The scan moves back as well as forward, so a slice misjudged by
    a rounding in either direction still gives exactly ``select_placement``'s answer. With as many
    slices as positions it takes about one step.
    """
    x = placement_point(cumulative, u)
    n_guide = guide.shape[0]
    g = min(int(x * n_guide / placement_scale(cumulative)), n_guide - 1)
    i = guide[g]
    while i > 0 and cumulative[i - 1] > x:
        i -= 1
    while i < cumulative.shape[0] and cumulative[i] <= x:
        i += 1
    return i
