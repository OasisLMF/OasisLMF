"""Unified integer key → index lookup.

Auto-selects strategy at build time:
    mode 0: flat   (density >= 25%, shifted by min_id)
    mode 1: sorted uniform   (avg_err / n < 0.02, use interpolation)
    mode 2: sorted non-uniform (use binary search)

Keys must be sorted on input. Return array has same dtype as input keys.

Sorted arrays, with or without an index (the search the sorted modes are made of):
    lower_bound(values, start, end, key)  first position in [start, end) holding key or more
    gallop(values, start, end, key)       the same, searched outward from start: cheap when near
    intersect_sorted(...)                 the positions of a's values also in b, both ascending

Lookups, by the order the keys come in:
    get_idx(arr, key), get_idx_batch      any order, each key on its own
    get_idx_sorted_batch                  mostly ascending: a sorted index gallops from key to key

Header (first HEADER elements, same dtype as keys):
    arr[0] = mode (0=flat, 1=sorted_uniform, 2=sorted_nonuniform)
    arr[1] = n_keys
    arr[2] = min_id
    arr[3] = max_id

Data (arr[HEADER:]):
    Flat:   arr[HEADER + (key - min_id)] = index  (NOT_FOUND = empty)
    Sorted: arr[HEADER + i] = keys[i], position i = index

Batch output:
    out[i] = index into keys passed to build(), or NOT_FOUND (0xFFFFFFFF).
"""
import numpy as np
import numba as nb
from numba import types

HEADER = 4
HEADER_N_KEYS = 1
NOT_FOUND = np.uint32(0xFFFFFFFF)

MODE_FLAT = 0
MODE_SORTED_UNIFORM = 1
MODE_SORTED_NONUNIFORM = 2
MODE_EMPTY = 3

# Build-time mode selection thresholds.
FLAT_DENSITY_THRESHOLD = 0.25       # density >= this → MODE_FLAT
# Scale-invariant: _avg_err / n is the average fraction of n by which a
# linear interpolation mispredicts a key's position. Empirical bench shows
# the interp-vs-binary crossover sits around 0.02–0.075 depending on the
# distribution shape; 0.02 is the tightest value that classifies every
# distribution tested correctly. See tmp/id_index_bench/bench_heuristic.py.
SORTED_UNIFORM_REL_ERR = 0.02       # _avg_err / n < this → MODE_SORTED_UNIFORM
# get_idx_sorted_batch: on a uniform index, keys further apart than this (in index keys, on average)
# are found faster by interpolation each than by galloping (measured crossover: 120 to 1200)
INTERP_GAP = 400

# dtype shorthand (used for hot-path helper signatures)
_u32 = types.uint32
_i32 = types.int32
_u64 = types.uint64
_i64 = types.int64
_u32_1d = _u32[::1]
_i32_1d = _i32[::1]
_u64_1d = _u64[::1]
_i64_1d = _i64[::1]


# ──────────────────────────────────────────────────────────
# Build
# ──────────────────────────────────────────────────────────

@nb.njit(cache=True)
def _avg_err(sorted_keys):
    """Average interpolation estimation error (sampled)."""
    if len(sorted_keys) < 2:
        return 0.0
    lo_val = np.float64(sorted_keys[0])
    hi_val = np.float64(sorted_keys[len(sorted_keys) - 1])
    if hi_val == lo_val:
        return 0.0
    total = 0.0
    step = max(1, len(sorted_keys) // 1000)
    count = 0
    for i in range(0, len(sorted_keys), step):
        frac = (np.float64(sorted_keys[i]) - lo_val) / (hi_val - lo_val)
        total += abs(frac * (len(sorted_keys) - 1) - i)
        count += 1
    return total / count


@nb.njit(cache=True)
def build(keys):
    """Build a self-describing lookup structure.

    Args:
        keys: sorted array of unique keys (uint32, int32, uint64, or int64).

    Returns:
        arr: array of same dtype as keys, with header + data.
    """
    n = keys.shape[0]
    dtype = keys.dtype

    if n == 0:
        arr = np.zeros(HEADER, dtype=dtype)
        arr[0] = MODE_EMPTY
        return arr

    min_id = keys[0]
    max_id = keys[-1]

    id_range = np.int64(max_id) - np.int64(min_id) + 1
    density = n / id_range

    # ── FLAT MODE ──
    if density >= FLAT_DENSITY_THRESHOLD:
        arr = np.full(HEADER + id_range, NOT_FOUND, dtype=dtype)
        arr[0] = MODE_FLAT
        arr[1] = dtype.type(n)
        arr[2] = min_id
        arr[3] = max_id
        data = arr[HEADER:]
        for i in range(n):
            data[np.int64(keys[i] - min_id)] = dtype.type(i)
        return arr

    # ── SORTED MODE (keys already sorted, store directly) ──
    rel_error = _avg_err(keys) / n
    if rel_error < SORTED_UNIFORM_REL_ERR:
        mode = MODE_SORTED_UNIFORM
    else:
        mode = MODE_SORTED_NONUNIFORM

    arr = np.empty(HEADER + n, dtype=dtype)
    arr[0] = dtype.type(mode)
    arr[1] = dtype.type(n)
    arr[2] = min_id
    arr[3] = max_id
    arr[HEADER:] = keys[:]

    return arr


# ──────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────

@nb.njit([_u32(_u32_1d, _u32, _u32, _u32),
          _u32(_i32_1d, _i32, _i32, _i32),
          _u32(_u64_1d, _u64, _u64, _u64),
          _u32(_i64_1d, _i64, _i64, _i64)], cache=True, inline='always')
def _flat_lookup(flat_data, key, min_id, max_id):
    """O(1) flat lookup. Returns index or NOT_FOUND."""
    return NOT_FOUND if key < min_id or key > max_id else flat_data[np.int64(key - min_id)]


@nb.njit([_i64(_u32_1d, _u32, _i64),
          _i64(_i32_1d, _i32, _i64),
          _i64(_u64_1d, _u64, _i64),
          _i64(_i64_1d, _i64, _i64)], cache=True, inline='always')
def _interp_find_pos(data, key, lo):
    """Interpolation search returning position.
    If data[pos] == key: found at pos. Otherwise: not found, pos is resume point.
    """
    hi = len(data) - 1
    lo_val = data[lo]
    hi_val = data[hi]
    if key <= lo_val:
        return lo
    if key >= hi_val:
        return hi
    while lo < hi:
        frac = np.float64(key - lo_val) / np.float64(hi_val - lo_val)
        mid = lo + np.int64(frac * (hi - lo))
        mid_val = data[mid]
        if key < mid_val:
            hi = mid - 1
            hi_val = data[hi]
            if key >= hi_val:
                return hi
        else:
            lo = mid + 1
            lo_val = data[lo]
            if key < lo_val:
                return mid
    return hi


@nb.njit([_u32(_u32_1d, _u32),
          _u32(_i32_1d, _i32),
          _u32(_u64_1d, _u64),
          _u32(_i64_1d, _i64)], cache=True, inline='always')
def _interp_search(data, key):
    """Interpolation search. Returns sorted position or NOT_FOUND."""
    pos = _interp_find_pos(data, key, np.int64(0))
    if data[pos] == key:
        return np.uint32(pos)
    return NOT_FOUND


# ──────────────────────────────────────────────────────────
# Sorted arrays
# ──────────────────────────────────────────────────────────
# Values are compared in their own types: a key is never uint64 against signed values, which
# numba would compare as float64.

@nb.njit(cache=True)
def lower_bound(values, start, end, key):
    """The first position in ``values[start:end]`` (ascending) holding ``key`` or more, ``end`` if none."""
    while start < end:
        middle = (start + end) >> 1
        if values[middle] < key:
            start = middle + 1
        else:
            end = middle
    return start


@nb.njit(cache=True)
def gallop(values, start, end, key):
    """``lower_bound``, searched outward from ``start``: probes 1, 2, 4... past it, then bisects the last step.

    About 2 log2(d) comparisons for an answer d past ``start``, whatever the length: a key at
    ``start`` costs one, so a run of ascending keys walks the values like a merge where they are
    dense and jumps like a binary search where they are sparse.
    """
    step = 1
    probe = start
    while probe < end and values[probe] < key:
        start = probe + 1
        probe += step
        step <<= 1
    return lower_bound(values, start, min(probe, end), key)


@nb.njit(cache=True)
def intersect_sorted(a, a_start, a_end, b, b_start, b_end, out, n_out):
    """Write to ``out`` from ``n_out`` the positions in ``a[a_start:a_end]`` of the values also in ``b[b_start:b_end]``.

    Both ascending and distinct; ``out`` must have room for the shorter of the two. Returns the
    new count. Each side gallops to the other's value, so it costs about the shorter length times
    log2 of the length ratio: a short list against a long one costs the short one.
    """
    i = a_start
    j = b_start
    while i < a_end and j < b_end:
        if a[i] == b[j]:
            out[n_out] = i
            n_out += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i = gallop(a, i + 1, a_end, b[j])
        else:
            j = gallop(b, j + 1, b_end, a[i])
    return n_out


# ──────────────────────────────────────────────────────────
# Single lookup
# ──────────────────────────────────────────────────────────


@nb.njit(cache=True)
def get_idx(arr, key):
    """Single lookup. Returns uint32 index or NOT_FOUND.

    Note: explicit np.uint32() casts ensure the NOT_FOUND sentinel (0xFFFFFFFF)
    is returned correctly even when the underlying array has a signed dtype
    (e.g. int32 flat arrays store NOT_FOUND as -1, which must be cast to uint32).
    """
    mode = arr[0]
    data = arr[HEADER:]
    if mode == MODE_FLAT:
        return np.uint32(_flat_lookup(data, key, arr[2], arr[3]))
    if mode == MODE_SORTED_UNIFORM:
        return np.uint32(_interp_search(data, key))
    if mode == MODE_SORTED_NONUNIFORM:
        # a sorted index holds at least one key, where a search past them all stops. Its position
        # is read unchecked: a range check there keeps a refcount of arr on every lookup
        pos = lower_bound(data, 0, data.shape[0] - 1, key)
        return np.uint32(pos) if data[pos] == key else NOT_FOUND
    return NOT_FOUND


# ──────────────────────────────────────────────────────────
# Batch lookup (unsorted keys)
# ──────────────────────────────────────────────────────────

@nb.njit(cache=True)
def get_idx_batch(arr, keys, out):
    """Batch lookup, keys in any order.

    Args:
        arr: structure from build().
        keys: array of lookup keys (same dtype as build input).
        out: uint32 array of length len(keys).
    """
    for i in range(keys.shape[0]):
        out[i] = get_idx(arr, keys[i])


@nb.njit(cache=True)
def get_idx_sorted_batch(arr, sorted_keys, out):
    """Batch lookup for mostly ascending keys.

    A flat index looks each key up on its own, the cheapest when they are sparse in it, and so does
    a uniform one when they are very sparse (more than ``INTERP_GAP`` index keys apart on average),
    interpolation finding a key in a probe or two. Otherwise a sorted index gallops from each key's
    position to the next's (see gallop): a step or two when they are dense, about the log of the
    gap when sparse, rather than a search of the whole index per key.
    A key below the one before restarts from the start, so keys in any order are found, and
    ascending runs that restart (a footprint's sections) stay fast. The position, not the result,
    is carried from key to key: carrying whether a key was found makes each search wait on the
    last one's load, and costs about half again.

    Args:
        arr: structure from build().
        sorted_keys: mostly ascending array (same dtype as build input).
        out: uint32 array of length len(sorted_keys).
    """
    mode = arr[0]
    if (mode == MODE_FLAT or mode == MODE_EMPTY
            or (mode == MODE_SORTED_UNIFORM and np.int64(arr[1]) > INTERP_GAP * sorted_keys.shape[0])):
        get_idx_batch(arr, sorted_keys, out)
        return
    pos = HEADER
    for i in range(sorted_keys.shape[0]):
        key = sorted_keys[i]
        if pos > HEADER and arr[pos - 1] >= key:
            pos = HEADER
        pos = gallop(arr, pos, arr.shape[0], key)
        out[i] = np.uint32(pos - HEADER) if pos < arr.shape[0] and arr[pos] == key else NOT_FOUND


# ──────────────────────────────────────────────────────────
# Match: find query keys in target
# ──────────────────────────────────────────────────────────


@nb.njit(cache=True)
def match(target, query, out):
    """For each key in query, find its index in target.

    Args:
        target: structure from build() (the keys to search in).
        query:  structure from build() (the keys to look up).
        out:    uint32 array of length n_query_keys.
                out[i] = index of query's i-th key in target, or NOT_FOUND.

    Auto-selects strategy:
        query sorted           -> delegates to get_idx_sorted_batch
        both flat              -> iterate overlap range, O(1) per key
        query flat, target sorted -> iterate target overlap, flat check in query
    """
    mode_q = np.int64(query[0])
    n_q = np.int64(query[1])
    mode_t = np.int64(target[0])
    n_t = np.int64(target[1])

    out[:n_q] = NOT_FOUND

    if n_q == 0 or n_t == 0:
        return

    min_q = query[2]
    max_q = query[3]
    min_t = target[2]
    max_t = target[3]

    # ── both sorted: merge scan ──
    if mode_q != MODE_FLAT:
        get_idx_sorted_batch(target, query[HEADER:], out)
        return

    # ── both flat: iterate overlap range ──
    if mode_t == MODE_FLAT:
        flat_t = target[HEADER:]
        # both flat: iterate overlap range
        overlap_lo = np.int64(min_q) if np.int64(min_q) > np.int64(min_t) else np.int64(min_t)
        overlap_hi = np.int64(max_q) if np.int64(max_q) < np.int64(max_t) else np.int64(max_t)
        if overlap_lo > overlap_hi:
            return
        flat_q = query[HEADER:]
        min_q_i64 = np.int64(min_q)
        min_t_i64 = np.int64(min_t)
        for key_i64 in range(overlap_lo, overlap_hi + 1):
            val_q = flat_q[key_i64 - min_q_i64]
            if val_q == NOT_FOUND:  # no value to find in query
                continue
            val_t = flat_t[key_i64 - min_t_i64]
            if val_t != NOT_FOUND:  # value found in target and query
                out[val_q] = val_t
        return

    # ── query flat, target sorted: iterate through target, flat check in query ──
    flat_q = query[HEADER:]
    data_t = target[HEADER:]
    min_q_i64 = np.int64(min_q)

    # find first target key >= min_q
    j_start = lower_bound(data_t, 0, n_t, min_q)

    for j in range(j_start, n_t):
        key = data_t[j]  # look key in target
        if key > max_q:  # target key is out of query range
            return
        val_q = flat_q[np.int64(key) - min_q_i64]  # check corresponding key index in flat query
        if val_q != NOT_FOUND:  # query has a value
            out[val_q] = np.uint32(j)
