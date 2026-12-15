"""This file is the entry point for the gul command for the package."""
import logging
from math import sqrt
import os
import sys
from contextlib import ExitStack

import numpy as np
from numba import njit
from oasislmf.utils.ping import EventProgress

from oasislmf.pytools.common.data import correlations_dtype, items_dtype, unique_sorted
from oasislmf.pytools.common.id_index import lower_bound
from oasislmf.pytools.common.event_stream import (PIPE_CAPACITY, check_packed_item_fits, check_packing_supported,
                                                  encode_sidx, max_emitted_blocks,
                                                  mv_write_item_header, write_mv_to_stream,
                                                  mv_write_sidx_loss,
                                                  stream_info_to_bytes, LOSS_STREAM_ID, ITEM_STREAM,
                                                  ITEM_PACKED_STREAM)
from oasislmf.pytools.getmodel.common import oasis_float
from oasislmf.pytools.common.data import areaperil_int, oasis_int
from oasislmf.pytools.common.hashmap import (
    init_dict, unpack as hm_unpack, rehash as hm_rehash,
    _try_add_key as hm_try_add_key, i_add_key_fail as hm_i_add_key_fail,
)
from oasislmf.pytools.gul.common import (SPECIAL_SIDX, CHANCE_OF_LOSS_IDX,
                                         MAX_LOSS_IDX,
                                         MEAN_IDX, NUM_IDX, STD_DEV_IDX,
                                         TIV_IDX,
                                         gulSampleslevelHeader_size,
                                         gulSampleslevelRec_size)
from oasislmf.pytools.gul.core import (compute_mean_loss, get_gul,
                                       accumulate_hermite_coeffs, loss_correlation, HERMITE_TERMS,
                                       apply_alloc_rule)
from oasislmf.pytools.gul.io import read_getmodel_stream
from oasislmf.pytools.gul.random import (_lh_philox_block, PHILOX_U32_MASK, PHILOX_SHIFT32,
                                         cdf_min,
                                         generate_correlated_hash_vector,
                                         get_corr_rval, get_random_generator,
                                         inv_factor, norm_factor, x_min)
from oasislmf.pytools.utils import redirect_logging

logger = logging.getLogger(__name__)


@njit(cache=True)
def adjust_byte_mv_size(byte_mv, max_bytes_per_coverage):
    """Adjust buff size so that the buffer fits the longest coverage

    Args:
        byte_mv: numpy byte array
        max_bytes_per_coverage: max size possible to accommodate all the coverage in byte_mv

    Returns:
        byte_mv: numpy byte array
    """
    #
    buff_size = byte_mv.shape[0]
    while buff_size < max_bytes_per_coverage:
        buff_size *= 2

    if byte_mv.shape[0] < buff_size:
        # create a new bigger byte_mv
        byte_mv = np.empty(buff_size, dtype='b')

    return byte_mv


def gul_get_items(input_path, ignore_file_type=set()):
    """Load the items from the items file.

    Args:
        input_path (str): the path pointing to the file
        ignore_file_type (Set[str]): file extension to ignore when loading.

    Returns:
        Tuple[Dict[int, int], List[int], Dict[int, int], List[Tuple[int, int]], List[int]]
          vulnerability dictionary, vulnerability IDs, areaperil to vulnerability index dictionary,
          areaperil ID to vulnerability index array, areaperil ID to vulnerability array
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


item_map_key_dtype = np.dtype([('areaperil_id', areaperil_int), ('vulnerability_id', np.int32)])


@njit(cache=True, fastmath=True)
def generate_item_map(items, coverages):
    """Generate item_map as a hashmap + jagged array; requires items to be sorted.

    Items must be sorted by (areaperil_id, vulnerability_id). Builds:
        - hashmap: (areaperil_id, vulnerability_id) → pair_index
        - jagged:  pair_index → item indices via ja_offsets / ja_item_idxs

    Args:
        items (numpy.ndarray): 1-d structured array sorted by
            (areaperil_id, vulnerability_id).
        coverages (numpy.ndarray): coverage id to information on items.

    Returns:
        item_map_hm (np.array[uint8]): packed hashmap table.
        item_map_hm_keys (np.array[item_map_key_dtype]): key storage for the hashmap.
        item_map_ja_offsets (np.array[oasis_int]): CSR offsets (N_pairs + 1).
    """
    N = items.shape[0]

    # Pass 1: extract unique (areaperil_id, vulnerability_id) pairs and record pair boundaries
    item_map_hm_keys = np.empty(max(N, 1), dtype=item_map_key_dtype)
    item_map_ja_offsets = np.empty(N + 1, dtype=oasis_int)
    item_map_ja_offsets[0] = 0
    pair_idx = np.int32(-1)
    prev_ap = areaperil_int.type(0)
    prev_vuln = np.int32(-1)
    for j in range(N):
        ap = items[j]['areaperil_id']
        vuln = items[j]['vulnerability_id']
        coverages[items[j]['coverage_id']]['max_items'] += 1
        if ap != prev_ap or vuln != prev_vuln:
            if pair_idx >= 0:
                item_map_ja_offsets[pair_idx + 1] = j
            pair_idx += 1
            item_map_hm_keys[pair_idx]['areaperil_id'] = ap
            item_map_hm_keys[pair_idx]['vulnerability_id'] = vuln
            prev_ap = ap
            prev_vuln = vuln
    if pair_idx >= 0:
        item_map_ja_offsets[pair_idx + 1] = N
    n_pairs = pair_idx + 1
    item_map_hm_keys = item_map_hm_keys[:n_pairs]
    item_map_ja_offsets = item_map_ja_offsets[:n_pairs + 1]

    # Pass 2: build hashmap from the extracted keys (by-position mode)
    item_map_hm = init_dict(n_pairs)
    hm_info, hm_lookup, hm_index = hm_unpack(item_map_hm)
    for i in range(n_pairs):
        result = hm_try_add_key(hm_info, hm_lookup, hm_index,
                                item_map_hm_keys, item_map_hm_keys[i], i)
        while result == hm_i_add_key_fail:
            item_map_hm = hm_rehash(item_map_hm, item_map_hm_keys)
            hm_info, hm_lookup, hm_index = hm_unpack(item_map_hm)
            result = hm_try_add_key(hm_info, hm_lookup, hm_index,
                                    item_map_hm_keys, item_map_hm_keys[i], i)

    return (item_map_hm, item_map_hm_keys, item_map_ja_offsets)


@redirect_logging(exec_name='gulpy')
def run(run_dir, ignore_file_type, sample_size, loss_threshold, alloc_rule, debug,
        random_generator, peril_filter=[], file_in=None, file_out=None, ignore_correlation=False, **kwargs):
    """Execute the main gulpy worklow.

    Args:
        run_dir: (str) the directory of where the process is running
        ignore_file_type (set(str)): file extension to ignore when loading
        sample_size (int): number of random samples to draw.
        loss_threshold (float): threshold above which losses are printed to the output stream.
        alloc_rule (int): back-allocation rule.
        debug (bool): if True, for each random sample, print to the output stream the random value
          instead of the loss.
        random_generator (int): random generator function id.
        peril_filter (list[int], optional): list of perils to include in the computation (all
          included if empty). Defaults to [].
        file_in (str, optional): filename of input stream. Defaults to None.
        file_out (str, optional): filename of output stream. Defaults to None.
        ignore_correlation (bool): if True, do not compute correlated random samples.
        **kwargs: additional keyword arguments, accepted and ignored so that callers can forward a
          wider parameter dict.

    Raises:
        ValueError: if alloc_rule is not 0, 1, or 2.

    Returns:
        int: 0 if no errors occurred.
    """
    logger.info("starting gulpy")

    # --- load or build read-only structures --------------------------------
    from oasislmf.pytools.gul.structure import (
        gulpy_structure_exists, load_gulpy_structure,
        build_structures as gul_build_structures,
    )
    if gulpy_structure_exists(run_dir):
        logger.info("loading pre-computed gulpy structures (shared memory)")
        structures = load_gulpy_structure(run_dir)
    else:
        logger.info("building gulpy structures from input files")
        structures = gul_build_structures(run_dir, ignore_file_type, peril_filter)

    damage_bins = structures['damage_bins']
    coverages = structures['coverages'].copy()  # writable copy: cur_items/start_items mutated per event
    items = structures['items']
    item_map_hm = structures['item_map_hm']
    item_map_hm_keys = structures['item_map_hm_keys']
    item_map_ja_offsets = structures['item_map_ja_offsets']

    # init array to store the coverages to be computed
    # coverages are numbered from 1, therefore skip element 0.
    compute = np.zeros(coverages.shape[0] + 1, items.dtype['coverage_id'])

    with ExitStack() as stack:
        # set up streams
        if file_in is None:
            streams_in = sys.stdin.buffer
        else:
            streams_in = stack.enter_context(open(file_in, 'rb'))

        if file_out is None or file_out == '-':
            stream_out = sys.stdout.buffer
        else:
            stream_out = stack.enter_context(open(file_out, 'wb'))

        # set the random generator function
        generate_rndm = get_random_generator(random_generator)

        # Building packing is the N > 1 case of one mechanism, not a second path: an unpacked run
        # is every item carrying one building, and the packed generator's first block per seed is
        # the legacy draw byte-for-byte. So the compute always takes the packed route.
        # Signed: magnitude is the building count, a negative sign means "keep the buildings
        # separate". Unpacked into locals wherever it is consumed -- never used raw as a bound.
        n_buildings_by_item_id = structures['n_buildings_by_item_id']
        if debug:
            # debug writes the random values drawn, one per building; summed at source they would
            # add up to anywhere in [0, N] instead of [0, 1], so every item keeps its buildings separate
            n_buildings_by_item_id = -np.abs(n_buildings_by_item_id)
        damage_correlation_by_item_id = structures['damage_correlation_by_item_id']
        max_buildings = int(np.abs(n_buildings_by_item_id).max())
        check_packing_supported(random_generator, n_buildings_by_item_id)
        # only kept-separate items meet either stream ceiling: a summed one writes a single
        # block at sidx 1..S however many buildings it carries
        emitted_blocks = max_emitted_blocks(n_buildings_by_item_id)
        check_packed_item_fits(emitted_blocks, sample_size)

        # The header has to wait for the building counts: the aggregation type says whether a
        # reader may meet a packed sidx, and only a kept-separate item emits one. A run that packs
        # nothing -- or packs only items summed at source -- declares ITEM_STREAM and is
        # byte-for-byte what it was before packing existed.
        stream_out.write(stream_info_to_bytes(
            LOSS_STREAM_ID, ITEM_PACKED_STREAM if emitted_blocks > 1 else ITEM_STREAM))
        stream_out.write(np.int32(sample_size).tobytes())

        if alloc_rule not in [0, 1, 2, 3]:
            raise ValueError(f"Expect alloc_rule to be 0, 1, 2, or 3, got {alloc_rule}")

        cursor = 0

        # create the array to store the seeds
        seeds = np.zeros(len(unique_sorted(items['group_id'])), dtype=items_dtype['group_id'])

        # --- correlation setup from pre-computed structures --------------------
        do_correlation = bool(structures['do_correlation'])
        if ignore_correlation:
            do_correlation = False
            logger.info("Correlated random number generation: switched OFF because --ignore-correlation is True.")
            # The structures were built with the file's correlation, and --ignore-correlation is a
            # RUN-time flag the build never saw. A summed packed item's std_dev is combined with
            # this value, so leaving it would report the spread of a correlation nothing drew --
            # and worse, the dummy norm_inv_cdf substituted below would make the Hermite
            # coefficients meaningless rather than merely stale. gulmc writes the effective value
            # per event for the same reason; gulpy carries it per item, so zero it here.
            damage_correlation_by_item_id = np.zeros_like(damage_correlation_by_item_id)

        if do_correlation:
            logger.info("Correlated random number generation: switched ON.")
            corr_data_by_item_id = structures['corr_data_by_item_id']
            unique_peril_correlation_groups = structures['unique_peril_correlation_groups']
            norm_inv_cdf = structures['norm_inv_cdf']
            norm_cdf = structures['norm_cdf']

            corr_seeds = np.zeros(np.max(unique_peril_correlation_groups) + 1, dtype='int64')

            arr_min, arr_min_cdf = x_min, cdf_min
            arr_inv_factor, arr_norm_factor = inv_factor, norm_factor

            # buffer to be re-used to store all the correlated random values
            z_unif = np.zeros(sample_size, dtype='float64')

        else:
            if not ignore_correlation:
                logger.info("Correlated random number generation: switched OFF because 0 peril correlation groups were detected or "
                            "the correlation value is zero for all peril correlation groups.")
            # create dummy data structures with proper dtypes to allow correct numba compilation
            corr_seeds = np.zeros(1, dtype='int64')
            corr_data_by_item_id = np.ndarray(1, dtype=correlations_dtype)
            arr_min, arr_min_cdf = 0., 0.
            arr_inv_factor, arr_norm_factor = 0., 0.
            norm_inv_cdf, norm_cdf = np.zeros(1, dtype='float64'), np.zeros(1, dtype='float64')
            z_unif = np.zeros(1, dtype='float64')

        # create buffer to be reused to store all losses for one coverage
        max_items_per_coverage = np.max(coverages[1:]['max_items'])
        losses_buffer = np.zeros((sample_size + NUM_IDX + 1, max_items_per_coverage), dtype=oasis_float)
        # Per-building samples: the specials stay on losses_buffer, being building-independent.
        # write_losses reduces across items at a fixed building and then sums the buildings, so a
        # coverage's every building has to be resident before any of it can be written: one run of
        # N * S per item, at run_offsets, every code in order (run_code_starts -1). The other
        # arrays are write_losses' scratch.
        sample_losses = np.zeros(max(sample_size, 1) * max_items_per_coverage * max_buildings, dtype=oasis_float)
        run_offsets = np.zeros(max_items_per_coverage, dtype=np.int64)
        run_lengths = np.zeros(max_items_per_coverage, dtype=np.int64)
        run_code_starts = np.full(max_items_per_coverage, -1, dtype=np.int64)
        no_codes = np.zeros(0, dtype=np.int64)
        item_cursor = np.zeros(max_items_per_coverage, dtype=np.int64)
        item_values = np.zeros(max_items_per_coverage, dtype=oasis_float)
        sample_acc = np.zeros(max(sample_size, 1), dtype=np.float64)
        # per item of the current coverage, the correlation between two of its buildings'
        # LOSSES -- 0 unless the item is summed and correlated, the only case that reads it
        loss_correlation_by_item = np.zeros(max_items_per_coverage, dtype=oasis_float)
        # Generator 2 is counter-based, so a building's block is a pure function of the group
        # key and the building index and can be produced where it is consumed -- which is the
        # reason it is the only generator packing is allowed on. These hold one building's worth;
        # empty_draws stands in for the per-group array that is then never built.
        lazy_draws = np.int8(1 if random_generator == 2 else 0)
        draw_scratch = np.zeros(max(sample_size, 1), dtype='float64')
        perm_scratch = np.zeros(max(sample_size, 1), dtype='float64')
        # 2d like the real array: numba unifies the two branches of the assignment below, and a
        # 1d stand-in would make rndms_base[rng_index] a scalar on one side and a row on the other
        empty_draws = np.empty((1, 1), dtype='float64')
        hermite_coeffs = np.zeros(HERMITE_TERMS, dtype='float64')
        # Resume point WITHIN a coverage, so a flush need not fall on a coverage boundary:
        # [0] is the next item of that coverage to process, [1] how many of its buildings have
        # already been emitted. gulpy signals resumption through its return value, so this is
        # carried in an array the callee mutates rather than on a state struct.
        byte_mv = np.empty(PIPE_CAPACITY * 2, dtype='b')

        # One block: the item header, a building's NUM_IDX specials and S samples, and the
        # delimiter. Only the first block of an item carries the header and only the last the
        # delimiter, so charging every block for both is a deliberate over-estimate.
        max_bytes_per_block = gulSampleslevelHeader_size + (sample_size + NUM_IDX + 1) * gulSampleslevelRec_size
        max_bytes_per_item = max_bytes_per_block
        # a kept-separate item writes one block of that per building; a summed one writes a single
        # block whatever it carries
        max_bytes_per_item *= max_emitted_blocks(n_buildings_by_item_id)

        progress = EventProgress(kwargs.get('socket_server', 'False'), kwargs.get("analysis_pk", None))
        for event_data in read_getmodel_stream(streams_in, items,
                                               item_map_hm, item_map_hm_keys,
                                               item_map_ja_offsets,
                                               coverages, compute, seeds):
            event_id, compute_i, items_data, damagecdfrecs, recs, rec_idx_ptr, rng_index = event_data

            # One row of sample_size per rng group. Generator 2 draws each building's block
            # where it is used instead, so nothing is built here for it -- see lazy_draws.
            if lazy_draws:
                rndms_base = empty_draws
            else:
                rndms_base = generate_rndm(seeds[:rng_index], sample_size)

            # to generate the correlated part, we do the hashing here for now (instead of in stream_to_data)
            # generate the correlated samples for the whole event, for all peril correlation groups
            if do_correlation:
                generate_correlated_hash_vector(unique_peril_correlation_groups, event_id, corr_seeds)
                eps_ij = generate_rndm(corr_seeds, sample_size, skip_seeds=1)

            else:
                # create dummy data structures with proper dtypes to allow correct numba compilation
                eps_ij = np.zeros((1, 1), dtype='float64')

            last_processed_coverage_ids_idx = 0

            # The buffer has to fit the longest coverage. compute_event_losses returns only
            # between coverages, so a coverage's whole output accumulates before anything is
            # written out -- whether it is emitted inline or through write_losses.
            required_bytes = int(coverages['cur_items'].max()) * max_bytes_per_item
            byte_mv = adjust_byte_mv_size(byte_mv, required_bytes)
            while last_processed_coverage_ids_idx < compute_i:
                resume_point_before = last_processed_coverage_ids_idx
                cursor, last_processed_coverage_ids_idx = compute_event_losses(
                    event_id, coverages, compute[:compute_i], items_data,
                    last_processed_coverage_ids_idx, sample_size, recs, rec_idx_ptr,
                    damage_bins, loss_threshold, losses_buffer, alloc_rule, do_correlation, eps_ij, corr_data_by_item_id,
                    arr_min, arr_inv_factor, norm_inv_cdf, arr_min_cdf, arr_norm_factor, norm_cdf, z_unif, debug,
                    sample_losses, run_offsets, run_lengths, run_code_starts, no_codes,
                    item_cursor, item_values, sample_acc, rndms_base,
                    seeds, lazy_draws, draw_scratch, perm_scratch,
                    loss_correlation_by_item, hermite_coeffs,
                    n_buildings_by_item_id, damage_correlation_by_item_id,
                    max_bytes_per_item, byte_mv, cursor
                )

                # A call that stops short must have advanced the resume point. It only stops
                # because the buffer is full, and the buffer is empty on entry, so if it stops at
                # the same place it will keep stopping there -- an infinite loop with no error.
                # The only thing that can move is the coverage index: a coverage is emitted whole,
                # so stopping means it did not start. The sizing above makes this unreachable;
                # the check turns a future violation of it into a failure rather than a hang.
                if (last_processed_coverage_ids_idx < compute_i
                        and last_processed_coverage_ids_idx <= resume_point_before):
                    raise RuntimeError(
                        f"gulpy made no progress on event {event_id}: it asked to resume at "
                        f"coverage {last_processed_coverage_ids_idx}, no further on than the "
                        f"{resume_point_before} it started from, having written {cursor} bytes "
                        f"into a {byte_mv.shape[0]} byte buffer, which must hold the largest "
                        f"coverage whole.")

                # write the losses to the output stream
                write_mv_to_stream(stream_out, byte_mv, cursor)

                cursor = 0

            logger.info(f"event {event_id} DONE")
            progress.event_done()

        progress.finish()
    return 0


@njit(cache=True, fastmath=True)
def compute_event_losses(event_id, coverages, coverage_ids, items_data,
                         last_processed_coverage_ids_idx, sample_size, recs, rec_idx_ptr, damage_bins,
                         loss_threshold, losses, alloc_rule, do_correlation, eps_ij, corr_data_by_item_id,
                         arr_min, arr_inv_factor, norm_inv_cdf, arr_min_cdf, arr_norm_factor, norm_cdf,
                         z_unif, debug, sample_losses, run_offsets, run_lengths, run_code_starts, codes,
                         item_cursor, item_values, sample_acc, rndms_base,
                         seeds, lazy_draws, draw_scratch, perm_scratch,
                         loss_correlation_by_item, hermite_coeffs,
                         n_buildings_by_item_id, damage_correlation_by_item_id,
                         max_bytes_per_item, byte_mv, cursor):
    """Compute losses for an event.

    Args:
        damage_correlation_by_item_id (numpy.array[oasis_float]): per item_id, the correlation
          actually applied to its damage draws -- 0 when correlation is off. Only a summed
          packed item reads it, to combine its buildings' variances.
        event_id (int32): event id.
        coverages (numpy.array[oasis_float]): array with the coverage values for each coverage_id.
        coverage_ids (numpy.array[int]): array of unique coverage ids used in this event.
        items_data (numpy.array[items_data_type]): items-related data.
        last_processed_coverage_ids_idx (int): index of the last coverage_id stored in `coverage_ids` that was fully processed
          and printed to the output stream.
        sample_size (int): number of random samples to draw.
        recs (numpy.array[ProbMean]): all the cdfs used in event_id.
        rec_idx_ptr (numpy.array[int]): array with the indices of `rec` where each cdf record starts.
        damage_bins (List[Union[damagebindictionaryCsv, damagebindictionary]]): loaded data from the damage_bin_dict file.
        loss_threshold (float): threshold above which losses are printed to the output stream.
        losses (numpy.array[oasis_float]): array (to be re-used) to store losses for all item_ids.
        alloc_rule (int): back-allocation rule.
        do_correlation (bool): if True, compute correlated random samples.
        eps_ij (np.array[float]): correlated random values for damage sampling.
        corr_data_by_item_id (np.array[correlations_dtype]): correlation values by item id.
        arr_min (float): minimum value of the inverse Gaussian cdf lookup table.
        arr_inv_factor (float): scaling factor to index the inverse Gaussian cdf lookup table.
        norm_inv_cdf (np.array[float]): inverse Gaussian cdf lookup table.
        arr_min_cdf (float): minimum value of the Gaussian cdf lookup table.
        arr_norm_factor (float): scaling factor to index the Gaussian cdf lookup table.
        norm_cdf (np.array[float]): Gaussian cdf lookup table.
        z_unif (np.array[float]): reusable buffer for correlated random values.
        debug (bool): if True, for each random sample, print to the output stream the random value
          instead of the loss.
        sample_losses (numpy.array[oasis_float]): reusable buffer of the coverage's per-building
          samples, one run of N * S per item (see write_losses).
        run_offsets (numpy.array[int64]): per item of the coverage, where its run starts.
        run_lengths (numpy.array[int64]): per item of the coverage, the length of its run.
        run_code_starts (numpy.array[int64]): -1 for every item: a run holds every code in order.
        codes (numpy.array[int64]): empty; no run lists its codes.
        item_cursor (numpy.array[int64]): write_losses' scratch, one per item.
        item_values (numpy.array[oasis_float]): write_losses' scratch, one per item.
        sample_acc (numpy.array[float64]): write_losses' scratch of S.
        rndms_base (numpy.array[float64]): 2d (rng groups, sample_size) random values, one row
          per group. Empty when lazy_draws is set, where it is never read.
        seeds (numpy.array[int]): per rng group, the Philox key. Read only when lazy_draws is
          set, where it replaces rndms_base entirely.
        lazy_draws (int8): 1 when the generator is counter-based (generator 2), where a building's
          block is produced on demand. It is also the only generator that packing is allowed on,
          so every other generator reaches the loop below with exactly one building.
        draw_scratch (numpy.array[float64]): length-S buffer for one building's block.
        perm_scratch (numpy.array[float64]): length-S scratch the block generator permutes in.
        n_buildings_by_item_id (numpy.array[int]): per item, the signed building count. The
            magnitude is how many buildings the item carries; a negative sign means those
            buildings must reach the financial module as separate blocks, positive that they are
            summed here. Unpack it before use -- a negative value as a loop bound silently does
            nothing.
        loss_correlation_by_item (numpy.array[oasis_float]): per item of the current coverage,
          the correlation between two of its buildings' losses. 0 for everything that does not
          report the spread of a sum.
        hermite_coeffs (numpy.array[float64]): length HERMITE_TERMS scratch for that.
        max_bytes_per_item (int): maximum bytes to be written in the output stream for an item.
        byte_mv (numpy.array): byte view of where the output is buffered.
        cursor (int): index of int32_mv where to start writing.

    Returns:
        int, int: updated value of cursor, last last_processed_coverage_ids_idx
    """
    for coverage_i in range(last_processed_coverage_ids_idx, coverage_ids.shape[0]):
        coverage = coverages[coverage_ids[coverage_i]]
        tiv = coverage['tiv']  # coverages are indexed from 1
        Nitem_ids = coverage['cur_items']
        exposureValue = tiv / Nitem_ids

        items = items_data[coverage['start_items']: coverage['start_items'] + coverage['cur_items']]

        # Every coverage is emitted whole -- there is no return between the first byte of a
        # coverage and its last -- so its output has to fit before we start. The bound
        # OVER-reserves: max_bytes_per_item carries max_emitted_blocks over EVERY item, so a
        # coverage of one-building items is charged for the largest packed item anywhere.
        if cursor + Nitem_ids * max_bytes_per_item > byte_mv.shape[0]:
            return cursor, last_processed_coverage_ids_idx

        run_offset = 0
        for item_i in range(coverage['cur_items']):
            item = items[item_i]
            run_offsets[item_i] = run_offset
            run_lengths[item_i] = 0
            damagecdf_i = item['damagecdf_i']
            rng_index = item['rng_index']
            rec = recs[rec_idx_ptr[damagecdf_i]:rec_idx_ptr[damagecdf_i + 1]]
            prob_to = rec['prob_to']
            bin_mean = rec['bin_mean']
            Nbins = len(prob_to)

            # compute mean values
            gul_mean, std_dev, chance_of_loss, max_loss = compute_mean_loss(
                tiv, prob_to, bin_mean, Nbins, damage_bins[Nbins - 1]['bin_to'],
            )

            losses[MAX_LOSS_IDX, item_i] = max_loss
            losses[CHANCE_OF_LOSS_IDX, item_i] = chance_of_loss
            losses[TIV_IDX, item_i] = exposureValue
            losses[STD_DEV_IDX, item_i] = std_dev
            losses[MEAN_IDX, item_i] = gul_mean

            # Only a SUMMED item reports the spread of a sum, and only then does the
            # correlation between two buildings' losses matter. gulpy samples no hazard, so
            # this item's own CDF is the whole story.
            item_rho = damage_correlation_by_item_id[item['item_id']]
            if n_buildings_by_item_id[item['item_id']] > 1 and item_rho > 0.:
                for k in range(HERMITE_TERMS):
                    hermite_coeffs[k] = 0.
                accumulate_hermite_coeffs(tiv, prob_to, bin_mean, Nbins, 1.,
                                          arr_min, arr_inv_factor, norm_inv_cdf, hermite_coeffs)
                loss_correlation_by_item[item_i] = loss_correlation(
                    hermite_coeffs, std_dev * std_dev, item_rho)
            else:
                loss_correlation_by_item[item_i] = 0.

            if sample_size > 0:
                # One block per building. An unpacked item is the N == 1 case, whose single block
                # is the legacy draw byte-for-byte. The specials above are building-independent.
                item_n_buildings = abs(n_buildings_by_item_id[item['item_id']])
                run_lengths[item_i] = item_n_buildings * sample_size
                run_offset += item_n_buildings * sample_size

                for building_i in range(item_n_buildings):
                    if lazy_draws:
                        gs = np.uint64(seeds[rng_index])
                        _lh_philox_block(np.uint32(gs & PHILOX_U32_MASK),
                                         np.uint32(gs >> PHILOX_SHIFT32), building_i, sample_size,
                                         perm_scratch[:sample_size], draw_scratch[:sample_size])
                        rndms = draw_scratch[:sample_size]
                    else:
                        rndms = rndms_base[rng_index]
                    if do_correlation and corr_data_by_item_id[item['item_id']]['damage_correlation_value'] > 0:
                        item_corr_data = corr_data_by_item_id[item['item_id']]
                        get_corr_rval(
                            eps_ij[item_corr_data['peril_correlation_group']], rndms,
                            item_corr_data['damage_correlation_value'], arr_min, norm_inv_cdf, arr_inv_factor,
                            arr_min_cdf, norm_cdf, arr_norm_factor, sample_size, z_unif
                        )
                        rndms = z_unif

                    building_start = run_offsets[item_i] + building_i * sample_size
                    if debug:
                        for sample_idx in range(1, sample_size + 1):
                            sample_losses[building_start + sample_idx - 1] = rndms[sample_idx - 1]
                    else:
                        for sample_idx in range(1, sample_size + 1):
                            # cap `rval` to the maximum `prob_to` value (which should be 1.)
                            rval = rndms[sample_idx - 1]

                            if rval >= prob_to[Nbins - 1]:
                                rval = np.float64(prob_to[Nbins - 1]) - 0.00000003
                                bin_idx = Nbins - 1
                            else:
                                # find the bin in which the random value `rval` falls into
                                # note that rec['bin_mean'] == damage_bins['interpolation'], therefore
                                # there's a 1:1 mapping between indices of rec and damage_bins
                                bin_idx = lower_bound(prob_to, 0, Nbins, rval)

                            # compute ground-up losses
                            gul = get_gul(
                                damage_bins['bin_from'][bin_idx],
                                damage_bins['bin_to'][bin_idx],
                                bin_mean[bin_idx],
                                prob_to[bin_idx - 1] * (bin_idx > 0),
                                prob_to[bin_idx],
                                rval,
                                tiv
                            )

                            if gul >= loss_threshold:
                                sample_losses[building_start + sample_idx - 1] = gul
                            else:
                                sample_losses[building_start + sample_idx - 1] = 0

        n_items = items.shape[0]
        cursor = write_losses(
            event_id, sample_size, loss_threshold, losses[:, :n_items], items['item_id'],
            n_buildings_by_item_id[items['item_id']], loss_correlation_by_item[:n_items], alloc_rule, tiv,
            sample_losses, run_offsets[:n_items], run_lengths[:n_items], run_code_starts[:n_items], codes,
            item_cursor, item_values, sample_acc, byte_mv, cursor)

        # register that another `coverage_id` has been processed
        last_processed_coverage_ids_idx += 1

    return cursor, last_processed_coverage_ids_idx


@njit(cache=True, fastmath=True)
def write_packed_building_specials(byte_mv, cursor, item_specials, b, sample_size):
    """Emit one building's analytic sidx.

    Args:
        byte_mv (numpy.ndarray): byte view of the output buffer.
        cursor (int): index in byte_mv at which to start writing.
        item_specials (numpy.array[oasis_float]): this item's ``losses[:, item_j]`` column.
        b (int): 1-based building index.
        sample_size (int): logical number of random samples per building (S).

    Returns:
        int: updated cursor.
    """
    for special_idx in SPECIAL_SIDX:
        cursor = mv_write_sidx_loss(byte_mv, cursor, encode_sidx(b, special_idx, sample_size),
                                    item_specials[special_idx])
    return cursor


@njit(cache=True, fastmath=True)
def write_summed_specials(byte_mv, cursor, item_specials, nb_buildings, loss_correlation):
    """Emit the specials of an item whose buildings are summed at source.

    Args:
        byte_mv (numpy.ndarray): byte view of the output buffer.
        cursor (int): index in byte_mv at which to start writing.
        item_specials (numpy.array[oasis_float]): this item's ``losses[:, item_j]`` column.
        nb_buildings (int): how many buildings are summed into this item's loss.
        loss_correlation (oasis_float): the correlation between two of this item's buildings'
            LOSSES, not the copula correlation applied to their draws. The two differ because the
            damage curve attenuates the copula -- see loss_correlation() in gul.core. 0 where
            correlation is off.

    Returns:
        int: updated cursor.
    """
    for special_idx in SPECIAL_SIDX:
        value = item_specials[special_idx]
        if special_idx == CHANCE_OF_LOSS_IDX:
            pass                      # a probability, shared by the buildings
        elif special_idx == STD_DEV_IDX:
            # The buildings of one item share damage_eps_ij[peril_correlation_group], so
            # they are NOT independent: var(sum) = sigma^2 * (N + N(N-1)*r), which is
            # N^2*r for large N rather than N. Scaling by sqrt(N) alone understates
            # sigma by about sqrt(N*r) -- 5.6x at 64 buildings and r 0.7, and it grows
            # with the count.
            #
            # r is the correlation between two buildings' LOSSES, which is NOT the copula
            # correlation: the damage curve attenuates it. Passing the copula value here
            # instead overstated sigma by up to ~39%. gul.core.loss_correlation does the
            # conversion, exactly under the one-factor copula.
            combined = nb_buildings + nb_buildings * (nb_buildings - 1) * loss_correlation
            value = value * sqrt(combined if combined > 0 else nb_buildings)
        else:
            value = value * nb_buildings   # mean, tiv and max are additive
        cursor = mv_write_sidx_loss(byte_mv, cursor, special_idx, value)
    return cursor


@njit(cache=True, inline='always')
def run_code(run_code_starts, codes, item_j, k):
    """The code ``(building - 1) * S + sample`` of entry ``k`` of an item's run of samples.

    A run that lists its codes starts at ``run_code_starts[item_j]`` in ``codes``. One that holds
    every code in order from ``c`` has ``-1 - c`` there instead: -1 for a run from the first
    building, less for a run from a later one (a window of buildings, see gulmc).
    """
    start = run_code_starts[item_j]
    return codes[start + k] if start >= 0 else -1 - start + k


@njit(cache=True, fastmath=True)
def cap_sample_runs(alloc_rule, tiv, sample_losses, run_offsets, run_lengths, run_code_starts, codes,
                    item_cursor, item_values):
    """Cap a coverage's sample losses at its TIV, in place, across its items at each code (see write_losses).

    The runs are merged by code: at each code, the items that have it, the others as 0. The specials
    are capped separately, once.
    """
    n_items = run_offsets.shape[0]
    # the items' values at one code, apply_alloc_rule's vector: sliced once here, not once per code
    # (a view per code is a reference count pair per code)
    values = item_values[:n_items]
    for item_j in range(n_items):
        item_cursor[item_j] = 0
    while True:
        code = -1
        for item_j in range(n_items):
            if item_cursor[item_j] < run_lengths[item_j]:
                item_code = run_code(run_code_starts, codes, item_j, item_cursor[item_j])
                if code < 0 or item_code < code:
                    code = item_code
        if code < 0:
            break
        for item_j in range(n_items):
            values[item_j] = 0.
            if (item_cursor[item_j] < run_lengths[item_j]
                    and run_code(run_code_starts, codes, item_j, item_cursor[item_j]) == code):
                values[item_j] = sample_losses[run_offsets[item_j] + item_cursor[item_j]]
        apply_alloc_rule(values, alloc_rule, tiv)
        for item_j in range(n_items):
            if (item_cursor[item_j] < run_lengths[item_j]
                    and run_code(run_code_starts, codes, item_j, item_cursor[item_j]) == code):
                sample_losses[run_offsets[item_j] + item_cursor[item_j]] = values[item_j]
                item_cursor[item_j] += 1


@njit(cache=True, fastmath=True)
def add_run(sample_acc, sample_size, sample_losses, run_offset, run_length, run_code_starts, codes, item_j):
    """Add an item's run of sample losses into ``sample_acc``, per sample, in building order.

    How an item summed at source gets its samples. A run is whole buildings, so a run holding
    every code starts at a sample 1 whatever its first code.
    """
    if run_code_starts[item_j] < 0:
        # every code in order: building after building, a contiguous add the compiler
        # vectorises across the samples
        # (a step of at least 1: with S = 0 the run is empty, but range refuses a 0 step)
        for building_start in range(run_offset, run_offset + run_length, max(sample_size, 1)):
            for sample_idx in range(sample_size):
                sample_acc[sample_idx] += sample_losses[building_start + sample_idx]
    else:
        # the codes ascend, so the building is recomputed only when a code leaves it
        building_code = 0
        for k in range(run_length):
            code = run_code(run_code_starts, codes, item_j, k)
            if code - building_code >= sample_size:
                building_code = (code // sample_size) * sample_size
            sample_acc[code - building_code] += sample_losses[run_offset + k]


@njit(cache=True, fastmath=True)
def write_item(event_id, item_id, packed_item, item_specials, loss_correlation, sample_size, loss_threshold,
               sample_losses, run_offset, run_length, run_code_starts, codes, item_j, sample_acc, byte_mv, cursor):
    """Write one item of a coverage (see write_losses): its buildings separate, or summed, from ``sample_acc`` (add_run).

    Returns:
        int: updated cursor.
    """
    cursor = mv_write_item_header(byte_mv, cursor, event_id, item_id)
    # Unpack the signed count into an unsigned bound and a flag. The raw value must never reach
    # a range(), which would silently iterate zero times and drop the item's buildings.
    nb_buildings = abs(packed_item)

    if packed_item < 0:
        # Every building's analytics, then every building's samples. A building's specials
        # encode to local - NUM_SPECIAL_SIDX * (b - 1), so they ascend as b FALLS, and the
        # samples ascend as b rises: the item comes out ascending end to end, which is what
        # the loss stream requires and what lets a repeated sidx be caught by a comparison.
        # The analytic values do not vary by building, so this only reorders writes.
        for b in range(nb_buildings, 0, -1):
            cursor = write_packed_building_specials(byte_mv, cursor, item_specials, b, sample_size)
        if loss_threshold > 0:
            # a sample the run does not list lost 0, below the threshold: only the run's count.
            # The codes ascend, so the building is recomputed only when a code leaves it.
            building_i = 0
            building_code = 0
            for k in range(run_length):
                loss = sample_losses[run_offset + k]
                if loss >= loss_threshold:
                    code = run_code(run_code_starts, codes, item_j, k)
                    if code - building_code >= sample_size:
                        building_i = code // sample_size
                        building_code = building_i * sample_size
                    cursor = mv_write_sidx_loss(byte_mv, cursor,
                                                encode_sidx(building_i + 1, code - building_code + 1, sample_size),
                                                loss)
        else:
            # every sample is written: entry `code` of a run holding every code (an item kept
            # separate is computed whole, never a window of its buildings), otherwise the run's
            # entry for it or 0
            every_code = run_code_starts[item_j] < 0
            k = 0
            for building_i in range(nb_buildings):
                for sample_idx in range(sample_size):
                    code = building_i * sample_size + sample_idx
                    loss = 0.
                    if every_code:
                        if code < run_length:
                            loss = sample_losses[run_offset + code]
                    elif k < run_length and run_code(run_code_starts, codes, item_j, k) == code:
                        loss = sample_losses[run_offset + k]
                        k += 1
                    if loss >= loss_threshold:
                        cursor = mv_write_sidx_loss(byte_mv, cursor, encode_sidx(building_i + 1, sample_idx + 1, sample_size), loss)
    else:
        # summed at source: an ordinary unpacked item covering all its buildings, each sample
        # the sum of its buildings', added in building order (add_run)
        cursor = write_summed_specials(byte_mv, cursor, item_specials, nb_buildings, loss_correlation)
        for sample_idx in range(1, sample_size + 1):
            loss = sample_acc[sample_idx - 1]
            if loss >= loss_threshold:
                cursor = mv_write_sidx_loss(byte_mv, cursor, sample_idx, loss)

    # one delimiter terminates the whole (multi-building) item
    return mv_write_sidx_loss(byte_mv, cursor, 0, 0)  # item delimiter


@njit(cache=True, fastmath=True)
def write_losses(event_id, sample_size, loss_threshold, losses, item_ids, n_buildings, loss_correlation,
                 alloc_rule, tiv, sample_losses, run_offsets, run_lengths, run_code_starts, codes,
                 item_cursor, item_values, sample_acc, byte_mv, cursor):
    """Write building-packed losses for one coverage to the output byte buffer.

    Each item's sample losses are a run in ``sample_losses``, ordered by code ``(building - 1) *
    S + sample`` (0-based building and sample). An item computed for every sample has every code
    0 .. N * S - 1, implicit (``run_code_starts`` -1, see run_code). Any other lists its codes in
    ``codes``: a code it does not list lost nothing. So an item of N buildings costs its run, not N * S, except
    where the stream itself needs every sample (kept separate with no loss threshold).

    A single item multiplexes its N buildings into the sample dimension via ``encode_sidx``:
    one stream item (header + delimiter) carries, per building ``b`` (1-based), that building's
    5 special records followed by its random samples. The special statistics (mean, std, tiv,
    chance-of-loss, max) are building-independent (they derive from the CDF, not the random
    draw), so the same ``losses[special, item_j]`` value is emitted for every building, only
    at building-shifted special sidx. The logical ``sample_size`` (S) written in the stream
    header is unchanged; the building index is recovered by consumers from the sidx.

    An item whose buildings nothing downstream can tell apart (a positive ``n_buildings``,
    i.e. the site levels sum them before applying any term) is written **summed** instead, as an
    ordinary unpacked item. Doing it here rather than in the financial module's reader is what
    keeps a packed stream unambiguous: the reader discriminates only on the sidx range, so if both
    kinds were emitted packed it could not tell which to collapse. Summing reproduces what the
    reader used to do on its behalf -- the additive specials (max, tiv, mean, and the std the
    financial module ignores) are scaled by the building count, chance-of-loss is
    building-independent and taken once -- so the result matches the aggregate of the same
    buildings as separate items.

    ``alloc_rule`` caps a coverage's item losses at its TIV. The coverage TIV here is the
    **per-building** share, because generation divides the location TIV by the building count, so
    the cap applies within each building block rather than across the location — which is exactly
    what row disaggregation does, where each building is its own coverage. The building-independent
    specials are capped once across items. Blocks are capped before they are summed, so a
    summed-at-source item comes out capped at ``n_buildings * tiv``, the location's TIV. The cap
    runs across the items at each code any of them has, the runs being merged by code; an item
    without the code takes part as a 0, which is what it lost there.

    Args:
        event_id (int32): event id.
        sample_size (int): logical number of random samples per building (S).
        loss_threshold (float): threshold above which random samples are written.
        losses (numpy.array[oasis_float]): 2d (S + NUM_IDX + 1, max_items) buffer; only the
          special rows (negative sidx) are read here.
        item_ids (numpy.array): item ids for the coverage being written.
        n_buildings (numpy.array[int]): per item in ``item_ids``, the SIGNED building count. The
            magnitude is how many buildings the item carries; a negative sign means they must be
            emitted as separate blocks, positive that they are summed into one ordinary item. It
            is unpacked into ``nb_buildings``/``keep_separate`` at the top of the write loop -- never
            use it raw as a bound.
        loss_correlation (numpy.array[oasis_float]): per item, the correlation between two of its
            buildings' LOSSES -- not the copula correlation applied to their draws, which the
            damage curve attenuates. 0 where correlation is off. Only a summed item reads it, to
            combine its buildings' variances.
        alloc_rule (int): back-allocation rule, deciding how the per-coverage TIV cap applies.
        tiv (oasis_float): the coverage's total insured value, per building.
        sample_losses (numpy.array[oasis_float]): the items' runs of sample losses; capped in place.
        run_offsets (numpy.array[int64]): per item, where its run starts in ``sample_losses``.
        run_lengths (numpy.array[int64]): per item, the length of its run.
        run_code_starts (numpy.array[int64]): per item, where its run's codes start in ``codes``,
          or -1 when its run holds every code in order (see run_code).
        codes (numpy.array[int64]): the codes of the runs that list theirs, ascending per run.
        item_cursor (numpy.array[int64]): scratch, one per item.
        item_values (numpy.array[oasis_float]): scratch, one per item.
        sample_acc (numpy.array[float64]): scratch of S, a summed item's samples.
        byte_mv (numpy.ndarray): byte view of the output buffer.
        cursor (int): index in byte_mv at which to start writing.

    Returns:
        int: updated cursor.
    """
    n_items = item_ids.shape[0]
    if alloc_rule != 0:
        for special in (TIV_IDX, MAX_LOSS_IDX, MEAN_IDX):
            apply_alloc_rule(losses[special], alloc_rule, tiv)
        cap_sample_runs(alloc_rule, tiv, sample_losses, run_offsets, run_lengths, run_code_starts, codes,
                        item_cursor, item_values)
    for item_j in range(n_items):
        if n_buildings[item_j] >= 0:
            for sample_idx in range(sample_size):
                sample_acc[sample_idx] = 0.
            add_run(sample_acc, sample_size, sample_losses, run_offsets[item_j], run_lengths[item_j],
                    run_code_starts, codes, item_j)
        cursor = write_item(event_id, item_ids[item_j], n_buildings[item_j], losses[:, item_j], loss_correlation[item_j],
                            sample_size, loss_threshold, sample_losses, run_offsets[item_j], run_lengths[item_j],
                            run_code_starts, codes, item_j, sample_acc, byte_mv, cursor)
    return cursor
