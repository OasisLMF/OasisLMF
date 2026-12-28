__all__ = [
    'extract_financial_structure',
    'load_financial_structure',
    'create_financial_structure',
    'load_static',
]

import logging
import os

import numpy as np
from numba import from_dtype, njit


from oasislmf.utils.exceptions import OasisException
from oasislmf.pytools.common.data import (FM_STRUCTURE_INFO_FILE, building_count_dtype, fm_structure_info_dtype, load_as_ndarray, load_as_array, almost_equal,
                                          fm_policytc_dtype,
                                          fm_profile_dtype, fm_profile_step_dtype,
                                          fm_programme_dtype,
                                          fm_xref_dtype,
                                          items_dtype,
                                          oasis_int, nb_oasis_int, oasis_float, null_index)
from oasislmf.pytools.common.input_files import read_coverage_buildings
from .common import (allowed_allocation_rule, need_extras, need_tiv_policy)

logger = logging.getLogger(__name__)

# financial structure processed array
nodes_array_dtype = from_dtype(np.dtype([('node_id', np.uint64),
                                         ('level_id', oasis_int),
                                         ('agg_id', oasis_int),
                                         ('layer_len', oasis_int),
                                         ('cross_layer_profile', oasis_int),
                                         ('profile_len', oasis_int),
                                         ('profiles', oasis_int),
                                         ('loss', oasis_int),
                                         ('net_loss', oasis_int),
                                         ('extra', oasis_int),
                                         ('is_reallocating', np.uint8),
                                         ('parent_len', oasis_int),
                                         ('parent', oasis_int),
                                         ('children', oasis_int),
                                         ('output_ids', oasis_int),
                                         ]))

compute_info_dtype = from_dtype(np.dtype([('allocation_rule', oasis_int),
                                          ('max_level', oasis_int),
                                          ('max_layer', oasis_int),
                                          ('node_len', oasis_int),
                                          ('children_len', oasis_int),
                                          ('parents_len', oasis_int),
                                          ('profile_len', oasis_int),
                                          ('loss_len', oasis_int),
                                          ('extra_len', oasis_int),
                                          ('compute_len', oasis_int),
                                          ('start_level', oasis_int),
                                          ('items_len', oasis_int),
                                          ('output_len', oasis_int),
                                          ('stepped', np.bool_),
                                          ('site_collapse_level', oasis_int),
                                          ('max_buildings', building_count_dtype),
                                          ('packable_node_len', oasis_int),
                                          ('packable_building_slots', oasis_int),
                                          ('packable_layer_slots', oasis_int),
                                          ('packable_extra_slots', oasis_int),
                                          ('back_alloc_level', oasis_int),
                                          ]))
profile_index_dtype = from_dtype(np.dtype([('i_start', oasis_int),
                                           ('i_end', oasis_int),
                                           ]))

# Profile entry dtype for CSR storage of programme_node_to_profiles
profile_entry_dtype = np.dtype([('layer_id', oasis_int),
                                ('i_start', oasis_int),
                                ('i_end', oasis_int)])


def load_fm_structure_info(static_path):
    """Read the building-packing structure info written next to the fm input files.

    Building-packed items keep their buildings apart until the site levels (the ones whose
    aggregation key includes ``risk_id``) have applied their terms per building. Neither which
    level that is nor how many buildings to make room for can be derived here: fm_programme levels
    are compacted, so only levels carrying terms get one and the numbering varies per portfolio,
    and the arena has to be sized before any item is read. Generation records both instead. The
    per-coverage counts themselves come from ``coverage_buildings`` (see read_coverage_buildings);
    this file carries only the portfolio-wide figures the arena is sized on.

    Args:
        static_path (str): path to the folder holding the static input files.

    Returns:
        tuple(int, int, int, int): the level after which packed buildings collapse, the largest
        number of buildings any one packed item carries, the SUM of those counts over the items that
        keep their buildings separate, and the exact count of packed slices the arena owes (0 where
        a field predates the file's layout). ``(0, 1, 0, 0)`` when the file is absent -- which is
        every input set not generated with building-packing.
    """
    fp = os.path.join(static_path, FM_STRUCTURE_INFO_FILE)
    if not os.path.exists(fp):
        return 0, 1, 0, 0
    record = np.fromfile(fp, dtype=fm_structure_info_dtype)
    if record.shape[0] == 0:
        # An empty file is the "nothing to collapse" case. Anything else that yields no record was
        # written against a different layout, and must fail rather than read as "no packing" --
        # that would drop the collapse silently and give wrong losses.
        if os.path.getsize(fp) != 0:
            raise OasisException(
                f"{fp} does not match the current structure-info record layout "
                f"({fm_structure_info_dtype.itemsize} bytes: "
                f"{', '.join(fm_structure_info_dtype.names)}). Regenerate the oasis files."
            )
        return 0, 1, 0, 0
    site_collapse_level = int(record[0]['site_collapse_level'])
    max_buildings = max(1, int(record[0]['max_buildings']))
    total = int(record[0]['total_packed_buildings'])
    if max_buildings > 1 and total < max_buildings:
        # total sizes the arena and can only be short of it by being wrong: under-reserving is a
        # write past the end of a numba array, which corrupts rather than raises.
        raise OasisException(
            f"{fp} declares max_buildings={max_buildings:,} but a total of only {total:,} packed "
            f"buildings, which cannot be right -- the total is a sum over the items the maximum "
            f"is taken from. Regenerate the oasis files."
        )
    return site_collapse_level, max_buildings, total, int(record[0]['packed_node_slots'])


def load_static(static_path):
    """Load the raw financial data from static_path as numpy ndarray
    first check if .bin file is present then try .cvs
    try loading profile_step before falling back to normal profile,

    Args:
        static_path (str): path to the folder holding the static input files

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[bool], np.ndarray, np.ndarray, np.ndarray, int, int]:
            - programme: link between nodes
            - policytc: info on layer
            - profile: policy profile can be profile_step or profile
            - stepped: True when fm_profile_step was loaded, None when falling back to fm_profile
            - xref: node to output_id
            - items: items (item_id and coverage_id mapping), empty when items and coverages
              disagree on the number of coverages
            - coverages: one building's ``tiv`` for each coverage id, empty when items and
              coverages disagree on the number of coverages
            - n_building: the signed building count for each coverage id, all ones when there is
              no coverage_buildings file
            - site_collapse_level: last level whose aggregation key includes ``risk_id``, after
              which building-packed items collapse to the sample size. 0 when the input set has
              no packed buildings (which is every input set not generated with building-packing)
            - max_buildings: largest number of buildings any one packed item carries, 1 when none

    Raises:
        FileNotFoundError: if one of the static is missing
    """
    programme = load_as_ndarray(static_path, 'fm_programme', fm_programme_dtype)
    policytc = load_as_ndarray(static_path, 'fm_policytc', fm_policytc_dtype)
    profile = load_as_ndarray(static_path, 'fm_profile_step', fm_profile_step_dtype, False)
    if len(profile) == 0:
        profile = load_as_ndarray(static_path, 'fm_profile', fm_profile_dtype)
        stepped = None
    else:
        stepped = True
    profile = profile.copy()  # profile is a memmap but we may update some value so we copy it into its own array.
    xref = load_as_ndarray(static_path, 'fm_xref', fm_xref_dtype)

    items = load_as_ndarray(static_path, 'items', items_dtype, must_exist=False)[['item_id', 'coverage_id']]
    coverages = load_as_array(static_path, 'coverages', oasis_float, must_exist=False)
    if np.unique(items['coverage_id']).shape[0] != coverages.shape[0]:
        # one of the file is missing we default to empty array
        items = np.empty(0, dtype=items_dtype)
        coverages = np.empty(0, dtype=oasis_float)

    # The per-coverage building count, from its own file -- coverages.bin stays the published
    # tiv-only format. It sizes the extras budget and scales the per-building tiv up to what a node
    # covers (get_tiv_csr). Absent for every unpacked input set, where every count is 1: the budget
    # falls back to its bound and the tiv is used as stored. Scattered to a dense array indexed by
    # coverage_id - 1, matching coverages.
    buildings = read_coverage_buildings(static_path)
    n_building = np.ones(coverages.shape[0], dtype=building_count_dtype)
    if buildings.shape[0] and coverages.shape[0]:
        if buildings.shape[0] != coverages.shape[0]:
            raise OasisException(
                f"coverage_buildings holds {buildings.shape[0]} coverages where coverages holds "
                f"{coverages.shape[0]}; the two are written together and must agree. "
                f"Regenerate the oasis files."
            )
        n_building[buildings['coverage_id'] - 1] = buildings['n_building']

    # The two files size the arena between them -- fm_structure_info the dense temporaries,
    # coverage_buildings the exact extras budget -- and generation writes them together. A folder
    # where they disagree under-reserves, which numba does not bounds-check: it corrupts rather
    # than raises. Only checked with coverages present; without them the budget falls back to
    # its portfolio-wide bound and never reads the counts.
    structure_info = load_fm_structure_info(static_path)
    max_buildings = structure_info[1]
    if coverages.shape[0]:
        if max_buildings > 1 and not buildings.shape[0]:
            raise OasisException(
                f"fm_structure_info declares up to {max_buildings:,} buildings per packed item, but "
                f"there is no coverage_buildings file; the two are written together. Regenerate the "
                f"oasis files.")
        # a negative count is one whose buildings stay separate, which is what max_buildings bounds;
        # a positive one was summed at source and never reaches fm packed
        most_separate = int(-n_building.min())
        if most_separate > max_buildings:
            raise OasisException(
                f"coverage_buildings has a coverage keeping {most_separate:,} buildings separate, "
                f"above the {max_buildings:,} fm_structure_info allows for; the two are written "
                f"together. Regenerate the oasis files.")

    return (programme, policytc, profile, stepped, xref, items, coverages, n_building) + structure_info


@njit(cache=True)
def does_nothing(profile):
    """Evaluate if the profile is just doing nothing to the loss.
    this allows to save some memory and compulation time and memory during the calculation

    Args:
        profile (fm_profile_dtype or fm_profile_step_dtype record): the profile row to evaluate

    Returns:
        bool: True is profile is actually doing nothing
    """
    return ((profile['calcrule_id'] == 100) or
            (profile['calcrule_id'] == 12 and almost_equal(profile['deductible1'], 0)) or
            (profile['calcrule_id'] == 15 and almost_equal(profile['limit1'], 1)) or
            (profile['calcrule_id'] == 16 and almost_equal(profile['deductible1'], 0)) or
            (profile['calcrule_id'] == 34 and almost_equal(profile['deductible1'], 0)
                and almost_equal(profile['attachment1'], 0)
                and almost_equal(profile['share1'], 1))
            )


@njit(cache=True)
def output_id_of(output_id_arr, items, items_len, layer_id):
    """The output_id the first of ``items`` has for ``layer_id``, 0 if none has one."""
    for i in range(items_len):
        if output_id_arr[items[i], layer_id]:
            return output_id_arr[items[i], layer_id]
    return 0


@njit(cache=True)
def get_all_children_csr(node_idx, children_indptr, children_data, items_only, max_nodes):
    """CSR version of get_all_children using NumPy arrays.

    Args:
        node_idx (int): Starting node index
        children_indptr (np.ndarray[oasis_int]): CSR row offsets for the parent->children relationship
        children_data (np.ndarray[oasis_int]): CSR child indices for the parent->children relationship
        items_only (bool): If True, only return leaf nodes (items)
        max_nodes (int): Maximum possible nodes (for pre-allocation)

    Returns:
        Tuple[np.ndarray, int]: result_array holding the node indices of children, and result_len,
            the number of valid entries in it
    """
    result = np.empty(max_nodes, dtype=oasis_int)
    stack = np.empty(max_nodes, dtype=oasis_int)
    result_len = 0
    stack_len = 1
    stack[0] = node_idx

    while stack_len > 0:
        stack_len -= 1
        current = stack[stack_len]
        start = children_indptr[current]
        end = children_indptr[current + 1]

        if start < end:  # has children
            if not items_only:
                result[result_len] = current
                result_len += 1
            for i in range(start, end):
                stack[stack_len] = children_data[i]
                stack_len += 1
        else:  # leaf node
            result[result_len] = current
            result_len += 1

    return result, result_len


@njit(cache=True)
def get_all_parent_csr(start_nodes, start_len, parents_indptr, parents_data, target_level, node_level_start, max_nodes):
    """CSR version of get_all_parent using NumPy arrays.

    Args:
        start_nodes (np.ndarray[oasis_int]): Array of starting node indices
        start_len (int): Number of valid entries in start_nodes
        parents_indptr (np.ndarray[oasis_int]): CSR row offsets for the child->parents relationship
        parents_data (np.ndarray[oasis_int]): CSR parent indices for the child->parents relationship
        target_level (int): Stop at nodes at this level
        node_level_start (np.ndarray[oasis_int]): Array to convert index to level
        max_nodes (int): Maximum possible nodes (for pre-allocation)

    Returns:
        Tuple[np.ndarray, int]: result_array holding the unique node indices at target_level, and
            result_len, the number of valid entries in it
    """
    result = np.empty(max_nodes, dtype=oasis_int)
    stack = np.empty(max_nodes, dtype=oasis_int)
    visited = np.zeros(max_nodes, dtype=np.uint8)  # Track unique results
    result_len = 0
    stack_len = 0

    # Initialize stack with start nodes
    for i in range(start_len):
        stack[stack_len] = start_nodes[i]
        stack_len += 1

    while stack_len > 0:
        stack_len -= 1
        current = stack[stack_len]
        start = parents_indptr[current]
        end = parents_indptr[current + 1]

        if start < end:  # has parents
            for i in range(start, end):
                parent_idx = parents_data[i]
                stack[stack_len] = parent_idx
                stack_len += 1
            # Check if current is at target level
            for level in range(node_level_start.shape[0] - 1):
                if node_level_start[level] < current <= node_level_start[level + 1]:
                    if level == target_level and visited[current] == 0:
                        visited[current] = 1
                        result[result_len] = current
                        result_len += 1
                    break
        else:
            # No parents - check if at or below target level
            for level in range(node_level_start.shape[0] - 1):
                if node_level_start[level] < current <= node_level_start[level + 1]:
                    if level <= target_level and visited[current] == 0:
                        visited[current] = 1
                        result[result_len] = current
                        result_len += 1
                    break

    return result, result_len


@njit(cache=True)
def get_tiv_csr(children_indices, children_len, items, coverages, n_building, node_level_start, start_level,
                per_building):
    """CSR-compatible version of get_tiv using node indices.

    The stored coverage TIV is one building's share: generation divides a location's TIV by its
    building count in every mode but ``none``. A node covering a coverage's ``|n_building|``
    buildings therefore owes ``|n_building|`` times it, unless the node is a level at or below the
    building collapse and the buildings are kept separate (``n_building < 0``), where the node
    covers one building. Preparation applies the same rule to %TIV deductibles and limits
    (``tiv_buildings_site``/``tiv_buildings_above`` in il_inputs.py); this is its run-time
    counterpart for the step policies, whose triggers and payouts are scaled here.

    Args:
        children_indices (np.ndarray[oasis_int]): Array of child node indices (item level nodes)
        children_len (int): Number of valid entries in children_indices
        items (np.ndarray[items_dtype]): Items array mapping item_id to coverage_id
        coverages (np.ndarray[oasis_float]): the per-building tiv for each coverage
        n_building (np.ndarray[int32]): the signed per-coverage building count
        node_level_start (np.ndarray[oasis_int]): Array for converting index to level/agg_id
        start_level (int): The start level (item level)
        per_building (bool): True when the node is at or below the building-collapse level, where
            kept-separate buildings each get their own node

    Returns:
        float: Total insured value for the children, counting each coverage at most once
    """
    used_cov = np.zeros(coverages.shape[0], dtype=np.uint8)
    tiv = 0
    item_level_start = node_level_start[start_level]

    for i in range(children_len):
        node_idx = children_indices[i]
        # Convert node index to agg_id (item_id for item level)
        agg_id = node_idx - item_level_start
        coverage_i = items[agg_id - 1]['coverage_id'] - 1
        if not used_cov[coverage_i]:
            used_cov[coverage_i] = 1
            buildings = n_building[coverage_i]
            if buildings < 0 and per_building:
                tiv += coverages[coverage_i]
            else:
                tiv += coverages[coverage_i] * abs(buildings)
    return tiv


@njit(cache=True)
def prepare_profile_simple(profile, tiv):
    # if use TIV convert calcrule to fix deductible
    if profile['calcrule_id'] == 4:
        profile['calcrule_id'] = 1
        profile['deductible1'] *= tiv

    elif profile['calcrule_id'] == 6:
        profile['calcrule_id'] = 12
        profile['deductible1'] *= tiv

    elif profile['calcrule_id'] == 18:
        profile['calcrule_id'] = 2
        profile['deductible1'] *= tiv

    elif profile['calcrule_id'] == 21:
        profile['calcrule_id'] = 13
        profile['deductible1'] *= tiv

    elif profile['calcrule_id'] == 9:
        profile['calcrule_id'] = 1
        profile['deductible1'] *= profile['limit1']
    elif profile['calcrule_id'] == 15:
        if profile['limit1'] >= 1:
            profile['calcrule_id'] = 12


@njit(cache=True)
def prepare_profile_stepped(profile, tiv):
    # if use TIV convert calcrule to fix deductible
    if profile['calcrule_id'] == 27:
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        loss = min(max(profile['payout_start'] * tiv - profile['deductible1'], 0), profile['limit1'])
        cond_loss = min(loss * profile['scale2'], profile['limit2'])
        profile['payout_start'] = (loss + cond_loss) * (1 + profile['scale1'])

    elif profile['calcrule_id'] == 28:
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        profile['scale1'] += 1

        if profile['payout_start'] == 0:  # backward compatibility v1.22.x
            profile['calcrule_id'] = 281

    elif profile['calcrule_id'] == 29:
        profile['calcrule_id'] = 27
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        loss = max(profile['payout_start'] * tiv - profile['deductible1'], 0)
        cond_loss = min(loss * profile['scale2'], profile['limit2'])
        profile['payout_start'] = (loss + cond_loss) * (1 + profile['scale1'])

    elif profile['calcrule_id'] == 30:
        profile['calcrule_id'] = 27
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        loss = max(profile['payout_start'] * profile['limit1'] - profile['deductible1'], 0)
        cond_loss = min(loss * profile['scale2'], profile['limit2'])
        profile['payout_start'] = (loss + cond_loss) * (1 + profile['scale1'])

    elif profile['calcrule_id'] == 31:
        profile['calcrule_id'] = 27
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        loss = max(profile['payout_start'] - profile['deductible1'], 0)
        cond_loss = min(loss * profile['scale2'], profile['limit2'])
        profile['payout_start'] = (loss + cond_loss) * (1 + profile['scale1'])

    elif profile['calcrule_id'] == 32:
        profile['scale1'] += 1

    elif profile['calcrule_id'] == 37:
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        profile['scale1'] += 1

    elif profile['calcrule_id'] == 38:
        profile['trigger_start'] *= tiv
        if profile['trigger_end'] == 1:
            profile['trigger_end'] = np.inf
        else:
            profile['trigger_end'] *= tiv
        profile['scale1'] += 1

    else:
        prepare_profile_simple(profile, tiv)


@njit(cache=True)
def extract_financial_structure(allocation_rule, fm_programme, fm_policytc, fm_profile, stepped, fm_xref, items, coverages,
                                n_building, site_collapse_level=0, max_buildings=1, total_packed_buildings=0,
                                packed_node_slots=0):
    """Build the in-memory financial structure arrays from the raw fm input files.

    Args:
        allocation_rule (int): option to indicate how the losses are allocated to the output
        fm_programme (np.ndarray[fm_programme_dtype]): structure of the levels
        fm_policytc (np.ndarray[fm_policytc_dtype]): structure of the layers and policy_id to apply
        fm_profile (np.ndarray): definition of the policy_id, of fm_profile_dtype or fm_profile_step_dtype
        stepped (Optional[bool]): True when fm_profile holds step policies, None otherwise
        fm_xref (np.ndarray[fm_xref_dtype]): mapping between the output of the allocation and output item_id
        items (np.ndarray[items_dtype]): item_id and coverage_id mapping, empty when unavailable
        coverages (np.ndarray[oasis_float]): one building's tiv for each coverage, empty when
            unavailable
        n_building (np.ndarray[int32]): the signed per-coverage building count, all ones when
            there is no coverage_buildings file. Sizes the extras budget and scales the tiv of
            %TIV step policies to the buildings a node covers
        site_collapse_level (int): the last level whose aggregation key includes ``risk_id``.
            Building-packed items keep their buildings apart until this level has applied its
            terms per building, then collapse to the sample size. 0 means nothing to collapse.
        total_packed_buildings (int): sum of the per-item building counts over the items keeping
            their buildings separate; sizes the arena. 0 falls back to the node-count bound.
        packed_node_slots (int): packed slices the arena owes over the packable levels,
            counted per node at generation. 0 where generation did not record it, and the
            total-times-levels bound is used instead.
        max_buildings (int): largest number of buildings any one packed item carries, which sizes
            the computation arrays up to the collapse level. 1 when there are none.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            - compute_infos: array describing the steps of the computation to perform
            - nodes_array: array of the nodes of the financial structure
            - node_parents_array: array mapping each node to its parent nodes
            - node_profiles_array: array mapping each node to its profiles
            - output_array: array mapping each output to its node
            - fm_profile: the fm_profile array used by the computation

    Raises:
        KeyError: if a node at the output level has no output_id
    """
    ##### profile_id_to_profile_index ####
    # policies may have multiple step, create a mapping between profile_id and the start and end index in fm_profile file
    max_profile_id = np.max(fm_profile['profile_id'])
    # zeros, not empty: the pair is read for every fm_policytc row, and fm_policytc may name a
    # profile_id fm_profile never defines. (0, 0) reads back as an empty range, so no profile is
    # applied; uninitialised memory reads back as an arbitrary index into fm_profile.
    profile_id_to_profile_index = np.zeros(max_profile_id + 1, dtype=profile_index_dtype)
    # is_tiv_profile[profile_id] = 1 if profile requires TIV calculation
    is_tiv_profile = np.zeros(max_profile_id + 1, dtype=np.uint8)
    last_profile_id = -1  # 0 is a usable profile_id, so it cannot double as "nothing seen yet"
    for i in range(fm_profile.shape[0]):
        if fm_profile[i]['calcrule_id'] in need_tiv_policy:
            is_tiv_profile[fm_profile[i]['profile_id']] = 1
        profile_id_to_profile_index[fm_profile[i]['profile_id']]['i_end'] = i + 1
        if last_profile_id != fm_profile[i]['profile_id']:
            profile_id_to_profile_index[fm_profile[i]['profile_id']]['i_start'] = i
            last_profile_id = fm_profile[i]['profile_id']

    # in fm_programme check if multi-peril and get size of each levels
    max_level = np.max(fm_programme['level_id'])
    level_node_len = np.zeros(max_level + 1, dtype=oasis_int)
    multi_peril = False
    for i in range(fm_programme.shape[0]):
        programme = fm_programme[i]
        if programme['level_id'] == 1 and programme['from_agg_id'] != programme['to_agg_id']:
            multi_peril = True
        if level_node_len[programme['level_id'] - 1] < programme['from_agg_id']:
            level_node_len[programme['level_id'] - 1] = programme['from_agg_id']

        if level_node_len[programme['level_id']] < programme['to_agg_id']:
            level_node_len[programme['level_id']] = programme['to_agg_id']

    ##### fm_policytc (level_id agg_id layer_id => profile_id) #####
    # Pre-pass: Count TIV profile duplicates needed (first occurrence uses original, subsequent need copies)
    # tiv_first_seen[profile_id] = 1 after first occurrence
    tiv_first_seen = np.zeros(max_profile_id + 1, dtype=np.uint8)
    num_tiv_duplicates = 0
    for i in range(fm_policytc.shape[0]):
        policytc = fm_policytc[i]
        profile_id = nb_oasis_int(policytc['profile_id'])
        if is_tiv_profile[profile_id]:
            if tiv_first_seen[profile_id]:
                # Subsequent occurrence - needs duplicate profile entries
                i_start = profile_id_to_profile_index[profile_id]['i_start']
                i_end = profile_id_to_profile_index[profile_id]['i_end']
                num_tiv_duplicates += i_end - i_start
            else:
                tiv_first_seen[profile_id] = 1

    # Create expanded fm_profile with TIV duplicates pre-allocated
    original_fm_profile_len = fm_profile.shape[0]
    if num_tiv_duplicates > 0:
        new_fm_profile = np.empty(original_fm_profile_len + num_tiv_duplicates, dtype=fm_profile.dtype)
        new_fm_profile[:original_fm_profile_len] = fm_profile[:]
        fm_profile = new_fm_profile

    # fm_xref
    if multi_peril:  # if single peril we can skip item level computation (level 0)
        start_level = nb_oasis_int(0)
    else:
        start_level = nb_oasis_int(1)

    if start_level == max_level:  # there is only one level we can switch the computation as if it were a0
        allocation_rule = 0

    if allocation_rule == 0:
        out_level = nb_oasis_int(max_level)
    else:
        out_level = start_level

    # Compute node_level_start for array-based indexing
    # node_level_start[level] gives the starting index for nodes at that level
    node_level_start = np.zeros(level_node_len.shape[0] + 1, oasis_int)
    for i in range(start_level, level_node_len.shape[0]):
        node_level_start[i + 1] = node_level_start[i] + level_node_len[i]
    total_nodes = node_level_start[-1] + 1

    # Build profiles CSR directly from fm_policytc (no intermediate dict)
    # Pass 1: Count profiles per node
    profiles_count = np.zeros(total_nodes, dtype=oasis_int)
    for i in range(fm_policytc.shape[0]):
        policytc = fm_policytc[i]
        node_idx = node_level_start[policytc['level_id']] + policytc['agg_id']
        profiles_count[node_idx] += 1

    # Build profiles_indptr
    profiles_indptr = np.zeros(total_nodes + 1, dtype=oasis_int)
    for i in range(total_nodes):
        profiles_indptr[i + 1] = profiles_indptr[i] + profiles_count[i]

    # Allocate profiles_data with structured dtype (layer_id, i_start, i_end)
    profiles_data = np.empty(profiles_indptr[-1], dtype=profile_entry_dtype)

    # Pass 2: Fill profiles_data directly (handling TIV duplicates)
    profiles_cursor = np.zeros(total_nodes, dtype=oasis_int)
    tiv_first_seen[:] = 0  # Reset for second pass
    i_new_fm_profile = original_fm_profile_len

    for i in range(fm_policytc.shape[0]):
        policytc = fm_policytc[i]
        profile_id = nb_oasis_int(policytc['profile_id'])
        node_idx = node_level_start[policytc['level_id']] + policytc['agg_id']

        i_start = profile_id_to_profile_index[profile_id]['i_start']
        i_end = profile_id_to_profile_index[profile_id]['i_end']

        # Handle TIV profile duplication
        if is_tiv_profile[profile_id]:
            if tiv_first_seen[profile_id]:
                # Subsequent occurrence - create duplicate in expanded fm_profile
                old_i_start, old_i_end = i_start, i_end
                i_start = i_new_fm_profile
                for j in range(old_i_start, old_i_end):
                    fm_profile[i_new_fm_profile] = fm_profile[j]
                    i_new_fm_profile += 1
                i_end = i_new_fm_profile
            else:
                tiv_first_seen[profile_id] = 1

        # Fill CSR data
        pos = profiles_indptr[node_idx] + profiles_cursor[node_idx]
        profiles_data[pos]['layer_id'] = policytc['layer_id']
        profiles_data[pos]['i_start'] = i_start
        profiles_data[pos]['i_end'] = i_end
        profiles_cursor[node_idx] += 1

    # Sort profiles within each node by layer_id (in-place bubble sort)
    temp_profile = np.empty(1, dtype=profiles_data.dtype)
    for node_idx in range(total_nodes):
        start = profiles_indptr[node_idx]
        end = profiles_indptr[node_idx + 1]
        n = end - start
        if n > 1:
            # Bubble sort - simple and works well for small n
            for j in range(n):
                for k in range(start, end - 1 - j):
                    if profiles_data[k]['layer_id'] > profiles_data[k + 1]['layer_id']:
                        # Swap entries
                        temp_profile[0] = profiles_data[k]
                        profiles_data[k] = profiles_data[k + 1]
                        profiles_data[k + 1] = temp_profile[0]

    ##### xref #####
    # Create 2D array mapping (agg_id, layer_id) => output_id, keyed by the start_level nodes -- the
    # items -- whatever the rule: that is the only fm_xref generation writes. Under rule 0 the
    # output is a top-level node, labelled from its items (see the out_level nodes below).
    # output_id_arr[agg_id, layer_id] = output_id (0 = no output)
    max_agg_id_out = level_node_len[start_level]
    max_layer_id = np.max(fm_xref['layer_id']) if fm_xref.shape[0] > 0 else 1
    output_id_arr = np.zeros((max_agg_id_out + 1, max_layer_id + 1), dtype=oasis_int)

    output_len = 0
    for i in range(fm_xref.shape[0]):
        xref = fm_xref[i]
        if output_len < xref['output']:
            output_len = nb_oasis_int(xref['output'])
        if xref['agg_id'] > max_agg_id_out:
            raise ValueError("fm_xref names an agg_id beyond the items: it must list items and layers, whatever the "
                             "allocation rule")

        output_id_arr[xref['agg_id'], xref['layer_id']] = xref['output']

    ##### programme ####
    # node_layers will contain the number of layers for each node
    # Using array indexed by node_level_start[level] + agg_id (0 = not set)
    node_layers_arr = np.zeros(total_nodes, dtype=oasis_int)
    # node_cross_layers tracks cross-layer nodes (0 = false, 1 = true)
    node_cross_layers_arr = np.zeros(total_nodes, dtype=np.uint8)
    # layer_source tracks where each node gets its layer list from (index to source node)
    # If layer_source[idx] == idx, node uses its own profiles from programme_node_to_profiles
    # Otherwise, it inherits from layer_source[idx]
    layer_source = np.arange(total_nodes, dtype=oasis_int)  # default: each node is its own source

    # fill up node_layers with the number of policies for each node
    for programme in fm_programme:
        parent_level = nb_oasis_int(programme['level_id'])
        parent_agg = nb_oasis_int(programme['to_agg_id'])
        parent_idx = node_level_start[parent_level] + parent_agg
        if node_layers_arr[parent_idx] == 0:
            # Use CSR format: profiles_indptr[idx+1] - profiles_indptr[idx] = count
            node_layers_arr[parent_idx] = profiles_indptr[parent_idx + 1] - profiles_indptr[parent_idx]
            # layer_source[parent_idx] = parent_idx already (uses own profiles)

    # Build parent/child CSR arrays directly from fm_programme (no intermediate dicts)
    # This uses a two-pass approach: count first, then fill

    # Pass 1: Count children per parent and parents per child
    children_count = np.zeros(total_nodes, dtype=oasis_int)
    parents_count = np.zeros(total_nodes, dtype=oasis_int)
    parents_len = 0

    for i in range(fm_programme.shape[0]):
        programme = fm_programme[i]
        if programme['level_id'] > start_level:
            parent_idx = node_level_start[programme['level_id']] + programme['to_agg_id']

            if programme['from_agg_id'] > 0:
                child_idx = node_level_start[programme['level_id'] - 1] + programme['from_agg_id']
            else:
                child_idx = node_level_start[start_level] + (-programme['from_agg_id'])

            children_count[parent_idx] += 1
            parents_count[child_idx] += 1
            parents_len += 1

    # Build CSR indptr arrays
    children_indptr = np.zeros(total_nodes + 1, dtype=oasis_int)
    for i in range(total_nodes):
        children_indptr[i + 1] = children_indptr[i] + children_count[i]

    parents_indptr = np.zeros(total_nodes + 1, dtype=oasis_int)
    for i in range(total_nodes):
        parents_indptr[i + 1] = parents_indptr[i] + parents_count[i]

    # Allocate CSR data arrays
    children_data = np.empty(children_indptr[-1], dtype=oasis_int)
    parents_data = np.empty(parents_indptr[-1], dtype=oasis_int)

    # Pass 2: Fill CSR data arrays (iterate level by level like original to preserve order)
    children_cursor = np.zeros(total_nodes, dtype=oasis_int)
    parents_cursor = np.zeros(total_nodes, dtype=oasis_int)

    # Iterate from max_level down to start_level to match original parent ordering
    for level in range(max_level, start_level, -1):
        for i in range(fm_programme.shape[0]):
            programme = fm_programme[i]
            if programme['level_id'] == level:
                parent_idx = node_level_start[programme['level_id']] + programme['to_agg_id']

                if programme['from_agg_id'] > 0:
                    child_idx = node_level_start[programme['level_id'] - 1] + programme['from_agg_id']
                else:
                    child_idx = node_level_start[start_level] + (-programme['from_agg_id'])

                # Add child to parent's children list
                c_pos = children_indptr[parent_idx] + children_cursor[parent_idx]
                children_data[c_pos] = child_idx
                children_cursor[parent_idx] += 1

                # Add parent to child's parents list (insert at front for correct order)
                # We fill from the end to maintain insertion order (like insert(0, parent))
                p_start = parents_indptr[child_idx]
                p_end = parents_indptr[child_idx + 1]
                p_pos = p_end - 1 - parents_cursor[child_idx]
                parents_data[p_pos] = parent_idx
                parents_cursor[child_idx] += 1

    # Now process layer propagation and cross-layer detection using CSR
    # Go through each level from top to bottom
    for level in range(max_level, start_level, -1):
        for i in range(fm_programme.shape[0]):
            programme = fm_programme[i]
            if programme['level_id'] == level:
                parent_idx = node_level_start[programme['level_id']] + programme['to_agg_id']

                if programme['from_agg_id'] > 0:
                    child_idx = node_level_start[programme['level_id'] - 1] + programme['from_agg_id']
                else:
                    child_idx = node_level_start[start_level] + (-programme['from_agg_id'])

                if node_layers_arr[child_idx] == 0 or node_layers_arr[child_idx] <= node_layers_arr[parent_idx]:
                    node_layers_arr[child_idx] = node_layers_arr[parent_idx]
                    # Child inherits layer source from parent (follow chain if parent also inherits)
                    layer_source[child_idx] = layer_source[parent_idx]
                elif node_layers_arr[child_idx] > node_layers_arr[parent_idx]:  # cross layer node
                    # Use CSR-based get_all_parent_csr instead of dict-based get_all_parent
                    start_nodes = np.array([parent_idx], dtype=oasis_int)
                    grand_parents_arr, grand_parents_len = get_all_parent_csr(
                        start_nodes, 1, parents_indptr, parents_data,
                        max_level, node_level_start, total_nodes)
                    for gp_i in range(grand_parents_len):
                        gp_idx = grand_parents_arr[gp_i]
                        if node_layers_arr[gp_idx] < node_layers_arr[child_idx]:
                            node_cross_layers_arr[gp_idx] = nb_oasis_int(1)
                            node_layers_arr[parent_idx] = node_layers_arr[child_idx]

    # The items a root_start link (negative from_agg_id) takes straight to a higher level get their
    # layers from the levels below it, which the loop above reads after that link. Only the account
    # level sits above the layers, and it is the last one, so its node is the cross layer node.
    for i in range(fm_programme.shape[0]):
        programme = fm_programme[i]
        if programme['from_agg_id'] < 0 and programme['level_id'] == max_level:
            parent_idx = node_level_start[max_level] + programme['to_agg_id']
            item_idx = node_level_start[start_level] + (-programme['from_agg_id'])
            if node_layers_arr[item_idx] > node_layers_arr[parent_idx]:
                node_cross_layers_arr[parent_idx] = nb_oasis_int(1)
                node_layers_arr[parent_idx] = node_layers_arr[item_idx]

    # compute number of steps (steps), max size of node to compute (compute_len)
    # Note: node_level_start was computed earlier for array-based indexing
    steps = max_level + (1 - start_level)
    compute_len = node_level_start[-1] + steps + level_node_len[-1] + 1

    # Compute output_array_size using array-based iteration
    output_array_size = 0
    for agg_id in range(1, level_node_len[out_level] + 1):
        node_idx = node_level_start[out_level] + agg_id
        output_array_size += node_layers_arr[node_idx]

    nodes_array = np.empty(node_level_start[-1] + 1, dtype=nodes_array_dtype)
    node_parents_array = np.empty(parents_len, dtype=oasis_int)
    node_profiles_array = np.zeros(fm_policytc.shape[0] + 1, dtype=profile_index_dtype)
    output_array = np.zeros(output_array_size, dtype=oasis_int)

    node_i = 1
    children_i = 1
    parents_i = 0
    profile_i = 1
    loss_i = 0
    extra_i = 0
    output_i = 0

    # Per-node building count, for the extras arena's packed budget below.
    #
    # 0 means "not a packable node"; a packable one holds its own count, which is at least 1. A
    # packable node with a single building still owes a slice, because the collapse appends its
    # collapsed copy rather than shrinking in place -- so the distinction between 0 and 1 here is
    # load-bearing and the array cannot be initialised to ones.
    #
    # Only filled up to the collapse level: nothing above it carries a building dimension. Below
    # it a node's buildings are the union of its children's, and children of one node share a
    # location, so the max over children is the count itself rather than a bound.
    #
    # Skipped unless some calcrule actually needs extras -- it is a minority of books, and the
    # whole budget is zero without one. Skipped too when items or coverages are unavailable (a
    # hand-built structure, most fm unit tests), where the portfolio-wide bound stands in.
    any_extras_rule = False
    for profile_i_scan in range(fm_profile.shape[0]):
        if fm_profile[profile_i_scan]['calcrule_id'] in need_extras:
            any_extras_rule = True
            break
    have_building_counts = (any_extras_rule
                            and max_buildings > 1
                            and site_collapse_level >= max(1, start_level)
                            and items.shape[0] > 0
                            and n_building.shape[0] > 0)
    node_buildings = np.zeros(total_nodes if have_building_counts else 1, dtype=building_count_dtype)
    packed_extra_slots = 0
    if have_building_counts:
        # A pass of its own rather than a line in the node loop below: the extras closure reaches
        # nodes at the level it is currently on, including ones that loop has not visited yet, and
        # a count of 0 read for one of those would under-reserve the arena -- which numba does not
        # bounds-check, so it would corrupt rather than raise.
        for level in range(start_level, site_collapse_level + 1):
            for agg_id in range(1, level_node_len[level] + 1):
                node_idx = node_level_start[level] + agg_id
                if level == start_level:
                    # the item nodes: agg_id is the item_id, and the count rides on its coverage
                    node_buildings[node_idx] = abs(n_building[items[agg_id - 1]['coverage_id'] - 1])
                else:
                    buildings = 1
                    for ci in range(children_indptr[node_idx], children_indptr[node_idx + 1]):
                        child_buildings = node_buildings[children_data[ci]]
                        if child_buildings > buildings:
                            buildings = child_buildings
                    node_buildings[node_idx] = buildings

    single_item = np.empty(1, dtype=oasis_int)
    for level in range(start_level, max_level + 1):
        for agg_id in range(1, level_node_len[level] + 1):
            node = nodes_array[node_i]
            node['node_id'] = node_i
            node_i += 1
            node['level_id'] = level
            node['agg_id'] = agg_id

            # layers
            node_idx = node_level_start[level] + agg_id
            node['layer_len'] = node_layers_arr[node_idx]
            node['cross_layer_profile'] = 0  # set default to 0 change if it is a cross_layer_profile after
            node['loss'], loss_i = loss_i, loss_i + node['layer_len']
            if level == start_level:
                node['net_loss'], loss_i = loss_i, loss_i + 1

            # Safe to set here rather than up front: the extras closure below only ever reaches
            # this node and its descendants, all of which the loop has already written. That is
            # check_one_parent_per_level's invariant -- a second parent at this level would put
            # an unwritten node in reach, and the closure would read np.empty garbage.
            node['extra'] = null_index
            node['is_reallocating'] = 0

            # children - use CSR format
            num_children = children_indptr[node_idx + 1] - children_indptr[node_idx]
            if num_children > 0:
                node['children'], children_i = children_i, children_i + 1 + num_children
            else:
                node['children'] = 0

            # parent - use CSR format
            p_start = parents_indptr[node_idx]
            p_end = parents_indptr[node_idx + 1]
            num_parents = p_end - p_start
            if num_parents > 0:
                node['parent_len'] = num_parents
                node['parent'] = parents_i
                for pi in range(p_start, p_end):
                    node_parents_array[parents_i], parents_i = parents_data[pi], nb_oasis_int(parents_i + 1)
            else:
                node['parent_len'] = 0

            # profiles - use CSR format
            prof_start = profiles_indptr[node_idx]
            prof_end = profiles_indptr[node_idx + 1]
            num_profiles = prof_end - prof_start
            if num_profiles > 0:
                if node_cross_layers_arr[node_idx]:
                    node['profile_len'] = node['layer_len']
                    node['cross_layer_profile'] = 1
                else:
                    node['profile_len'] = num_profiles
                node['profiles'] = profile_i

                # Iterate through profiles from CSR (already sorted by layer_id)
                for prof_idx in range(prof_start, prof_end):
                    layer_id = profiles_data[prof_idx]['layer_id']
                    i_start = profiles_data[prof_idx]['i_start']
                    i_end = profiles_data[prof_idx]['i_end']

                    node_profile, profile_i = node_profiles_array[profile_i], profile_i + 1
                    node_profile['i_start'] = i_start
                    node_profile['i_end'] = i_end

                    # if use TIV we compute it and precompute % TIV values
                    for profile_index in range(i_start, i_end):
                        if fm_profile[profile_index]['calcrule_id'] in need_tiv_policy:
                            all_children_arr, all_children_len = get_all_children_csr(
                                node_idx, children_indptr, children_data, True, total_nodes)
                            tiv = get_tiv_csr(all_children_arr, all_children_len, items, coverages, n_building,
                                              node_level_start, start_level, level <= site_collapse_level)
                            break
                    else:
                        tiv = 0

                    for profile_index in range(i_start, i_end):
                        profile = fm_profile[profile_index]
                        if stepped is None:
                            prepare_profile_simple(profile, tiv)
                        else:
                            prepare_profile_stepped(profile, tiv)
                        if does_nothing(profile):
                            # only non step policy can "does_nothing" so this is safe
                            node_profile['i_end'] = node_profile['i_start']

                    # check if we need to compute extras (min and max ded policies)
                    for profile_index in range(i_start, i_end):
                        if fm_profile[profile_index]['calcrule_id'] in need_extras:
                            node['is_reallocating'] = allocation_rule == 2 and fm_profile[profile_index]['calcrule_id'] != 27

                            items_child_arr, items_child_len = get_all_children_csr(
                                node_idx, children_indptr, children_data, True, total_nodes)
                            all_parent_arr, all_parent_len = get_all_parent_csr(
                                items_child_arr, items_child_len, parents_indptr, parents_data,
                                level, node_level_start, total_nodes)

                            for pi in range(all_parent_len):
                                parent_node_idx = all_parent_arr[pi]
                                all_children_arr, all_children_len = get_all_children_csr(
                                    parent_node_idx, children_indptr, children_data, False, total_nodes)
                                for ci in range(all_children_len):
                                    child_node_idx = all_children_arr[ci]
                                    child = nodes_array[child_node_idx]
                                    if child['extra'] == null_index:
                                        child['extra'], extra_i = extra_i, extra_i + node['layer_len']
                                        # a packable child owes one packed slice per building per
                                        # slot; node['layer_len'] is the slot count just reserved.
                                        # Guarded: without the counts node_buildings is a length-1
                                        # placeholder, and child_node_idx would read off the end --
                                        # which numba does not bounds-check by default.
                                        if have_building_counts:
                                            packed_extra_slots += (int(node_buildings[child_node_idx])
                                                                   * node['layer_len'])

                            break

            else:  # item level has no profile
                node['profile_len'] = 1
                node['profiles'] = 0

            if level == out_level:
                # The items whose fm_xref entries label this node. Under rule 0 it is a top-level
                # node, and each of its layers takes the output_id of an item that carries that
                # layer: they all share the node's account and policy, so only a per-location
                # breakdown is lost, and rule 0 computes none. node_level_start[start_level] is 0,
                # so an item's node index is its agg_id.
                if level == start_level:
                    xref_items, xref_items_len = single_item, 1
                    single_item[0] = node_idx
                else:
                    xref_items, xref_items_len = get_all_children_csr(
                        node_idx, children_indptr, children_data, True, total_nodes)

                # Check if any layer for this agg_id has an output_id
                has_output = False
                for layer_idx in range(output_id_arr.shape[1]):
                    if output_id_of(output_id_arr, xref_items, xref_items_len, layer_idx) != 0:
                        has_output = True
                        break
                if has_output:
                    node['output_ids'], output_i = output_i, output_i + node['layer_len']
                    # Get the source node for layers (could be this node or an ancestor). Taken
                    # from an item: a top-level node can be a cross-layer node, whose one profile
                    # spans layers that only the levels below list.
                    source_idx = layer_source[xref_items[0]]
                    # Use CSR format directly with source_idx
                    src_prof_start = profiles_indptr[source_idx]
                    src_prof_end = profiles_indptr[source_idx + 1]
                    for i in range(src_prof_end - src_prof_start):
                        layer_id = profiles_data[src_prof_start + i]['layer_id']
                        output_array[node['output_ids'] + i] = output_id_of(output_id_arr, xref_items, xref_items_len, layer_id)
                else:
                    raise KeyError("Some output nodes are missing output_ids")

    compute_infos = np.empty(1, dtype=compute_info_dtype)
    compute_info = compute_infos[0]
    compute_info['allocation_rule'] = allocation_rule
    compute_info['max_level'] = max_level
    # The highest level that writes its result back into the items. Rule 2 does at every level.
    # Rules 0 and 1 do not, which holds only while nothing reads an item before the top: a
    # root_start link (negative from_agg_id) does, making the item a child of a node above its own
    # chain. From there the item carries the loss of every level below that node, so those levels
    # write back as under rule 2 -- every one of them, since back_alloc scales the children
    # relative to the node's input and so needs them to sum to it. -1 when no level does.
    root_start_level = 0
    for i in range(fm_programme.shape[0]):
        if fm_programme[i]['from_agg_id'] < 0 and fm_programme[i]['level_id'] > root_start_level:
            root_start_level = fm_programme[i]['level_id']
    compute_info['back_alloc_level'] = max_level if allocation_rule == 2 else root_start_level - 1
    compute_info['node_len'] = node_i
    compute_info['children_len'] = children_i
    compute_info['parents_len'] = parents_i
    compute_info['profile_len'] = profile_i
    compute_info['loss_len'] = loss_i
    compute_info['extra_len'] = extra_i
    compute_info['compute_len'] = compute_len
    compute_info['start_level'] = start_level
    compute_info['items_len'] = level_node_len[0]
    compute_info['output_len'] = output_len
    compute_info['stepped'] = stepped is not None
    compute_info['max_layer'] = max(nodes_array['layer_len'][1:])
    compute_info['site_collapse_level'] = site_collapse_level
    compute_info['max_buildings'] = max_buildings
    # Nodes at or below the collapse level carry a building dimension; everything above sees the
    # collapsed loss. The item nodes sit at start_level, which is 1 for a single-peril structure,
    # and 0 is the "no risk-keyed level" marker -- hence max(1, start_level). Below that, nothing
    # would ever collapse the buildings, so the reader sums them away (collapse_on_read) instead.
    # Count from index 1: nodes_array is np.empty and node 0 is a never-written sentinel.
    compute_info['packable_node_len'] = (
        int(np.count_nonzero(nodes_array[1:node_i]['level_id'] <= site_collapse_level))
        if max_buildings > 1 and site_collapse_level >= max(1, start_level) else 0
    )
    # How many packed slices the arena owes. Generation counts them per node, where it has the
    # building count on each; what follows is the bound used when it did not record them, which
    # charges every packable level the portfolio's whole building total.
    #
    # Budgeting every packable node at max_buildings charges each of them for the largest location
    # in the portfolio: on a 5.7M-building book, 241 TB against the 5 GB the data needs.
    #
    # One factor of (site_collapse_level + 1) covers the packable LEVELS -- the item nodes plus
    # each level up to the collapse. It is an upper bound rather than an exact count, and safely
    # so: aggregation can only merge building sets, never grow them, since a node's buildings are
    # the union of its children's and children of one node share a location. Exact per-node counts
    # would need the building count on each node, which the fm structure does not carry.
    #
    if compute_info['packable_node_len'] == 0:
        compute_info['packable_building_slots'] = 0
        compute_info['packable_layer_slots'] = 0
        compute_info['packable_extra_slots'] = 0
    else:
        # Generation counts the slices per node, but only over the levels IT builds, which start at
        # 1. fm's item nodes sit at start_level, and that is 0 for a multi-peril structure -- real
        # nodes, which the reader fills with packed sidx and the collapse then copies. They are
        # counted in packable_node_len and covered by the fallback's (site_collapse_level + 1), so
        # the exact count was the one place the item level went missing: a 4-item 10-building
        # multi-peril set reserved 10 slices against the 50 it writes, and ran off the end of
        # sidx_val. Their requirement is exactly total_packed_buildings -- the sum of the
        # per-item counts over the items keeping their buildings separate.
        #
        # Corrected here rather than in generation so that oasis files already written with the
        # short value stay usable.
        packed_slots = packed_node_slots + (total_packed_buildings if start_level == 0 else 0)
        # Comfortably inside int32: it is a building count times the packable level count, so
        # 11.5M on a 5.7M-building book. The slot arithmetic that uses it is done in Python ints.
        compute_info['packable_building_slots'] = (
            packed_slots if packed_node_slots else total_packed_buildings * (site_collapse_level + 1))

        # The loss and extras arenas need one packed slice per LAYER, where the sidx arena needs
        # only one per node. Charging every packed slice the portfolio's deepest layering bills a
        # book that is 99% single-layer for the 2 layers its rare multi-layer nodes carry. Sum the
        # deepest layering of each packable level instead: the nodes of one level partition the
        # buildings, so sum(B_node * layers) over a level cannot exceed total_packed_buildings
        # times that level's maximum, which keeps this an upper bound and never under-reserves --
        # under-reserving is a write past the end of a numba array, which corrupts rather than
        # raises. Exact per-node weighting would need the building count on each node, which the
        # fm structure does not carry.
        layer_slots = 0
        for level in range(0, site_collapse_level + 1):
            at_level = nodes_array[1:node_i][nodes_array[1:node_i]['level_id'] == level]
            if at_level.shape[0] == 0:
                continue        # a level with no nodes owes nothing, whatever the bound says
            level_max_layer = max(1, int(at_level['layer_len'].max()))
            # The slices of one level, times its deepest layering. Where generation counted the
            # slices exactly, that count is for ALL packable levels together, so charging it per
            # level would multiply it back up -- take the portfolio's deepest layering once.
            if packed_node_slots:
                layer_slots = max(layer_slots, packed_slots * level_max_layer)
            else:
                layer_slots += total_packed_buildings * level_max_layer
        compute_info['packable_layer_slots'] = layer_slots

        # The extras arena owes packed slices only where a PACKABLE node carries extras, which is
        # a calcrule question and usually answered no: the need_extras rules are a minority, and a
        # site level that uses none leaves the extras arena with nothing packed to hold. Without
        # this it is charged the same packed allowance as the loss arena, which covers every
        # packable node -- and extras are 3 floats a slot against the loss arena's 1, so it is the
        # largest array in the module on a book that does not need it at all.
        #
        # Where the per-node building counts were available, the budget is the exact sum over the
        # nodes that were actually marked, so a book where one location in a thousand carries a
        # min/max deductible pays for that one rather than for every packable node. Otherwise it
        # falls back to the loss arena's allowance, which covers them all.
        if have_building_counts:
            compute_info['packable_extra_slots'] = packed_extra_slots
        else:
            packable = nodes_array[1:node_i]['level_id'] <= site_collapse_level
            has_extra = nodes_array[1:node_i]['extra'] != null_index
            compute_info['packable_extra_slots'] = (
                layer_slots if np.count_nonzero(packable & has_extra) else 0
            )

    return compute_infos, nodes_array, node_parents_array, node_profiles_array, output_array, fm_profile


def check_collapse_is_reachable(fm_programme, site_collapse_level, max_buildings):
    """Every packed node must pass through the collapse level on its way up.

    A node reaching a level above the collapse without having been collapsed would carry packed
    sample indices into a computation that reads them as ordinary ones -- a wrong loss, not a
    failure. fm used to guard that per value; it is a property of the programme, so check it once
    here instead.

    Args:
        fm_programme (numpy.ndarray): the fm_programme records, from_agg_id to to_agg_id per level.
        site_collapse_level (int): the last level whose aggregation key includes ``risk_id``.
        max_buildings (int): largest number of buildings any one packed item carries.

    Raises:
        OasisException: if an edge would deliver a packed child above the collapse level.
    """
    if max_buildings <= 1 or site_collapse_level <= 0:
        return
    parent_level = fm_programme['level_id'].astype(np.int64)
    # a negative from_agg_id links the item itself, which is a base child of its own site node
    child_level = np.where(fm_programme['from_agg_id'] > 0, parent_level - 1, site_collapse_level)
    bad = (child_level < site_collapse_level) & (site_collapse_level < parent_level)
    if bad.any():
        levels = sorted(set(zip(child_level[bad].tolist(), parent_level[bad].tolist())))
        raise OasisException(
            f"fm_programme links a level below the building-collapse level ({site_collapse_level}) "
            f"straight to one above it: {levels}. Those nodes would reach the levels above still "
            f"carrying packed sample indices, which read as ordinary ones and give wrong losses."
        )


def check_one_parent_per_level(fm_programme):
    """No node may feed two nodes at the SAME level.

    This is not a tree constraint, and the structure is not a tree: it is a forest, and a node
    may legitimately have several parents as long as they sit at different levels. ``root_start``
    produces exactly that -- an item feeds the level above it in the ordinary way AND is linked
    straight into a higher level by a negative from_agg_id -- and it is common: 123 of the 614
    nodes in ``insurance_policy_coverage`` have two parents, at levels (2, 3) or (2, 6). What may
    not happen is two parents at ONE level, because the nodes of a level partition their children.

    Generation never emits it: ``need_root_start`` in il_inputs detects a level whose aggregation
    key is finer than the one below -- the only way a node could feed two nodes at one level --
    and rewires the affected nodes to take their items directly. The negative form is one item,
    which has one agg_id per level, so it cannot split either.

    The extraction below relies on that. It walks the nodes in index order and, for a node
    carrying a min/max deductible, marks every node sharing an item with it. With one parent per
    level those are the node itself and its descendants, all already written. A second parent at
    the same level would put a node the loop has NOT reached into that set, and what happens to
    it then depends on the agg_id ordering. Rejecting the shape is cheaper and more honest than
    making the extraction order-independent for a case nothing can generate.

    Args:
        fm_programme (numpy.ndarray): the fm_programme records, from_agg_id to to_agg_id per level.

    Raises:
        OasisException: if any child feeds more than one node at a single level.
    """
    order = np.lexsort((fm_programme['to_agg_id'], fm_programme['from_agg_id'],
                        fm_programme['level_id']))
    level = fm_programme['level_id'][order]
    child = fm_programme['from_agg_id'][order]
    parent = fm_programme['to_agg_id'][order]
    # sorted, so a child with two parents at one level puts them in adjacent rows
    bad = (level[1:] == level[:-1]) & (child[1:] == child[:-1]) & (parent[1:] != parent[:-1])
    if bad.any():
        offenders = sorted(set(zip(level[1:][bad].tolist(), child[1:][bad].tolist())))[:5]
        raise OasisException(
            f"fm_programme has a node feeding more than one node at the same level, at "
            f"(level_id, from_agg_id) {offenders}. A node may have several parents -- root_start "
            f"links an item straight into a higher level while it also feeds the level above it "
            f"-- but at most one per level, since the nodes of a level partition their children. "
            f"Regenerate the oasis files."
        )


def create_financial_structure(allocation_rule, static_path):
    """Compute the financial structure and save it as .npy files in ``static_path``.

    The extracted structure (``compute_info``, ``nodes_array``, ``node_parents_array``,
    ``node_profiles_array``, ``output_array`` and ``fm_profile``) is written to ``static_path``;
    nothing is returned.

    Args:
        allocation_rule (int): back-allocation rule
        static_path (str): path to the static files

    Raises:
        ValueError: if allocation_rule is not one of the allowed allocation rules
    """
    if allocation_rule not in allowed_allocation_rule:
        raise ValueError(f"allocation_rule must be in {allowed_allocation_rule}, found {allocation_rule}")
    if allocation_rule == 3:
        allocation_rule = 2

    (fm_programme, fm_policytc, fm_profile, stepped, fm_xref, items, coverages, n_building,
     site_collapse_level, max_buildings, total_packed_buildings,
     packed_node_slots) = load_static(static_path)
    check_collapse_is_reachable(fm_programme, site_collapse_level, max_buildings)
    check_one_parent_per_level(fm_programme)
    financial_structure = extract_financial_structure(allocation_rule, fm_programme, fm_policytc, fm_profile,
                                                      stepped, fm_xref, items, coverages, n_building,
                                                      site_collapse_level, max_buildings,
                                                      total_packed_buildings, packed_node_slots)
    compute_info, nodes_array, node_parents_array, node_profiles_array, output_array, fm_profile = financial_structure
    logger.info(f'nodes_array has {len(nodes_array)} elements')
    logger.info(f'compute_info : {dict(zip(compute_info.dtype.names, compute_info[0]))}')

    np.save(os.path.join(static_path, f'compute_info_{allocation_rule}'), compute_info)
    np.save(os.path.join(static_path, f'nodes_array_{allocation_rule}'), nodes_array)
    np.save(os.path.join(static_path, f'node_parents_array_{allocation_rule}'), node_parents_array)
    np.save(os.path.join(static_path, f'node_profiles_array_{allocation_rule}'), node_profiles_array)
    np.save(os.path.join(static_path, f'output_array_{allocation_rule}'), output_array)
    np.save(os.path.join(static_path, 'fm_profile'), fm_profile)


def load_financial_structure(allocation_rule, static_path):
    compute_info = np.load(os.path.join(static_path, f'compute_info_{allocation_rule}.npy'), mmap_mode='r')
    nodes_array = np.load(os.path.join(static_path, f'nodes_array_{allocation_rule}.npy'), mmap_mode='r')
    node_parents_array = np.load(os.path.join(static_path, f'node_parents_array_{allocation_rule}.npy'), mmap_mode='r')
    node_profiles_array = np.load(os.path.join(static_path, f'node_profiles_array_{allocation_rule}.npy'), mmap_mode='r')
    output_array = np.load(os.path.join(static_path, f'output_array_{allocation_rule}.npy'), mmap_mode='r')
    fm_profile = np.load(os.path.join(static_path, 'fm_profile.npy'), mmap_mode='r')

    return compute_info, nodes_array, node_parents_array, node_profiles_array, output_array, fm_profile
