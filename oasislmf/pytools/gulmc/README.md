# GULMC — Ground-Up Loss Monte Carlo

## Overview

GULMC computes ground-up losses (GUL) for catastrophe risk models using full Monte Carlo
sampling. It processes events one at a time from a binary input stream: for each event, it
retrieves the hazard footprint, maps items to coverages, generates random numbers, computes
vulnerability CDFs, samples losses, and writes binary output.

All performance-critical code paths use Numba JIT compilation (`@nb.njit`).

## Module Structure

```
gulmc/
├── cli.py          # CLI entry point and argument parsing
├── common.py       # Numba-compatible data type definitions and constants
├── items.py        # item_map, mixed cdf groups and placements (blended areaperils)
├── aggregate.py    # Aggregate vulnerability definitions and weight processing
├── structure.py    # build_structures / create_gulmc_structure / load_gulmc_structure (input/gulmc_structure)
├── manager.py      # Main orchestration: run(), event loop, and all Numba-compiled functions
├── diagrams/       # Graphviz sources (.dot) and renders (.svg) of the figures below
└── README.md       # This file
```

Shared modules in `gul/`:
```
gul/
├── random.py       # Random number generation (Mersenne Twister, Latin Hypercube, Latin Hypercube on Philox)
├── core.py         # get_gul(), compute_mean_loss(), apply_alloc_rule(), split_tiv_*(), Hermite terms, loss_correlation()
├── manager.py      # add_run(), cap_sample_runs(), write_item(), adjust_byte_mv_size()
└── structure.py    # coverage_building_counts()
```

and `common/damage_cdf.py` (damage cdf table and mixing, shared with getmodel).

## Data Flow

```
                       ┌──────────────────────────────────────────────────────┐
                       │                     run() setup                      │
                       │                                                      │
                       │  Load input/gulmc_structure (memory-mapped) if built,│
                       │  else build_structures(): items, coverages, item_map,│
                       │  mixed cdf groups, vuln_cdf, placements              │
                       │  Pre-allocate: seeds, cdf cache, buffers             │
                       └───────────────────────┬──────────────────────────────┘
                                               │
                     ┌─────────────────────────▼─────────────────────────────┐
                     │              Event Loop (per event)                    │
                     │                                                       │
                     │  1. Read event_id from input stream                   │
                     │  2. get_event() → event_footprint                     │
                     │  3. process_areaperils_in_footprint()                 │
                     │     → areaperil_ids, haz_arr_i mapping, haz_pdf       │
                     │  4. reconstruct_coverages()                           │
                     │     → items_event_data, seeds                         │
                     │  5. 2 sample draws + 2 correlation draws              │
                     │  6. Expire the cdf cache (advance its counter)        │
                     │  7. compute_event_losses() per batch / window of      │
                     │     sparse samples, and per output buffer flush       │
                     │  8. Write output buffer to stream                     │
                     └───────────────────────────────────────────────────────┘
```

## Key Data Structures

### Items Table (`items`)

Structured numpy array built during setup by merging `items.bin` with `correlations.bin`, plus
`packed_buildings` read off `coverage_buildings` via each item's `coverage_id` (all ones when
that file is absent).
Extended with sequential index fields for O(1) lookups:

| Field | Type | Description |
|---|---|---|
| `item_id` | int32 | Unique item identifier |
| `coverage_id` | int32 | Coverage this item belongs to |
| `areaperil_id` | areaperil_int | Area-peril identifier (may be uint64) |
| `vulnerability_id` | int32 | Vulnerability function id |
| `group_id` | int32 | Group for damage random seed generation |
| `hazard_group_id` | int32 | Group for hazard random seed generation |
| `group_seq_id` | int32 | Sequential index for group_id (O6) |
| `hazard_group_seq_id` | int32 | Sequential index for hazard_group_id (O6) |
| `peril_correlation_group` | int32 | Peril correlation group |
| `damage_correlation_value` | float | Damage correlation strength |
| `hazard_correlation_value` | float | Hazard correlation strength |
| `source_item_id` | int32 | Coverage dependency: the item whose sampled damage drives this one; 0 if independent |
| `packed_buildings` | int32 | **Signed.** Magnitude is how many buildings this item carries; a negative sign means they must reach the financial module as separate blocks. 1 is the unpacked case. Read off the item's coverage, not stored per item. See [Building packing](#building-packing) |
| `vulnerability_idx` | int32 | Dense vulnerability index |
| `blended_areaperil_idx` | int32 | Dense blended areaperil index (see [Item areaperils](#item-areaperils)) |
| `intensity_adjustment` / `return_period` / `peril_id` | | Dynamic footprint only: read from the dynamic footprint inputs |

### Per-Event Item Data (`items_event_data`)

Structured array of type `items_MC_data_type`, populated per event by `reconstruct_coverages`:

| Field | Type | Description |
|---|---|---|
| `item_id` | int32 | Item identifier |
| `item_idx` | int32 | Index into the items table |
| `rng_index` | int32 | Index into vuln_seeds / vuln_rndms_base |
| `hazard_rng_index` | int32 | Index into haz_seeds / haz_rndms_base |
| `intensity_adjustment` | int32 | Dynamic footprint intensity adjustment |
| `return_period` | int32 | Dynamic footprint return period |
| `source_item_j` | int32 | Coverage dependency: the source item's position within its coverage; < 0 if independent |
| `packed_buildings` | int32 | The signed building count, carried through from the items table |
| `damage_correlation_value` | float | The damage correlation actually applied: 0 when correlation is off |
| `listed` | int32 | Its row in the event's `listed_items` when only its live samples are computed (see [Item areaperils](#item-areaperils)); -1 otherwise. The row holds its run (`sample_start` / `sample_end`) |

The hazard row and the event's return period are not here: they belong to the
item's areaperil, of which an item can have several. See [Item areaperils](#item-areaperils).

### Item areaperils

For what blended areaperils do and the model data they need, see the user-facing page
`docs/source/explanation/blended-areaperils.md`. This section covers how gulmc implements them.

An item's `areaperil_id` names a **blended areaperil**: weighted placements, each read through
one footprint areaperil. Ids listed in the model's `blended_areaperil_id` table (see
`pytools/common/blended_areaperil.py`) take their placements from it. Every other id is a base
areaperil, the size-1 case: one placement of weight 1, read through the id itself. The item reads
each distinct non-zero footprint areaperil of its blended areaperil, in order of first placement;
the j-th is its areaperil_j. A blended areaperil whose placements are all `areaperil_id = 0` has
none, and its items never produce a loss.

An item's effective damage cdf depends only on its blended areaperil, its vulnerability and, under
a dynamic footprint, its intensity adjustment and, for a blended areaperil, its protection. Items
agreeing on those form a **mixed cdf group** (`build_item_mixed_cdf_groups`), and the
per-areaperil structures are kept per group: one **group areaperil** per areaperil of the group's
blended areaperil, `mixed_cdf_group_areaperil_ja_offsets[item_mixed_cdf_groups[item_idx]] + j` for
an item's j-th. A blended areaperil of K cells read by L items of one vulnerability therefore costs
K entries, not K * L, both in the structure and in the per-event walk of `reconstruct_coverages`.

The group areaperils number the groups times their blended areaperils' distinct areaperils, which a
portfolio of many groups on large blended areaperils can take past 2^31. Positions among them are
`group_areaperil_int` (`gulmc/common.py`): int32 unless the environment variable
`OASIS_GROUP_AREAPERIL_INDEX_TYPE=i8` is set when the structures are built, which costs 4 more bytes per group
areaperil in two structure arrays and in one array of each gulmc process. Without it, a build past
2^31 stops with an error naming the variable. gulmc reads the positions at the width the structures
were built with.

An areaperil read directly is a **direct group** (`mixed_cdf_group_is_direct`): one areaperil of
probability 1, whose cdf is the areaperil's own. Protection does not change that cdf, only whether
an item counts it, so it is not in a direct group's key. Without blending every group is a direct
group, one per (areaperil, vulnerability[, intensity adjustment]).

Groups exist only for items. An areaperil's own cdf under a vulnerability and intensity adjustment,
a **cell**, is what a direct group reads and what a blended group mixes; the group areaperils of one
cell are found through the item map, whose entries for an areaperil each record the first entry of
their cell (`item_map_ja_cell_leads`). `reconstruct_coverages` numbers the event's cells as it meets
them, so a cell's cdf is computed once per event however many groups read it, and its state is sized
on the event's cells, not on every cell the portfolio could read.

Placement is drawn once per run, when the structure is built: one Latin Hypercube block of S
uniforms per (location, building), keyed on the location's OED identifiers and not on the event, so
a building stands in the same place in every event of a sample. One placement per (location,
building, sample), shared by all the location's items, which is why every blended areaperil of a
location must name the same placement scheme (checked when the structure is built). Each item maps
a placement to its own areaperil_j through `blended_areaperil_placement_ja_areaperil_j` (-1 when no
areaperil covers it). Float weights falling short of 1 get one more placement, covered by no
areaperil, so a shortfall is drawn even when a scheme has a single real placement; a sample drawn
there stands nowhere. An item whose blended areaperil has one placement of weight 1, which is every
item of a portfolio without blending, never looks one up and reads j = 0, so these arrays are empty
there.

The placements are kept inverted, as the samples standing on each one, because that is what the
event loop asks: which samples are on the event's live areaperils. Per location, its placements
with samples on them (`placement_location_ja_placements`) and per placement the codes
`(building - 1) * S + sample` standing there (`placement_location_ja_codes`), ascending. An item
finds its location and first code through `placement_item_ind` (an id_index over the items with
more than one placement), `placement_item_locations` and `placement_item_code_starts`.

`build_item_placements` draws the placements twice so the codes are never all in memory: one pass
counts the samples per (location, placement), the second redraws them and writes the codes, whole
locations at a time (`PLACEMENT_CODES_CHUNK`), straight to `placement_location_ja_codes.npy` when
the structure is saved. A placement is selected with a guide table over the cumulative weights
(`select_placement_guided`), equal to the binary search `select_placement` but faster.

Size: one code per (location, building, sample) of the blended locations, in the narrowest of
uint16, uint32 and int64, plus about two offsets per placement used. Memory-mapped and shared by the
gulmc processes. A structure built at another sample size is redrawn by every gulmc process
("redrawing placements" in the log), so build it at the run's S.

**Only the live samples are computed.** Under full Monte Carlo most samples of a blended item
usually land on areaperils with no hazard in the event, and lose nothing. Placement is per
location, shared by its items (its coverages and perils), so once per event
`plan_event_locations` finds each blended location's placements with hazard, starting from the
footprint rather than from the samples: the group areaperils with hazard, the placements that read
them (`blended_areaperil_ja_placements`), then the location's own, for every blend its items read.
`prepare_event_samples` then lists the samples standing there, once per location. Such an item is
`sparse`: its run is its building range of the location's list, and the event loop computes, a
building's at a time, the samples of that run live for the item itself (on its own areaperil, after
its protection); everything else stays at zero. The work follows the live samples, not buildings
times S, and is listed once per location rather than once per item. A debug run lists every sample
instead, live or not, as it writes every sample's random values. Items of a single placement are
not made sparse: they are live or dead whole.

The samples are listed per **batch** of coverages rather than per event, since a large location at
high S may not fit in memory (`plan_batch`). A batch ends where its locations, rng groups and
coverage dependency trees are complete, and stays within `SAMPLE_BATCH_BYTES` (1 GiB; smaller
budgets cost run time, +11% at 256 MiB). A batch still too large is computed a **window** of
buildings at a time, unless an item must be computed whole. Batching changes neither losses nor
draws: which buildings an rng group draws as full blocks is decided once per event.

Coverage
dependency stays sparse: a source and its dependent share an areaperil, hence their placements, so
a sparse source records the damage bins of the samples it keeps (`kept_samples`, beside
its kept codes) and its dependent reads the bin at each of its own by merging the two sorted runs,
"no damage" where the source lost nothing (it can be protected where its dependent is not).

A building other than the first draws its base random values from a block per (rng group,
building), shared by the group's items. A sparse item needs only some of a block, so it is drawn by
`_lh_philox_partial_block`: the first m steps of the block's shuffle give m distinct strata, still a
valid Latin Hypercube sample. Which stratum a sample gets depends on the set drawn, so the set is
the group's locations' samples with hazard in the event, whatever an item's protection, and a
building that any item computes whole is drawn as the full block. A location's results are therefore repeatable for a given event, and the
first building, the group's shared row, is drawn exactly as before.

Per event, the first item of a group that `compute_event_losses` reaches computes the group's
**mixed cdf**, kept in the mixed cdf cache (below) for the group's other items. A direct group's is
its areaperil's hazard this event weighting the damage cdf table (`areaperil_cdf_slot`); a blended
group's is its live areaperils' own cdfs, read from their cells, mixed by
`blended_areaperil_ja_probabilities`. The analytic values (mean, standard deviation, Hermite terms
of a summed correlated item) come from the mixed cdf. In full Monte Carlo a sample reads the
areaperil its placement falls on: it draws an intensity bin from that areaperil's hazard cdf and its
damage from that bin's damage cdf, so a sampled areaperil needs only its hazard, read when a sample
first lands there. The damage cdf is copied from the table (an aggregate's members summed) into a
small per-item row buffer the first time a sample reaches it, so every sample searches a short,
contiguous row. A row is one (member block, intensity bin), shared by all the item's areaperils
reaching it: a blended item's areaperils usually share one block. Under effective damageability the samples are drawn from the mixed cdf itself. A dependent
is live or dead per placement like any item; its cdf is its conditional curves weighted by its
source's damage pmf, the same on every areaperil, and is never cached. Dead areaperils, uncovered
placements and a float weight shortfall carry no loss: their probability sits on damage bin 0,
which must be the zero-loss bin of the damage bin dictionary (getmodel mixes the same way, with
the shared code in `common/damage_cdf.py`). Under a dynamic footprint the event's return period is read per group
areaperil, so an item's standard of protection is decided per placement: a building can be
protected where the event is a 1-in-20 and exposed where it is a 1-in-50. The sections a blended
location spans must be in sections.csv, which is the lookup's job, as for any location.

| Array | Indexed by | Holds |
|---|---|---|
| `items['blended_areaperil_idx']` | item | dense blended areaperil index |
| `blended_areaperil_ja_offsets` / `_ja_probabilities` | blended areaperil | its K areaperils, and the probability the building is on each. Their footprint ids (`_ja_areaperil_ids`) are used while the structures are built and not kept: the event loop works with areaperil_j |
| `blended_areaperil_placement_ja_offsets` / `_ja_cum_weights` / `_ja_areaperil_j` | blended areaperil | placements: running weight, and which areaperil j covers each (-1 none). The uniform is scaled by `max(1, total weight)`, which is 1 for float weights and the total for counts |
| `placement_item_ind` / `placement_item_locations` / `placement_item_code_starts` | item with more than one placement | its rank among those items, its location, and the code ``(building - 1) * S + sample`` of its first building's first sample within it |
| `placement_location_ja_offsets` / `_ja_placements` / `_ja_code_offsets` / `_ja_codes` | location, then placement | the placements the location's samples stand on, and the codes on each, ascending; an unplaced sample is not listed |
| `blended_areaperil_ja_placement_offsets` / `blended_areaperil_ja_placements` | blended areaperil and areaperil j | the placements that read it, the inverse of `blended_areaperil_placement_ja_areaperil_j` |
| `item_mixed_cdf_groups` | item | its mixed cdf group |
| `mixed_cdf_group_items_ja_offsets` / `mixed_cdf_group_items_ja_item_idxs` | mixed cdf group | its items, in item order |
| `mixed_cdf_group_areaperil_ja_offsets` | mixed cdf group | its run of group areaperils |
| `mixed_cdf_group_is_direct` | mixed cdf group | whether it reads one areaperil directly, its cdf being that areaperil's own |
| `mixed_cdf_group_areaperil_ja_areaperil_idxs` | group areaperil | its areaperil's index in the item map, through which its hazard is read |
| `mixed_cdf_group_areaperil_ja_member_blocks` | group areaperil | its vulnerability member block (below) |
| `vuln_member_ja_offsets` / `_ja_rows` / `_ja_weights` | member block | the vulnerabilities a damage cdf is a weighted sum of: block v < n_vulns is vulnerability v alone, aggregate blocks follow. A row is the member's row of `vuln_cdf`, or of `cond_cdf` for a conditional vulnerability; weights are normalised at build time |
| `vuln_cdf` / `vuln_cdf_lengths` | (vulnerability, intensity bin id) | its damage cdf, over the whole damage axis, and its length as a cdf. Built once from the vulnerability pdfs (`build_cdf_table`). Indexed by the bin id itself: bin 0, which a dynamic footprint gives an intensity its intensity_bin_dict leaves without a bin, is no damage, as is a bin with no probability. `cond_cdf` is the same by source damage bin id |
| `cond_cdf` / `cond_cdf_lengths` | (conditional vulnerability, source damage bin) | the same for the conditional vulnerabilities of coverage dependency |
| `item_map_ja_id_ind` / `_ja_areaperil_ids` / `_ja_offsets` | footprint areaperil | the group areaperils that read it, as `item_map_ja_mixed_cdf_group_idxs` / `item_map_ja_mixed_cdf_group_areaperil_idxs` |
| `item_map_ja_cell_leads` | item map entry | the offset, from its areaperil's first entry, of the first entry of its cell (same vulnerability and intensity adjustment) |
| `areaperil_haz_arr_i` | footprint areaperil | per event: its number in the event's footprint, from 1, the index into `haz_arr_ptr` and the event's return periods; 0 when it has no hazard this event. Reset per event only where the previous event wrote |
| `haz_group_areaperil_cells` | this event's group areaperils with hazard | per event: the cell of each, numbered from 0 in the order the event reaches them |
| `mixed_cdf_group_event_tag` | mixed cdf group | per event: the event it was last reached in, so its items register once |

### Mixed CDF Cache

One ring of cdfs (`mixed_cdf_cache`, `mixed_cdf_cache_tag`, `mixed_cdf_cache_nbins`), pre-allocated
once before the event loop and expired at the start of every event, by advancing its counter, since
a cdf depends on the event's hazard. It holds the mixed cdf of each blended group an event reaches,
and the cdf of each of the event's cells, keyed after the groups (`n_mixed_cdf_groups + cell`). Nothing per intensity bin is cached across items: a
sample's damage cdf comes from the table, into a per-item row buffer (above).

The ring writes at a counter (`compute_info['mixed_cdf_cache_ctr']`) masked to its power-of-two size
and records the counter in its key's tag. A key's entry is valid until the ring has taken as many
writes after it as it has slots; a miss recomputes and rewrites it. A blended group reads its
areaperils' entries as it mixes them, before anything else is written, so even a single slot gives
the right cdfs.

**Size** (`mixed_cdf_cache_slots`): one slot per mixed cdf group and per item map entry (the most
cells an event can have), what one event can write, rounded up to a power of two. `--vuln-cache-size` (MB, default 200) caps it, rounded down.

## Core Functions (manager.py)

### `run(**kwargs)`

Main entry point. Loads all model data, sets up buffers, and runs the event loop.

### `process_areaperils_in_footprint(event_footprint, areaperil_id_ind, dynamic_footprint, ap_inds, event_rps, haz_arr_ptr)`

Filters the event footprint to retain only areaperils that have associated items, and indexes
their hazard intensity records (`haz_arr_ptr`), writing into the caller's buffers. `run` passes it the footprint arrays' `[1:]` views,
so downstream the event's areaperils are numbered from 1 and number 0, an empty slot, means no
hazard (see `areaperil_haz_arr_i`).

### `reconstruct_coverages(...)`

Per-event preparation phase. Walks the item map for every areaperil in the footprint, recording
each group areaperil's hazard row and noting which mixed cdf groups are reached. Then registers every
item of each group reached:
- Computes hash-based random seeds (deduplicated by group using array lookups).
- Maps items to their coverage structures.
- Gives the item a hazard rng row if any of its areaperils' hazard is non-deterministic.

Uses pre-allocated arrays (`group_seq_rng_index`, `hazard_group_seq_rng_index`) for O(1)
group deduplication instead of per-event Numba Dict creation.

### `compute_event_losses(...)`

Core loss computation. For each coverage and item:
1. Retrieves hazard pdf via its group areaperil's areaperil, `areaperil_haz_arr_i`.
2. Looks up or computes its mixed cdf group's effective damage cdf, through the mixed cdf cache.
3. Computes mean loss statistics.
4. Samples losses using correlated or uncorrelated random values.
5. Writes results to the output byte buffer.

May return early (False) if the output buffer is full; the caller flushes and re-invokes. Under
blending it is called once per batch and window of the event's listed samples.

## Building packing

A location with `NumberOfBuildings > 1` can be modelled without expanding it into one item per
building. `disaggregation='samples'` keeps a single item per (location, peril, coverage type) and
multiplexes that location's buildings into the **sample dimension** of one stream item. The
building count travels in its own `coverage_buildings` file, one signed record per coverage:
buildings belong to the location, so the coverage is the granularity at which the value is true,
and every item of a coverage inherits it. It is a file of its own rather than a column on
`coverages.bin` because that file is a published format third-party models parse directly.

The file exists only when some location has more than one building; absent, every count reads
as 1. The field is **signed**, and the sign is not a detail: it decides where the buildings
collapse.

| `n_building` | set when | gulmc writes | the buildings collapse |
|---|---|---|---|
| `-N` | `IsAggregate = 1` | N blocks in one stream item | in fmpy, after `site_collapse_level` |
| `+N` | `IsAggregate = 0` | one ordinary block, summed | here, at source |
| `1` | not packed | one ordinary block | nothing to collapse |

`N == 1` is not a special case in the code. An unpacked run is every item carrying one building,
and the packed generator's first block per seed is the legacy draw byte for byte, so the compute
always takes the packed route.

### How the stream declares it

The record layout does not change, so fmpy and summarypy read a packed stream with the same code
path -- an unpacked item is the one-building case of the packed encoding. What changes is the
**range** of `sidx`: a positive one runs to `buildings * S` rather than `S`, and the negative
specials repeat in blocks of 5 per building. An outside reader that trusts `sample_size` from the
header would index past its sample array on the second building and would not recognise that
building's specials -- silently, as a wrong loss rather than a failure.

So the stream says which it is, in the **aggregation type** of the 4-byte header word:

| aggregation type | value | meaning |
|---|---|---|
| `ITEM_STREAM` | 1 | one building per item; `sidx` in `[-5, S]` |
| `ITEM_PACKED_STREAM` | 3 | buildings multiplexed; `sidx` in `[-5B, B*S]` |

(2 is `COVERAGE_STREAM`, which has no producer and no defined packed form.)

gulmc and gulpy declare `ITEM_PACKED_STREAM` only when the run can actually emit a packed
`sidx` -- that is, when some item is **kept separate**. An item summed at source writes one
ordinary block however many buildings it covers, so a run that packs only those is byte-for-byte
a legacy stream, header included. fmpy's output is always `ITEM_STREAM`: the buildings have
collapsed by the time it writes.

Given `S` and the type, a reader recovers everything: `building = (sidx - 1) // S + 1` for a
sample, and `(-sidx - 1) // 5 + 1` for a special. No extra header field is needed.

### The objects

![gulmc data structures: the static items and coverages tables, the per-event random draws and item data, the per-coverage loss buffers, and the output stream](diagrams/gulmc_objects.svg)

The building dimension appears in three places: `n_building` in the coverage_buildings file, the
random values (one row of S per rng group, `vuln_rndms_base` / `haz_rndms_base`, which is building 1;
buildings 2..N are drawn per item into a scratch of S from the group's seed and the building index,
`_lh_philox_block`), and `sample_losses`, which holds each item's samples as a run ordered by
building then sample: N * S of them for an item computed for every sample, or only the live ones of
a sparse item, listed with their codes `(building - 1) * S + sample`. `cap_sample_runs` applies the
alloc rule at each code any item of the coverage has, merging the items' runs, and `write_item`
writes each item from its run.

### How a packed item is written

![The two packing modes: buildings kept separate are emitted as N blocks with shifted sidx, buildings summed at source are emitted as a single ordinary block with scaled specials](diagrams/gulmc_packing.svg)

Both modes draw the same way — each building gets its own block of S random values, so the
buildings differ only in their draws, never in their CDF; under damage correlation they also share
their peril correlation group's correlated term. They diverge only at the writer.

A summed item scales its specials rather than repeating them: `mean`, `tiv` and `max_loss` are
additive so they are multiplied by N; `std_dev` is multiplied by `sqrt(N + N(N-1) r)`, r the
correlation between two buildings' losses (`loss_correlation`, 0 without damage correlation,
giving `sqrt(N)`); `chance_of_loss` is a probability, not a loss, so it is taken once.

### What reaches the stream

![Record layout for one item with two buildings and three samples, in both modes](diagrams/gulmc_sidx_layout.svg)

    sample  (b, s)      ->  sidx = (b - 1) * S + s
    special local < 0   ->  sidx = local - (b - 1) * NUM_SPECIAL_SIDX

One header and one delimiter bracket the whole item, whatever its building count. Consumers
recover the building from the sidx alone, which is why only one of the two forms may ever be
emitted for a given item: the reader discriminates on the sidx range, so if both kinds were
written packed it could not tell which to collapse.

## Computation Modes

### Effective Damageability (default: off)

When enabled (`--effective-damageability`), the effective damage CDF is sampled directly:
one CDF lookup per item per sample. Faster but less precise. Each item samples its mixed cdf group's
mixed cdf, so a blended building is not placed: where it stands is folded into the cdf as hazard
uncertainty is, and only full Monte Carlo reads the placements.

When disabled (default), the full Monte Carlo approach is used: for each sample, a hazard
intensity bin is first sampled from the hazard CDF, then the damage is sampled from that bin's
damage cdf, taken from the table (`vuln_cdf`) built once per run.

### Aggregate Vulnerabilities

When a vulnerability_id maps to multiple underlying vulnerability functions, its damage cdf is
their weighted sum, with per-areaperil weights normalised at build time: a member block of
`vuln_member_ja_*`, of which an ordinary vulnerability is the one-member case. The sum is built once
per item for each (member block, intensity bin) its samples reach, into the item's row buffer.

### Dynamic Footprints

With a dynamic footprint (found in the model data), intensity values are shifted per item by subtracting its
`intensity_adjustment` (clamped at 0). The adjusted intensity is remapped to intensity_bin_ids
via `intensity_bin_dict`. Items with different adjustments on the same (areaperil, vulnerability)
are in different mixed cdf groups.

The footprint itself is built per event by `FootprintParquetDynamic` (`getmodel/footprint.py`),
including the merge of an areaperil lying in several sections (`--section-merge`); see the
dynamic footprint page of the documentation (`docs/source/explanation/dynamic-footprint.rst`).


## Binary I/O Format

**Input**: event_id stream (`eve.bin`) — sequence of int32 event ids.

**Output**: GUL sample-level stream. A stream header (int32 stream type and aggregation type, see
[How the stream declares it](#how-the-stream-declares-it), then int32 `sample_size`), then per item:
```
Header:    [event_id: int32] [item_id: int32]
Records:   [sidx: int32] [loss: oasis_float]  (repeated per sample index)
Delimiter: [0: int32] [0.0: oasis_float]
```

Special sample indices (negative):
- `-5`: maximum loss
- `-4`: chance of loss
- `-3`: exposure: the coverage TIV divided among its items with hazard in the event
- `-2`: standard deviation
- `-1`: analytical mean

Positive indices `1..sample_size` are the Monte Carlo samples, up to `buildings * sample_size` for
an item kept separate in a packed stream. A sample below the loss threshold `-L` is not written.

## Usage

```bash
gulmc --random-generator=2 \
  --model-df-engine='oasis_data_manager.df_reader.reader.OasisPandasReader' \
  --vuln-cache-size 200 \
  -S10 -L0 -a1 \
  -i runs/model/fifo/eve.bin \
  -o /dev/null \
  --run-dir runs/model
```

Key flags:
- `-S`: sample size
- `-L`: loss threshold
- `-a`: allocation rule (0, 1, 2, or 3)
- `-d`: debug output, 1 the hazard random values, 2 the damage random values; needs `-a 0`, and
  keeps every item's buildings separate
- `--random-generator`: 0 = Mersenne Twister, 1 = Latin Hypercube, 2 = Latin Hypercube on Philox4x32-7
  (counter-based; default). Building packing needs 2.
- `--vuln-cache-size`: cap in MB on the mixed cdf cache (default 200)
- `--effective-damageability`: use effective damageability mode
- `--ignore-correlation`: ignore damage correlation; `--ignore-haz-correlation`: ignore hazard correlation
- `--dynamic-footprint`: deprecated and ignored, a model whose footprint is dynamic runs it
- `--create-structures`: build `input/gulmc_structure` and exit (`oasislmf model run` does this
  before the losses); a blended model needs `-S`, as placements are drawn here. A run finding `input/gulmc_structure/metadata.npy` loads it instead of the
  input files, so rebuild it after changing them
