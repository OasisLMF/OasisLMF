# Blended areaperils

```{versionadded} NEXT
```

Some exposures are known only to an area, such as a postcode, that covers several hazard cells.
A **blended areaperil** lists the positions where a building in that area may stand, each with a
weight and a hazard cell. In every sample, gulmc puts each building at one position, and all its
perils and coverages read the hazard there.

## Example

A postcode holds 10 buildings. Wind has two cells (11 and 12). Surge has its own, coarser grid
(cells 101 and 102), and part of the postcode sees no surge.

```{figure} /_static/images/blended_areaperils/postcode_light.svg
:figclass: only-light
:alt: A postcode outline over two wind cells and two surge cells, its buildings grouped into three positions
:width: 100%

Each distinct (wind cell, surge cell) pair that holds buildings is a **position**, weighted by
its building count: P0 (5 buildings), P1 (3) and P2 (2).
```

````{only} html
```{figure} /_static/images/blended_areaperils/postcode_dark.svg
:figclass: only-dark
:alt: A postcode outline over two wind cells and two surge cells, its buildings grouped into three positions
:width: 100%

Each distinct (wind cell, surge cell) pair that holds buildings is a **position**, weighted by
its building count: P0 (5 buildings), P1 (3) and P2 (2).
```
````

| Position | Weight | Wind reads | Surge reads |
|---|---|---|---|
| P0 | 5 | cell 11 | cell 101 |
| P1 | 3 | cell 11 | nothing: not at risk of surge |
| P2 | 2 | cell 12 | cell 102 |

The lookup returns **9001** for wind and **9002** for surge. Both list the same three positions,
so a building stands at the same place for both perils.

## Step 1: pick a position

Each building gets one random number per sample, which picks a position with probability
proportional to its weight. The numbers are stratified (one in each 1/S slice), so even at a
small sample size S each position gets close to its share of samples.

```{figure} /_static/images/blended_areaperils/selection_light.svg
:figclass: only-light
:alt: A bar split 0.5 / 0.3 / 0.2 between positions P0, P1 and P2, with five samples' random numbers pointing into it
:width: 100%

Building 1, samples 1 to 5. Samples 1 and 3 land in P0, samples 2 and 5 in P1, and sample 4 in P2.
```

````{only} html
```{figure} /_static/images/blended_areaperils/selection_dark.svg
:figclass: only-dark
:alt: A bar split 0.5 / 0.3 / 0.2 between positions P0, P1 and P2, with five samples' random numbers pointing into it
:width: 100%

Building 1, samples 1 to 5. Samples 1 and 3 land in P0, samples 2 and 5 in P1, and sample 4 in P2.
```
````

```{figure} /_static/images/blended_areaperils/placements_light.svg
:figclass: only-light
:alt: A grid of two buildings by ten samples, each cell coloured by the position chosen
:width: 100%

Two buildings of the same location over ten samples. Each building is placed on its own: they
can stand at different positions in the same sample. Over many samples each position is chosen
in proportion to its weight.
```

````{only} html
```{figure} /_static/images/blended_areaperils/placements_dark.svg
:figclass: only-dark
:alt: A grid of two buildings by ten samples, each cell coloured by the position chosen
:width: 100%

Two buildings of the same location over ten samples. Each building is placed on its own: they
can stand at different positions in the same sample. Over many samples each position is chosen
in proportion to its weight.
```
````

- **Fixed for all events.** In sample 4, building 1 stands at P2 in every event. A position
  redrawn per event would average out within each period of the period outputs.
- **Reproducible.** The draw depends only on the location's `PortNumber`, `AccNumber` and
  `LocNumber`, the building number and the sample. With the same number of samples, rerunning,
  reordering or adding locations does not move a building.
- **Separate from the hazard and damage random numbers.**

## Step 2: model the building at its position

Once placed, the building is modelled as if the lookup had put it at that position:

| Building 1 | Position | Wind | Surge |
|---|---|---|---|
| sample 1 | P0 | hazard of cell 11 | hazard of cell 101 |
| sample 2 | P1 | hazard of cell 11 | no loss |
| sample 4 | P2 | hazard of cell 12 | hazard of cell 102 |

Each peril samples its own hazard and damage, as for any location. What blending adds is that
**all perils and coverages of a building agree on where it is**, including a dependent coverage
(see {doc}`coverage-dependency`).

- **No hazard, no loss, weight kept.** A position loses nothing when its `areaperil_id` is `0`,
  its cell has no hazard in the event (or in the model), or the building is protected there.
  Weights are never rescaled: the 30% of samples at P1 take no surge loss.
- **Dynamic footprints** (see {doc}`dynamic-footprint`): protection is judged at the position, so
  in one event a building can be protected at P0 and flooded at P2.
- **Mean and standard deviation** are the weighted mixture of the positions. For surge:
  0.5 × (mean at cell 101) + 0.3 × 0 + 0.2 × (mean at cell 102).

## What the model needs to provide

### 1. The blended areaperil file

`blended_areaperil_id.csv` (or `.bin`), beside the footprint. One row per position of a blended
areaperil:

```text
blended_areaperil_id,placement_scheme_id,placement_id,weight,areaperil_id
9001,1,0,5,11
9001,1,1,3,11
9001,1,2,2,12
9002,1,0,5,101
9002,1,1,3,0
9002,1,2,2,102
```

| Column | Meaning |
|---|---|
| `blended_areaperil_id` | The id the lookup returns. It must not also be a real cell id. |
| `placement_scheme_id` | The set of positions. All blended areaperils of a location must name the same scheme. |
| `placement_id` | The position. Any distinct numbers; every blended areaperil of the scheme lists the same ones. |
| `weight` | How likely the position is. Optional, see below. |
| `areaperil_id` | The cell this peril reads at that position; `0` means not at risk. |

| `weight` | Example | Meaning |
|---|---|---|
| no column | | All positions equally likely. |
| integers | `5, 3, 2` | Relative weights, such as building or address counts. |
| decimals | `0.5, 0.3, 0.1` | Probabilities. A total below 1 leaves the rest (here 0.1) outside every position, with no loss. Above 1 is an error. |

With integer or equal weights, write the part of the area that is not at risk as a position with
`areaperil_id` `0`.

To convert:

```bash
csvtobin blended_areaperil -i blended_areaperil_id.csv -o blended_areaperil_id.bin
bintocsv blended_areaperil -i blended_areaperil_id.bin -o blended_areaperil_id.csv
```

The run stops with the ids at fault if a scheme's blended areaperils list different positions or
give a position different weights, or if a blended id is also used as a cell id.

### 2. Choosing the positions

Use the **overlay of every peril's grid**: each piece of ground in one cell of each peril. Taking
each peril's own cells as positions would not work, as a building could then be at one place for
wind and another for surge.

For example, a postcode 600 m across, with wind on a 200 m grid (cells 3001 to 3009, numbered
row by row from the south-west) and surge on a 300 m grid that covers only its southern half
(cells 4001 and 4002). Cutting it at 200 and 400 m for wind and 300 m for surge, in both
directions, gives 16 positions. Each is weighted by its area in hectares, 36 in all:

```text
position (weight)
             x:   0-200    200-300   300-400   400-600
 y 400-600   |   12 (4)    13 (2)    14 (2)    15 (4)
 y 300-400   |    8 (2)     9 (1)    10 (1)    11 (2)
 y 200-300   |    4 (2)     5 (1)     6 (1)     7 (2)
 y   0-200   |    0 (4)     1 (2)     2 (2)     3 (4)
```

```text
blended_areaperil_id,placement_scheme_id,placement_id,weight,areaperil_id
5001,500,0,4,3001
5001,500,1,2,3002
5001,500,2,2,3002
...
5001,500,15,4,3009
5002,500,0,4,4001
5002,500,1,2,4001
5002,500,2,2,4002
...
5002,500,15,4,0
```

- **A position has one weight**, the same for every peril.
- **A coarser grid repeats its cells.** Surge positions 0, 1, 4 and 5 are all cell 4001, which
  therefore gets 4 + 2 + 2 + 1 = 9 of 36, a quarter: the probability the building is in it.
- **`0` where a peril has no data.** Positions 8 to 15 are outside the surge model: those 18 of
  36, half the samples, take no surge loss but still take wind loss, from cell 3009 at position 15.
  A cell id with no hazard behaves the same, so a typo in `areaperil_id` is not detected: that
  position just never loses.
- **Coverage types work like perils.** If buildings and contents read different cells, give each
  its own blended id, both naming the same scheme.
- **Use another scheme for another spread**, for example a campus that covers more of the
  postcode than a dwelling: other blended ids (5011, 5012) naming scheme 501.

Run time grows with the number of distinct cells, not of positions: 400 positions over 4 surge
cells still read 4 cells.

### 3. A lookup that returns blended ids

The lookup returns the blended id as the location's `AreaPerilID`, one per peril or coverage
type. Nothing else in the exposure or run settings changes.

With a **dynamic footprint**, the lookup must list every section any of the location's positions
falls in. A missing section is not an error: its positions never see hazard.

### 4. The zero-loss damage bin

The first bin of the damage bin dictionary (`bin_index` 1) must be the zero-loss bin, the usual
Oasis convention. The mean and standard deviation put the weight of positions without hazard
there.

## Limits

- **gulpy** and gulmc's **effective damageability** mode sample each item's mixed distribution:
  every item is right on its own, but a building's perils and coverages do not share a position.
  Use gulmc full Monte Carlo, the default, for that.
- **One scheme per location**: a location's weights cannot differ by peril or coverage type. This
  is checked when the run starts.
- **Packed buildings** (several buildings in one item, see {doc}`disaggregation`): buildings 2
  and above draw their hazard and damage numbers over the samples their random-number group
  (by default the location) needs in the event. Results are repeatable, but changing another item
  of the group, such as its areaperil, can change those draws, though not their distribution.

The OasisModels repository has two worked models: **PiWindBlended** (postcode wind and surge on
grids that do not line up) and **DynamicFootprint** (blended locations spanning two flood basins).
