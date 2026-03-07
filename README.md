# Heroes VRPTW — Optimised Routing Solution

A competitive solution for the **ОМГ (Оптимизация Маршрутизации Героев)** contest —
a Heroes of Might & Magic themed **VRPTW** (Vehicle Routing Problem with Time Windows)
optimisation challenge.

---

## Problem summary

| Parameter | Value |
|---|---|
| Heroes (vehicles) | up to 100, each with 1 300–1 900 move-points/day |
| Objects (water wheels) | 700, each opens on a specific day 1–7, reward = 500 gold |
| Week duration | 7 days |
| Visit cost | 100 move-points |
| Hero hire cost | 2 500 gold (sequential hire rule) |

### Problem Landscape: 700 Objects (Water Wheels)

The map shows the spatial distribution of all 700 objects.
Each dot represents a water wheel, colored by the day it opens (1-7, from yellow to dark purple).
The castle (depot) is marked with a red star.
This visualization highlights the geographical spread and temporal constraints that any solution must address.

![objects_map.png](solutions/objects_map.png)

**Objective — VRPTW Score:**

```
Score = Σ reward_i · [visited on open day] − max_hero_id × 2 500
```

Maximise collected gold minus the cost of all heroes hired up to the highest-used id.

---

## Project layout

```
heroes-vrptw/
├── Makefile                  ← build / run / evaluate shortcuts
├── Dockerfile                ← reproducible Python 3.11 environment
├── requirements.txt
├── README.md
│
├── data/                     ← competition data (not tracked in VCS)
│   ├── data_heroes.csv
│   ├── data_objects.csv
│   ├── dist_start.csv
│   └── dist_objects.csv
│
├── src/
│   ├── simulator.py          ← fast pandas/numpy Heroes VRPTW engine
│   ├── solver.py             ← three-phase optimisation solver
│   └── evaluate.py           ← standalone score checker
│
├── notebooks/
│   ├── baseline_greedy.ipynb ← original competition baseline
│   └── visualize.ipynb       ← solution visualisation (MDS maps, charts)
│
└── solutions/
    └── submit.csv            ← best solution produced
```

---

## Quick start

### With Docker (recommended — avoids Python version issues)

```bash
# 1. Build image
make build

# 2. Run solver  →  solutions/submit.csv
make solve

# 3. Check score
make evaluate

# 4. Open JupyterLab (http://localhost:8888)
make notebook
```

### Without Docker

```bash
pip install -r requirements.txt

# Solve
make solve-local

# Evaluate
make evaluate-local
```

Run `make help` at any time for a full list of commands.

---

## Algorithm

The solver runs three sequential phases, each building on the previous.

### Phase 1 — Enhanced greedy route construction

Each hero's route is built greedily from the shared pool of unassigned objects:

1. **Day filtering** — only objects reachable on-time (`day_open ≥ current_day`) are considered as candidates.
2. **Distance beam** — the candidate set is narrowed to the nearest `beam=40` objects by travel distance (speeds up the O(N) simulation per step).
3. **Look-ahead scoring** — for each candidate step the heuristic scores:
   ```
   score = −1.5·day_arrive  +  0.001·mp_remaining  +  10·future_reachable_count
   ```
   where `future_reachable_count` samples the nearest 25 objects reachable on-time from the new position. This biases the hero towards spatial clusters and away from isolated objects.
4. Hero construction stops when no further on-time objects are reachable.

### Phase 2 — Or-opt single-object relocation

Multiple rounds of single-object moves between routes:

- For each object in each high-id hero's route, we try every insertion position in every lower-id hero's route.
- An insertion is accepted only when:
  - the moved object still receives its on-time reward (`reward > 0`), and
  - the net gain across both routes is `≥ 0`.
- Empty routes are removed, reducing the effective hero count.

### Phase 3 — Hero compression

Greedily eliminate the highest-id hero:

- Try to insert each of the victim hero's objects into any lower-id route.
- Insertion is accepted only when:
  - the inserted object receives on-time reward, and
  - the destination route's total reward does not decrease (`Δ ≥ 0`).
- The hero is eliminated only if **all** its objects are absorbed **and** the overall VRPTW score does not decrease.


### Visualized Solution: 24 Heroes, 700 Objects

The optimal solution uses 24 heroes.
Each hero's route is shown in a distinct color, with the castle as the central hub.
The routes demonstrate efficient spatial clustering, minimizing travel distances while respecting each object's specific opening day.
The map is plotted using MDS (Multidimensional Scaling) to preserve relative distances between objects.

![hero_routes.png](solutions/hero_routes.png)

### Results

| Phase | Score | Heroes | On-time objects |
|---|---|---|---|
| After greedy | 275 000 | 30 | 700 / 700 |
| After or-opt | 277 500 | 29 | 700 / 700 |
| After compression | **282 000** | **24** | 700 / 700 |


### Score Breakdown and Hero Efficiency

The bar chart breaks down the total score into contributions from each hero.
Heroes with lower IDs contribute the most, as expected.
The table below (scores per phase) shows the progression:
the Greedy phase collects all rewards,
the Or-opt phase slightly improves the score by rearranging objects,
and the final Compression phase significantly boosts the score by reducing the number of heroes from 29 to 24,
saving hero costs without sacrificing any object rewards.

![score_breakdown.png](solutions/score_breakdown.png)

---

## Reproducing the solution

```bash
# Full pipeline in one command
make solve

# Verify the output
make evaluate
```

Expected output:
```
  VRPTW Score : 282,000
  Objects     : 700 / 700
  Max hero_id : 24
```

---

## Further improvement ideas

1. **Simulated annealing / tabu search** — accept some worsening moves to escape local optima; particularly useful for the or-opt phase.
2. **Column generation** — formulate each hero route as a column and solve the covering LP; gives a lower bound and better route sets.
3. **Day-level clustering** — pre-cluster objects spatially per day and solve a small TSP for each cluster; then chain clusters across days for each hero.
4. **Larger beam + multiple restarts** — randomise the greedy phase with different orderings and take the best result.
5. **Cross-route 2-opt** — swap tails of two heroes' routes if it reduces total cost.

---

## Data glossary

| File | Description |
|---|---|
| `data_heroes.csv` | `hero_id`, `move_points` (daily move allowance) |
| `data_objects.csv` | `object_id`, `day_open` (1–7), `reward` (always 500) |
| `dist_start.csv` | `object_id`, `dist_start` (distance from castle to object) |
| `dist_objects.csv` | 700×700 pairwise distance matrix (move-points) |

Global constants: `VISIT_COST = 100`, `HERO_COST = 2 500`.

---

## Mechanics reference

| Rule | Detail |
|---|---|
| Start | All heroes depart from the castle (depot, id = 0) |
| Early arrival | Hero waits; all move-points burn until `day_open`; then visit |
| On-time arrival | Pays `VISIT_COST`; earns `reward`; continues |
| Late arrival | Pays `VISIT_COST`; earns **0**; continues |
| Last-move rule | If 1–99 MP remain and object is reachable, visit succeeds with 0 MP left |
| Day rollover | Unused MP are lost; each day replenishes the full `move_points` amount |
| Tavern rule | Heroes must be hired in order 1, 2, 3, … Cost = `max_hero_id × HERO_COST` |

### Operational Constraints and Resource Usage

The number of objects visited per day steadily increases throughout the week.
This is because objects with later opening days (e.g., day 5, 6, 7)
can only be visited on or after their opening day, concentrating visits in the second half of the week.

![daily_collection.png](solutions/daily_collection.png)

A heatmap of remaining move points at the end of each day for all heroes.
Darker colors indicate fewer move points left, signifying efficient route packing.
The bright areas (high remaining MP) show days and heroes where the schedule is less constrained.
The black bars mark days when a hero had no moves left.

![mp_heatmap.png](solutions/mp_heatmap.png)
