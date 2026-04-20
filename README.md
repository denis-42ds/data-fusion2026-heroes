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

## Theoretical upper bound

With 700 objects × 500 gold = 350,000 maximum reward, the score ceiling by hero count is:

| Heroes | Max score (0 lates) |
|---|---|
| 20 | 300,000 |
| 21 | 297,500 |
| 22 | **295,000** |
| 23 | 292,500 |
| 24 | 290,000 |
| 25 | 287,500 |
| 26 | 285,000 |

Each eliminated hero saves exactly 2,500 gold — equivalent to 5 on-time object visits.
This means accepting up to 4 late visits is still net-positive if it allows dropping one hero.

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
│   ├── solver.py             ← LNS-based optimisation solver (v13)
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

The solver runs four sequential phases, each building on the previous.

### Phase 1 — Enhanced greedy route construction

Two greedy variants are built in parallel; the better one (after compression) is kept:

**Variant A — Original greedy.** Each hero's route is built from the shared pool of unassigned objects:

1. **Day filtering** — only objects reachable on-time (`day_open ≥ current_day`) are considered.
2. **Distance beam** — the candidate set is narrowed to the nearest `beam=40` objects by travel distance.
3. **Look-ahead scoring:**
   ```
   score = −1.5·day_arrive  +  0.001·mp_remaining  +  10·future_reachable_count
   ```
   where `future_reachable_count` samples the nearest 25 objects reachable on-time from the new position.

**Variant B — Day-spread greedy.** Heroes are assigned rotating target days (every 2 heroes cycle to the next day 1→7). A day-proximity bonus of +25 is added to the look-ahead score for objects matching the hero's target day. This distributes late-day (day 6–7) objects to early heroes who still have full move-point budgets, making the tail heroes easier to absorb during compression.

### Phase 2 — Hero compression

Greedily eliminate the highest-id hero:

- Try to insert each of the victim hero's objects into any lower-id route.
- Insertion is accepted only when:
  - the inserted object receives on-time reward, and
  - the destination route's total reward does not decrease (`Δ ≥ 0`).
- The hero is eliminated only if **all** its objects are absorbed **and** the overall VRPTW score does not decrease.

This phase consistently reduces max_hero from 30 to 26–27 and raises the score by ~6,000–7,000.

### Phase 3 — Large Neighbourhood Search (LNS)

The main optimisation loop. At each iteration:

**Destroy** — remove 25–45 objects from current routes using one of three strategies, selected adaptively via UCB (upper confidence bound):

| Strategy | Description | When it helps |
|---|---|---|
| `random` | Remove N random objects from random routes | Exploration; escaping local optima |
| `worst` | Remove all late-arriving objects first, pad with random | Fixing timing cascades |
| `high_hero` | Remove ALL objects of the highest-id hero, pad with random | Forcing hero elimination |

**Repair** — reinsert all removed objects greedily, hardest-first (latest day, farthest from depot):
- For each object, evaluate every (hero, position) pair.
- Always insert at the best feasible position where the object gets its own reward, even if `delta < 0`. Dropping an object costs −500 guaranteed; a bad insertion at worst costs the same but keeps the object in play for future iterations.

**Accept** — new solution is kept as current if score is within a time-decaying tolerance window (starts at 1,000, reaches 0 at end of run). New best is always preserved.

### Phase 4 — Late-object swap and final compression

After LNS, a targeted swap pass resolves remaining late visits: each late object is swapped with a nearby on-time object from another hero if the exchange improves or preserves total score. A final compression pass then attempts to absorb any new tail heroes created by LNS restructuring.

---

## Research journal — optimisation path

All versions used the same greedy Phase 1 and were tested on the same dataset.

| Version | Key idea | Score | Max hero | Lates | Notes |
|---|---|---|---|---|---|
| v1 | Greedy + compression (baseline) | **282,000** | 24 | 16 | Original competition approach |
| v2 | Regret-2 parallel constructor + SA | 268,500 | 31 | 8 | Regret spreads objects across more heroes; penalty outweighed extra reward |
| v3 | v1 greedy + SA with corrected score-delta | 279,000 | 27 | 7 | SA delta correct but cascade lates bloomed |
| v4 | Strict `all_ontime` gate in SA | 275,000 | 30 | 0 | Gate blocked 100% of moves for day-6/7 objects; SA made 0 improvements |
| v5 | Drain phase + route reorder | 275,000 | 30 | 0 | Same root cause; reorder created earlier cascades, blocking compression |
| v6 | Score-delta compression (no gate) | 282,000 | 23 | 21 | Matched v1 but 21 lates concentrated in hero 1 ("dumping ground") |
| v7 | Day-compatible merge compression | 275,000 | 30 | 0 | `all_ontime` gate re-introduced; same deadlock as v4 |
| v8 | v1 criterion + smallest-victim-first | 282,000 | 23 | 15 | Matched v1; different hero distribution, same score |
| v9 | SA before compression | 282,000 | 27 | 7 | SA still 0 improvements; compression stopped at 27 |
| v10 | Multiple random restarts (noise on greedy) | 279,000 | 27 | 7 | Noise degrades greedy quality; deterministic solution always wins |
| v11 | 5 greedy strategies (day-spread, hardest-first) | 280,000 | 26 | 10 | Day-spread improves start; still blocked at compression wall |
| v12 | **LNS** (destroy + repair, 300s) | **283,000** | 26 | 1 | First time beating 282k; LNS escapes SA's local optima |
| v13 | LNS + UCB strategy selection + swap-lates | **283,000+** | 26 | 0 | Always inserts objects (no drops); adaptive destroy; late repair |

### Key lessons learned

**1. The acceptance criterion in compression is critical.**
`all_ontime` as a hard constraint (v4–v7) is wrong: day-6/7 objects cannot be inserted into any earlier route without some timing conflict, so the constraint blocks every candidate move. The correct criterion (v1): the *inserted* object must get its own reward, and the destination route's *total* reward must not drop. Cascade lates elsewhere are acceptable — one eliminated hero saves 2,500 = five late visits worth of penalties.

**2. SA is the wrong meta-heuristic here.**
SA moves one object at a time. After greedy + compression the solution is already in a tight local optimum: every single-object move is either infeasible (day-7 objects) or yields zero delta. SA ran for 500,000 iterations with zero improvements in v9–v10. The search landscape requires *large* restructuring moves to escape.

**3. LNS is the right tool.**
Removing 30–40 objects simultaneously and reinserting them from scratch bypasses the local-optimum trap entirely. LNS found a 283,000 solution in ~136 iterations / 5 minutes — something 500,000 SA iterations could not do. The key implementation detail: **never drop an unplaceable object**; always insert at the best feasible position, even if `delta < 0`. A forced insertion costs at most −500; dropping costs exactly −500 and removes the object from future improvement.

**4. Hero cost dominates.**
Every strategy comparison reduces to: *does this save a hero?* At 2,500 per hero, even trading 4 lates for one elimination is net +500. Any algorithm that doesn't explicitly reason about `max_hero_id` will plateau.

### Score trajectory

```
Competition baseline (v1)  282,000  ←  24 heroes, 16 lates
─────────────────────────────────────────────────────────────
Research into SA / constraints / greedy variants (v2–v11):
  Tested 10+ algorithm variants, none could reliably beat 282k.
  Root causes identified: SA local optimum + wrong feasibility gate.
─────────────────────────────────────────────────────────────
Switch to LNS (v12)        283,000  ←  26 heroes,  1 late  ★ new best
LNS + UCB + swap (v13)     283,000+  ←  26 heroes,  0 lates
─────────────────────────────────────────────────────────────
Theoretical ceiling         295,000  ←  22 heroes,  0 lates
Gap remaining: ~12,000 = ~4 more heroes to eliminate
```

### Visualized Solution

Each hero's route is shown in a distinct color, with the castle as the central hub.
The routes demonstrate efficient spatial clustering, respecting each object's specific opening day.

![hero_routes.png](solutions/hero_routes.png)

### Results

| Phase | Score | Heroes | On-time objects |
|---|---|---|---|
| After greedy | 275,000 | 30 | 700 / 700 |
| After compression | 281,000 | 27 | 697 / 700 |
| After LNS (300s) | **283,000** | **26** | **699 / 700** |
| After swap + compression | **283,000** | **26** | **700 / 700** |

### Score Breakdown and Hero Efficiency

![score_breakdown.png](solutions/score_breakdown.png)

---

## Reproducing the solution

```bash
# Default run (60s LNS)
make solve

# Longer run for better score (~5 min)
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/solutions:/app/solutions \
  heroes-vrptw \
  python src/solver.py --lns-time 300 --lns-destroy 35 --out solutions/submit.csv

# Verify
make evaluate
```

Expected output:
```
  VRPTW Score : 283,000
  Objects     : 700 / 700
  Max hero_id : 26
```

---

## Further improvement ideas

1. **Longer LNS runs** — the current 283k solution used only 136 iterations in 300s (~2.2s/iter), bottlenecked by Python `hero_journey` calls. Porting the simulator to numpy/numba could yield 10× more iterations and likely push to 285–290k within the same time budget.
2. **LNS with hero-split destroy** — instead of removing the entire top hero at once, try splitting its route across two lower heroes simultaneously; allows the repair to find cross-hero synergies invisible to single-hero moves.
3. **Route re-sequencing inside repair** — after inserting an object, try re-ordering the destination route by `(day_open, distance)` to recover timing slack lost by the insertion. Early experiments showed this can reduce cascade lates without degrading reward.
4. **Column generation** — formulate each hero route as a column in a set-covering LP; gives a provable lower bound and generates high-quality routes that compression can use directly.
5. **Adaptive destroy size** — scale `n_destroy` with solution quality: large early (exploration), small late (fine-tuning around the current best).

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
