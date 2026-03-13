"""
solver.py — Heroes VRPTW solver v12 (LNS)
─────────────────────────────────────────────────────────────────────────────
Why SA failed in all v2-v11:
  SA moves one object at a time. Once the solution reaches a basin where
  all single-object moves are blocked (obj-reward gate or score-delta<0),
  SA makes 0 improvements forever. 500k iterations, same score.

Large Neighborhood Search (LNS) fixes this:
  DESTROY: randomly remove k=25-50 objects from current routes
  REPAIR:  reinsert removed objects greedily, one at a time, always choosing
           the (hero, position) that maximises insertion delta
           (obj must get its own reward, dest reward must not drop)
  ACCEPT:  if new_score > best_score → keep as new best
           if new_score > current_score - threshold → keep as current
           (adaptive threshold controls diversification)

LNS can escape the local optima that SA cannot because it restructures
large parts of the solution simultaneously.

Pipeline:
  1. Greedy (best of 2-spread and orig)
  2. Compression (v1 logic)
  3. LNS (main optimization loop, time-limited)
  4. Compression (catch new opportunities)
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py
    python src/solver.py --lns-time 120 --lns-destroy 30
"""

import argparse
import random
import time
from pathlib import Path

import pandas as pd

from simulator import HeroesSimulator, HERO_COST

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _route_reward(hid, route, sim):
    return sum(s["reward"] for s in sim.hero_journey(hid, route))

def _obj_reward_in_route(hid, route, obj, sim):
    for s in sim.hero_journey(hid, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0

def _total_score(hero_routes, sim):
    if not hero_routes:
        return 0
    return (sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
            - max(hero_routes) * HERO_COST)

def _copy_routes(r):
    return {k: v[:] for k, v in r.items()}

def _count_lates(hero_routes, sim):
    return sum(1 for h, r in hero_routes.items()
               for s in sim.hero_journey(h, r) if s["reward"] == 0)

def _stats(hero_routes, sim, label=""):
    s = _total_score(hero_routes, sim)
    lates = _count_lates(hero_routes, sim)
    msg = f"score={s:,}  max_hero={max(hero_routes)}  late={lates}"
    if label:
        print(f"  {label:20s}: {msg}")
    return s

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Greedy
# ─────────────────────────────────────────────────────────────────────────────

def _score_fn(step, available, sim, hid, beam, day_bonus_fn=None):
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    score = -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0
    if day_bonus_fn:
        score += day_bonus_fn(step["obj"])
    return score


def _build_route(hid, available, sim, beam=40, day_bonus_fn=None):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
    route = []
    while available:
        cands = [o for o in available if state["day"] <= sim.obj_day[o] <= 7]
        if not cands:
            break
        if len(cands) > beam:
            cands = sorted(cands, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hid, state, o) for o in cands]
        reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable,
                   key=lambda s: _score_fn(s, available, sim, hid, beam,
                                           day_bonus_fn))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route


def greedy_phase(sim, heroes_per_day=None, day_bonus=25.0, beam=40, verbose=False):
    """
    heroes_per_day=None → original greedy (no day bonus)
    heroes_per_day=N    → day-spread: cycle target days every N heroes
    """
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, 101):
        if not available:
            break
        if heroes_per_day:
            target_day = ((hid - 1) // heroes_per_day) % 7 + 1
            def day_bonus_fn(obj, td=target_day):
                return day_bonus if abs(sim.obj_day[obj] - td) <= 1 else 0
        else:
            day_bonus_fn = None

        route = _build_route(hid, available, sim, beam=beam,
                             day_bonus_fn=day_bonus_fn)
        if not route:
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d}: {len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2/4 — Compression (v1 logic)
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes, sim, verbose=False, tag="C"):
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim_objs = hero_routes[max_id][:]
        temp = _copy_routes(hero_routes)
        absorbed_all = True

        for obj in victim_objs:
            best_delta, best_hid, best_pos = -1, None, None
            for hid in sorted(temp.keys()):
                if hid == max_id:
                    continue
                cur_r = _route_reward(hid, temp[hid], sim)
                for pos in range(len(temp[hid]) + 1):
                    new_route = temp[hid][:pos] + [obj] + temp[hid][pos:]
                    if _obj_reward_in_route(hid, new_route, obj, sim) == 0:
                        continue
                    new_r = _route_reward(hid, new_route, sim)
                    delta = new_r - cur_r
                    if delta > best_delta:
                        best_delta = delta
                        best_hid = hid
                        best_pos = pos

            if best_hid is not None and best_delta >= 0:
                temp[best_hid].insert(best_pos, obj)
            else:
                absorbed_all = False
                break

        if absorbed_all:
            old_s = _total_score(hero_routes, sim)
            del temp[max_id]
            new_s = _total_score(temp, sim)
            if new_s >= old_s - 1:
                hero_routes = temp
                changed = True
                if verbose:
                    lates = _count_lates(hero_routes, sim)
                    print(f"  {tag}: hero {max_id} → max {max(hero_routes)} "
                          f"| Δ {new_s-old_s:+,} | late={lates}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# LNS REPAIR — greedy reinsertion of removed objects
# ─────────────────────────────────────────────────────────────────────────────

def _best_insert_score(hid, route, obj, sim):
    """
    Find best insertion position for obj into route for hero hid.
    Criterion: obj must get own reward; destination total reward maximised.
    Returns (best_pos, best_route_reward, base_reward) or (None, -inf, base).
    """
    base_r = _route_reward(hid, route, sim)
    best_r = base_r - 1
    best_pos = None
    for pos in range(len(route) + 1):
        new_route = route[:pos] + [obj] + route[pos:]
        if _obj_reward_in_route(hid, new_route, obj, sim) == 0:
            continue
        r = _route_reward(hid, new_route, sim)
        if r > best_r:
            best_r = r
            best_pos = pos
    return best_pos, best_r, base_r


def _repair(hero_routes, removed_objs, sim):
    """
    Greedily reinsert all removed objects into hero_routes.
    Each object goes to the (hero, position) with the best insertion score.
    Returns new hero_routes with all objects reinserted.
    Objects that cannot be feasibly reinserted stay removed (score loss).
    """
    routes = _copy_routes(hero_routes)
    # Sort by hardest-to-place first: latest day, fewest heroes can reach
    sorted_objs = sorted(
        removed_objs,
        key=lambda o: (-sim.obj_day[o], -sim.get_dist(0, o))
    )

    for obj in sorted_objs:
        best_gain = -1
        best_hid = None
        best_pos = None

        for hid in sorted(routes.keys()):
            pos, new_r, base_r = _best_insert_score(hid, routes[hid], obj, sim)
            if pos is not None:
                gain = new_r - base_r
                if gain > best_gain:
                    best_gain = gain
                    best_hid = hid
                    best_pos = pos

        if best_hid is not None and best_gain >= 0:
            routes[best_hid].insert(best_pos, obj)
        # else: object dropped (will reduce score — LNS won't accept this state)

    return routes


# ─────────────────────────────────────────────────────────────────────────────
# LNS DESTROY strategies
# ─────────────────────────────────────────────────────────────────────────────

def _destroy_random(hero_routes, n_remove, rng, sim):
    """Remove n_remove random objects from random routes."""
    all_objs = [(h, i, o)
                for h, r in hero_routes.items()
                for i, o in enumerate(r)]
    if len(all_objs) <= n_remove:
        return hero_routes, []
    chosen = rng.sample(all_objs, n_remove)
    removed = [o for _, _, o in chosen]
    routes = _copy_routes(hero_routes)
    for h, _, o in sorted(chosen, key=lambda x: -x[1]):
        if o in routes[h]:
            routes[h].remove(o)
    # Remove empty routes (except we keep all heroes for now — compression later)
    for h in list(routes.keys()):
        if not routes[h]:
            del routes[h]
    return routes, removed


def _destroy_worst(hero_routes, n_remove, rng, sim):
    """Remove n_remove worst-performing (late) objects, then pad with random."""
    late_objs = []
    ontime_objs = []
    for hid, r in hero_routes.items():
        for s in sim.hero_journey(hid, r):
            if s["reward"] == 0:
                late_objs.append((hid, s["obj"]))
            else:
                ontime_objs.append((hid, s["obj"]))

    removed = []
    routes = _copy_routes(hero_routes)

    # First remove all late objects
    for hid, obj in late_objs[:n_remove]:
        if obj in routes.get(hid, []):
            routes[hid].remove(obj)
            removed.append(obj)

    # Pad with random on-time objects if needed
    n_extra = n_remove - len(removed)
    if n_extra > 0 and ontime_objs:
        extra = rng.sample(ontime_objs, min(n_extra, len(ontime_objs)))
        for hid, obj in extra:
            if obj in routes.get(hid, []):
                routes[hid].remove(obj)
                removed.append(obj)

    for h in list(routes.keys()):
        if not routes[h]:
            del routes[h]

    return routes, removed


def _destroy_high_hero(hero_routes, n_remove, rng, sim):
    """
    Remove ALL objects from the highest-id hero plus random objects.
    Forces LNS to try completely redistributing the hardest-to-compress hero.
    """
    if not hero_routes:
        return hero_routes, []
    max_id = max(hero_routes.keys())
    victim_objs = hero_routes[max_id][:]
    routes = _copy_routes(hero_routes)
    del routes[max_id]
    removed = victim_objs[:]

    # Pad with random objects from remaining routes
    n_extra = n_remove - len(removed)
    if n_extra > 0:
        extras_pool = [(h, o) for h, r in routes.items() for o in r]
        if extras_pool:
            extra = rng.sample(extras_pool, min(n_extra, len(extras_pool)))
            for h, obj in extra:
                if obj in routes.get(h, []):
                    routes[h].remove(obj)
                    removed.append(obj)

    for h in list(routes.keys()):
        if not routes[h]:
            del routes[h]

    return routes, removed


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — LNS main loop
# ─────────────────────────────────────────────────────────────────────────────

def lns_phase(hero_routes, sim,
              time_limit=60.0,   # seconds
              n_destroy=30,
              seed=42,
              verbose=True):
    """
    Large Neighbourhood Search.
    Alternates between 3 destroy strategies:
      - random destroy  (exploration)
      - worst-objects   (fix late visits)
      - high-hero drain (reduce max hero)
    Accept if: score improves OR (within tolerance of current, random chance)
    """
    rng = random.Random(seed)
    best = _copy_routes(hero_routes)
    best_score = _total_score(best, sim)
    current = _copy_routes(best)
    current_score = best_score

    t0 = time.time()
    iters = accepted = improved = 0
    # Tolerance for accepting worse solutions (simulated annealing-like warmup)
    tolerance = 500  # allow up to 500 pts worse during exploration

    destroy_fns = [
        ("random",    lambda r, n: _destroy_random(r, n, rng, sim)),
        ("worst",     lambda r, n: _destroy_worst(r, n, rng, sim)),
        ("high_hero", lambda r, n: _destroy_high_hero(r, n, rng, sim)),
    ]

    log_every = 50
    strategy_scores = {name: [] for name, _ in destroy_fns}

    while time.time() - t0 < time_limit:
        iters += 1
        elapsed = time.time() - t0
        # Reduce tolerance over time (cool down)
        tolerance = max(0, 500 * (1 - elapsed / time_limit))

        # Pick destroy strategy (adaptive: weight by recent performance)
        weights = []
        for name, _ in destroy_fns:
            recent = strategy_scores[name][-10:] if strategy_scores[name] else [0]
            weights.append(max(1, sum(1 for s in recent if s > 0)))
        total_w = sum(weights)
        r = rng.random() * total_w
        cum = 0.0
        chosen_name, chosen_fn = destroy_fns[0]
        for (name, fn), w in zip(destroy_fns, weights):
            cum += w
            if r <= cum:
                chosen_name, chosen_fn = name, fn
                break

        # Vary destroy size slightly
        n = rng.randint(max(5, n_destroy - 10), n_destroy + 10)

        # Destroy
        partial, removed = chosen_fn(current, n)
        if not removed:
            continue

        # Repair
        repaired = _repair(partial, removed, sim)

        # Score
        new_score = _total_score(repaired, sim)
        delta = new_score - current_score

        # Accept?
        accepted_this = False
        if new_score > best_score:
            best = _copy_routes(repaired)
            best_score = new_score
            current = _copy_routes(repaired)
            current_score = new_score
            improved += 1
            accepted_this = True
            strategy_scores[chosen_name].append(1)
        elif delta >= -tolerance:
            current = _copy_routes(repaired)
            current_score = new_score
            accepted += 1
            accepted_this = True
            strategy_scores[chosen_name].append(0)
        else:
            strategy_scores[chosen_name].append(-1)

        if verbose and iters % log_every == 0:
            elapsed = time.time() - t0
            lates = _count_lates(best, sim)
            print(f"    LNS iter={iters:5d}  t={elapsed:5.1f}s  "
                  f"best={best_score:,}  cur={current_score:,}  "
                  f"max_hero={max(best) if best else 0}  late={lates}  "
                  f"imp={improved}  tol={tolerance:.0f}")

    if verbose:
        lates = _count_lates(best, sim)
        print(f"  LNS done: {iters} iters, {improved} improvements  "
              f"best={best_score:,}  max_hero={max(best) if best else 0}  late={lates}")

    return best

# ─────────────────────────────────────────────────────────────────────────────
# Output + pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hr):
    return pd.DataFrame(
        [{"hero_id": h, "object_id": o} for h in sorted(hr) for o in hr[h]],
        columns=["hero_id", "object_id"])


def solve(data_path="data/", out_path="solutions/submit.csv",
          lns_time=60.0, lns_destroy=30,
          seed=42, verbose=True):

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    # Phase 1: try two greedy strategies, keep better one after compression
    print("\n[Phase 1] Building initial solution …")
    candidates = []
    for label, kwargs in [
        ("orig",       dict(heroes_per_day=None)),
        ("2-spread",   dict(heroes_per_day=2, day_bonus=25.0)),
    ]:
        hr = greedy_phase(sim, beam=40, verbose=False, **kwargs)
        hr = compression_phase(hr, sim, verbose=False, tag=f"  C({label})")
        s = _stats(hr, sim, f"greedy({label})+C")
        candidates.append((s, hr))

    _, hero_routes = max(candidates, key=lambda x: x[0])
    print(f"\n  Starting LNS from: {_total_score(hero_routes, sim):,}  "
          f"(max_hero={max(hero_routes)}  "
          f"late={_count_lates(hero_routes, sim)})")

    # Phase 2: LNS
    print(f"\n[Phase 2] LNS ({lns_time:.0f}s time limit, "
          f"destroy_size≈{lns_destroy}) …")
    hero_routes = lns_phase(hero_routes, sim,
                            time_limit=lns_time,
                            n_destroy=lns_destroy,
                            seed=seed,
                            verbose=verbose)

    # Phase 3: final compression
    print("\n[Phase 3] Final compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="  Cf")

    s_final = _total_score(hero_routes, sim)
    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    lates = _count_lates(hero_routes, sim)
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  On-time   : {len(submit)-lates}  (late: {lates})")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s_final:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v12 (LNS)")
    ap.add_argument("--data",        default="data/")
    ap.add_argument("--out",         default="solutions/submit.csv")
    ap.add_argument("--lns-time",    type=float, default=60.0,
                    help="LNS time limit in seconds (default 60)")
    ap.add_argument("--lns-destroy", type=int,   default=30,
                    help="Objects to remove per LNS iteration (default 30)")
    ap.add_argument("--seed",        type=int,   default=42)
    ap.add_argument("--quiet",       action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          lns_time=args.lns_time, lns_destroy=args.lns_destroy,
          seed=args.seed, verbose=not args.quiet)
