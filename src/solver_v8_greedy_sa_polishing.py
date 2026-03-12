"""
solver.py — Heroes VRPTW solver v8
─────────────────────────────────────────────────────────────────────────────
Definitive analysis of all previous versions:

  v1 (282k): compression accepted cascade lates when net route reward >= 0
    → eliminated heroes 30→24, saved 15k hero cost, lost 8k in lates = +7k

  v4/v5/v7 (275k): all_ontime gate in compression blocked ALL insertions of
    day-6/7 objects into existing routes → stuck at 30 heroes permanently

  v6 (282k): score-delta compression (no all_ontime gate) got to 23 heroes
    but dumped everything into hero 1 → 21 lates concentrated there

The correct acceptance criterion (from v1):
  1. The INSERTED object must receive its reward at the new position
     (it must be on-time at the specific slot it lands in)
  2. The destination route's TOTAL reward must not decrease
     (cascade lates on other objects are ok if net is >= 0)
  3. After deleting victim hero, overall _total_score must not decrease

v8 = v1 acceptance criterion
   + smallest-route-first victim ordering    (v7 improvement)
   + route reorder as additional insertion   (v7 improvement)
   + SA polishing after compression          (new)
   + second compression pass after SA        (new)
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import math
import random
import time
from pathlib import Path

import pandas as pd

from simulator import HeroesSimulator, HERO_COST

# ─────────────────────────────────────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────

def _route_reward(hid: int, route: list, sim: HeroesSimulator) -> int:
    return sum(s["reward"] for s in sim.hero_journey(hid, route))

def _obj_reward_in_route(hid: int, route: list, obj: int,
                         sim: HeroesSimulator) -> int:
    """Reward that `obj` specifically receives when placed in this route."""
    for s in sim.hero_journey(hid, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0

def _total_score(hero_routes: dict, sim: HeroesSimulator) -> int:
    if not hero_routes:
        return 0
    total_r = sum(_route_reward(hid, r, sim) for hid, r in hero_routes.items())
    return total_r - max(hero_routes) * HERO_COST

def _copy_routes(hero_routes: dict) -> dict:
    return {k: v[:] for k, v in hero_routes.items()}

# ─────────────────────────────────────────────────────────────────────────────
# Route reorder: nearest-neighbour within each day_open group
# ─────────────────────────────────────────────────────────────────────────────

def _reorder_route(hid: int, route: list, sim: HeroesSimulator) -> list:
    """Reorder by day_open groups, nearest-neighbour within each group."""
    if len(route) <= 1:
        return route
    by_day: dict = {}
    for obj in route:
        by_day.setdefault(sim.obj_day[obj], []).append(obj)
    new_route = []
    cur = 0
    for day in sorted(by_day.keys()):
        remaining = by_day[day][:]
        while remaining:
            nearest = min(remaining, key=lambda o: sim.get_dist(cur, o))
            new_route.append(nearest)
            remaining.remove(nearest)
            cur = nearest
    return new_route

# ─────────────────────────────────────────────────────────────────────────────
# Best insertion: obj must get its reward; maximise total route reward
# ─────────────────────────────────────────────────────────────────────────────

def _best_insert_v1(hid: int, route: list, obj: int,
                    sim: HeroesSimulator) -> tuple:
    """
    v1 acceptance criterion:
      - inserted obj MUST receive its reward at its slot
      - maximise total route reward (other objects may become late if net >= 0)
    Also tries route reorder after insertion.
    Returns (best_route, best_reward_delta) or (None, -inf).
    """
    base_r = _route_reward(hid, route, sim)
    best_r = base_r - 1   # must be >= base_r (delta >= 0)
    best_route = None

    for pos in range(len(route) + 1):
        candidate = route[:pos] + [obj] + route[pos:]
        # The inserted object must get its own reward
        if _obj_reward_in_route(hid, candidate, obj, sim) == 0:
            continue
        r = _route_reward(hid, candidate, sim)
        if r > best_r:
            best_r = r
            best_route = candidate

        # Also try reordering after insert
        reordered = _reorder_route(hid, candidate, sim)
        if reordered != candidate:
            if _obj_reward_in_route(hid, reordered, obj, sim) == 0:
                continue
            r2 = _route_reward(hid, reordered, sim)
            if r2 > best_r:
                best_r = r2
                best_route = reordered

    return best_route, best_r - base_r

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Greedy sequential construction
# ─────────────────────────────────────────────────────────────────────────────

def _look_ahead_score(step, available, sim, hid, beam=25):
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0

def build_hero_route(hid, available, sim, beam=40):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
    route = []
    while available:
        cur_day = state["day"]
        cands = [o for o in available if cur_day <= sim.obj_day[o] <= 7]
        if not cands:
            break
        if len(cands) > beam:
            cands = sorted(cands, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hid, state, o) for o in cands]
        reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable, key=lambda s: _look_ahead_score(s, available, sim, hid))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route

def greedy_phase(sim, beam=40, verbose=True):
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, 101):
        if not available:
            break
        route = build_hero_route(hid, available, sim, beam=beam)
        if not route:
            if verbose:
                print(f"  Hero {hid:3d}: nothing reachable — stop.")
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d}: {len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2/5 — Compression with v1 acceptance + v7 victim ordering
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes: dict, sim: HeroesSimulator,
                      verbose: bool = True, tag: str = "C") -> dict:
    """
    Eliminate heroes, smallest-route-first.
    Acceptance: inserted obj gets its reward AND dest route reward doesn't drop
    AND overall _total_score doesn't decrease after hero removal.
    """
    changed = True
    while changed and hero_routes:
        changed = False

        # Victims: smallest route first (easiest to absorb), then by id
        candidates = sorted(
            hero_routes.keys(),
            key=lambda h: (len(hero_routes[h]), h)
        )

        for victim_id in candidates:
            if victim_id not in hero_routes:
                continue
            victim_objs = hero_routes[victim_id][:]

            # Can only absorb into heroes with LOWER id (tavern rule)
            dsts = sorted([h for h in hero_routes if h < victim_id])
            if not dsts:
                continue

            temp = _copy_routes(hero_routes)
            absorbed_all = True

            for obj in victim_objs:
                best_gain = -1
                best_hid = None
                best_new_route = None

                for dst in dsts:
                    result, gain = _best_insert_v1(dst, temp[dst], obj, sim)
                    if result is not None and gain > best_gain:
                        best_gain = gain
                        best_hid = dst
                        best_new_route = result

                # Accept if destination reward doesn't decrease (gain >= 0)
                if best_hid is not None and best_gain >= 0:
                    temp[best_hid] = best_new_route
                else:
                    absorbed_all = False
                    break

            if absorbed_all:
                old_s = _total_score(hero_routes, sim)
                del temp[victim_id]
                new_s = _total_score(temp, sim)
                if new_s >= old_s - 1:
                    hero_routes = temp
                    changed = True
                    if verbose:
                        lates = sum(1 for hid, r in hero_routes.items()
                                    for s in sim.hero_journey(hid, r)
                                    if s["reward"] == 0)
                        print(f"  {tag}: eliminated hero {victim_id} → "
                              f"max {max(hero_routes)} | "
                              f"Δ {new_s-old_s:+,} | late={lates}")
                    break  # restart scan from scratch

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3/4 — Simulated Annealing (score-delta, no feasibility gate)
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    def __init__(self, hero_routes, sim):
        self.sim = sim
        self.hero_routes = hero_routes
        self._cache = {}

    def get(self, hid):
        if hid not in self._cache:
            self._cache[hid] = _route_reward(
                hid, self.hero_routes.get(hid, []), self.sim)
        return self._cache[hid]

    def invalidate(self, hid):
        self._cache.pop(hid, None)

    def total_score(self):
        if not self.hero_routes:
            return 0
        return (sum(self.get(h) for h in self.hero_routes)
                - max(self.hero_routes) * HERO_COST)

    def reward_for_route(self, hid, route):
        return _route_reward(hid, route, self.sim)


def _sa_compute_delta(hero_routes, cache, move, sim):
    kind = move[0]
    old_max = max(hero_routes)

    if kind == 'relocate':
        _, src, idx, dst, pos = move
        sr = hero_routes.get(src, [])
        dr = hero_routes.get(dst, [])
        if not sr or idx >= len(sr):
            return 0.0, False
        obj = sr[idx]
        new_src = sr[:idx] + sr[idx+1:]
        new_dst = dr[:pos] + [obj] + dr[pos:]
        # obj must get its reward at new position
        if _obj_reward_in_route(dst, new_dst, obj, sim) == 0:
            return 0.0, False
        delta_r = (
            (cache.reward_for_route(src, new_src) - cache.get(src)) +
            (cache.reward_for_route(dst, new_dst) - cache.get(dst))
        )
        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
            delta_h = (new_max - old_max) * HERO_COST
        else:
            delta_h = 0
        return delta_r - delta_h, True

    elif kind == 'swap':
        _, ha, ia, hb, ib = move
        ra = hero_routes.get(ha, [])
        rb = hero_routes.get(hb, [])
        if ia >= len(ra) or ib >= len(rb):
            return 0.0, False
        obj_a, obj_b = ra[ia], rb[ib]
        new_ra = ra[:ia] + [obj_b] + ra[ia+1:]
        new_rb = rb[:ib] + [obj_a] + rb[ib+1:]
        # Both swapped objects must get their rewards
        if _obj_reward_in_route(ha, new_ra, obj_b, sim) == 0:
            return 0.0, False
        if _obj_reward_in_route(hb, new_rb, obj_a, sim) == 0:
            return 0.0, False
        delta_r = (
            (cache.reward_for_route(ha, new_ra) - cache.get(ha)) +
            (cache.reward_for_route(hb, new_rb) - cache.get(hb))
        )
        return delta_r, True

    elif kind == '2opt':
        _, hid, i, j = move
        route = hero_routes.get(hid, [])
        if j >= len(route) or i >= j:
            return 0.0, False
        new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
        return cache.reward_for_route(hid, new_route) - cache.get(hid), True

    return 0.0, False


def _sa_apply(hero_routes, cache, move):
    kind = move[0]
    if kind == 'relocate':
        _, src, idx, dst, pos = move
        obj = hero_routes[src].pop(idx)
        hero_routes[dst].insert(pos, obj)
        cache.invalidate(src); cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
    elif kind == 'swap':
        _, ha, ia, hb, ib = move
        hero_routes[ha][ia], hero_routes[hb][ib] = (
            hero_routes[hb][ib], hero_routes[ha][ia])
        cache.invalidate(ha); cache.invalidate(hb)
    elif kind == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j+1] = hero_routes[hid][i:j+1][::-1]
        cache.invalidate(hid)


def _sa_random_move(hero_routes, rng):
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None
    max_id = max(hero_ids)
    kind = rng.choice(['relocate', 'relocate', 'relocate',
                       'swap', 'swap', '2opt'])
    if kind == 'relocate':
        weights = [(hid / max_id) ** 2 for hid in hero_ids]
        total_w = sum(weights)
        r = rng.random() * total_w
        cumw, src = 0.0, hero_ids[-1]
        for hid, w in zip(hero_ids, weights):
            cumw += w
            if r <= cumw:
                src = hid; break
        low_ids = sorted([h for h in hero_ids if h != src])
        dst = rng.choice(low_ids[:max(1, len(low_ids) // 3 + 1)])
        sr = hero_routes[src]
        if sr:
            return ('relocate', src, rng.randrange(len(sr)),
                    dst, rng.randint(0, len(hero_routes[dst])))
    elif kind == 'swap':
        ha = rng.choice(hero_ids)
        hb = rng.choice([h for h in hero_ids if h != ha])
        ra, rb = hero_routes[ha], hero_routes[hb]
        if ra and rb:
            return ('swap', ha, rng.randrange(len(ra)),
                    hb, rng.randrange(len(rb)))
    elif kind == '2opt':
        hid = rng.choice(hero_ids)
        route = hero_routes[hid]
        if len(route) >= 3:
            i = rng.randrange(len(route) - 1)
            j = rng.randint(i + 1, min(i + 15, len(route) - 1))
            return ('2opt', hid, i, j)
    return None


def sa_phase(hero_routes, sim, n_iters=80_000, T_start=2000.0,
             T_end=0.5, seed=42, verbose=True):
    """
    SA with v1 acceptance criterion for relocate/swap:
    inserted/swapped objects must get their reward; net score delta drives acceptance.
    """
    rng = random.Random(seed)
    current = _copy_routes(hero_routes)
    cache = RewardCache(current, sim)
    current_score = cache.total_score()
    best = _copy_routes(current)
    best_score = current_score
    cooling = (T_end / T_start) ** (1.0 / n_iters)
    T = T_start
    accepted = improved = 0
    log_every = max(1, n_iters // 10)

    for it in range(n_iters):
        move = _sa_random_move(current, rng)
        if move is None:
            T *= cooling; continue
        delta, ok = _sa_compute_delta(current, cache, move, sim)
        if not ok:
            T *= cooling; continue
        if delta > 0 or rng.random() < math.exp(delta / T):
            _sa_apply(current, cache, move)
            current_score += delta
            accepted += 1
            if current_score > best_score:
                best = _copy_routes(current)
                best_score = current_score
                improved += 1
        T *= cooling
        if verbose and (it + 1) % log_every == 0:
            print(f"    iter {it+1:6d}/{n_iters}  T={T:7.2f}  "
                  f"best={best_score:,}  "
                  f"max_hero={max(best) if best else 0}  "
                  f"acc={100*accepted/(it+1):.1f}%  new_best={improved}")
    return best

# ─────────────────────────────────────────────────────────────────────────────
# Output + pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes):
    rows = [{"hero_id": hid, "object_id": obj}
            for hid in sorted(hero_routes)
            for obj in hero_routes[hid]]
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])


def _stats(hero_routes, sim, label):
    s = _total_score(hero_routes, sim)
    n_h = max(hero_routes) if hero_routes else 0
    lates = sum(1 for hid, r in hero_routes.items()
                for ss in sim.hero_journey(hid, r) if ss["reward"] == 0)
    print(f"  {label:16s}: score={s:>10,}  max_hero={n_h:3d}  late={lates}")
    return s


def solve(data_path="data/", out_path="solutions/submit.csv",
          sa_iters=80_000, sa_T0=2000.0, sa_Tend=0.5,
          seed=42, verbose=True):

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    print("\n[Phase 1] Greedy …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    _stats(hero_routes, sim, "Greedy")

    print("\n[Phase 2] Compression (v1 criterion + reorder + smallest-first) …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="C1")
    s2 = _stats(hero_routes, sim, "After C1")

    print(f"\n[Phase 3] SA ({sa_iters:,} iters) …")
    hero_routes = sa_phase(hero_routes, sim, n_iters=sa_iters,
                           T_start=sa_T0, T_end=sa_Tend,
                           seed=seed, verbose=verbose)
    s3 = _stats(hero_routes, sim, "After SA")

    print("\n[Phase 4] Final compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="C2")
    s4 = _stats(hero_routes, sim, "After C2")

    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    late_final = sum(1 for hid, r in hero_routes.items()
                     for s in sim.hero_journey(hid, r) if s["reward"] == 0)
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  On-time   : {len(submit)-late_final}  (late: {late_final})")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s4:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v8")
    ap.add_argument("--data",     default="data/")
    ap.add_argument("--out",      default="solutions/submit.csv")
    ap.add_argument("--sa-iters", type=int,   default=80_000)
    ap.add_argument("--sa-T0",    type=float, default=2000.0)
    ap.add_argument("--sa-Tend",  type=float, default=0.5)
    ap.add_argument("--seed",     type=int,   default=42)
    ap.add_argument("--quiet",    action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          sa_iters=args.sa_iters, sa_T0=args.sa_T0, sa_Tend=args.sa_Tend,
          seed=args.seed, verbose=not args.quiet)
