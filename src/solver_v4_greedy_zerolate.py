"""
solver.py — Heroes VRPTW solver v4
─────────────────────────────────────────────────────────────────────────────
Root cause of v2/v3 regressions:
  _compute_delta only checked reward of the *moved* object, not the cascade
  timing effect on every other object in the modified route. SA happily
  accepted moves that gained +500 on the relocated object while silently
  making 1–2 route neighbours late (−500 each) → net loss.

v4 fixes:
  1. Greedy phase (v1, unchanged) — produces 0 late visits as a starting point.

  2. Strict feasibility check in SA:
       A move is feasible iff EVERY object in EVERY modified route is still
       on-time after the move. Zero tolerance for new late visits.
       Helper: _all_ontime(hid, route, sim)

  3. Hero-cost-correct delta (v3 RewardCache, kept).

  4. SA move bias: heavily favour relocate FROM high-id heroes TO low-id
     heroes. The only goal of SA here is to reduce max_hero_id while keeping
     every visit on-time. Each eliminated hero saves 2 500 pts.

  5. Repair pass before SA: removes any late visits left by greedy
     (shouldn't exist, but added as a safety net).

  6. Compression phase (unchanged).

Expected: 0 late visits, max_hero closer to 20, score > 282 000.
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py
    python src/solver.py --sa-iters 120000 --seed 7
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

def _all_ontime(hid: int, route: list, sim: HeroesSimulator) -> bool:
    """True iff every object in route gets its reward (no late visits)."""
    return all(s["reward"] > 0 for s in sim.hero_journey(hid, route))

def _total_score(hero_routes: dict, sim: HeroesSimulator) -> int:
    if not hero_routes:
        return 0
    total_r = sum(_route_reward(hid, r, sim) for hid, r in hero_routes.items())
    return total_r - max(hero_routes) * HERO_COST

def _copy_routes(hero_routes: dict) -> dict:
    return {k: v[:] for k, v in hero_routes.items()}

def _obj_reward_in_route(hid: int, route: list, obj: int,
                         sim: HeroesSimulator) -> int:
    for s in sim.hero_journey(hid, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0

# ─────────────────────────────────────────────────────────────────────────────
# Reward cache
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    def __init__(self, hero_routes: dict, sim: HeroesSimulator):
        self.sim = sim
        self.hero_routes = hero_routes
        self._cache: dict[int, int] = {}

    def get(self, hid: int) -> int:
        if hid not in self._cache:
            self._cache[hid] = _route_reward(hid, self.hero_routes.get(hid, []), self.sim)
        return self._cache[hid]

    def invalidate(self, hid: int):
        self._cache.pop(hid, None)

    def total_score(self) -> int:
        if not self.hero_routes:
            return 0
        return sum(self.get(h) for h in self.hero_routes) - max(self.hero_routes) * HERO_COST

    def reward_for_route(self, hid: int, route: list) -> int:
        return _route_reward(hid, route, self.sim)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Greedy sequential construction (v1)
# ─────────────────────────────────────────────────────────────────────────────

def _look_ahead_score(step: dict, available: set, sim: HeroesSimulator,
                      hid: int, beam: int = 25) -> float:
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted(
        [o for o in available if o != step["obj"]],
        key=lambda o: sim.get_dist(step["obj"], o)
    )[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0

def build_hero_route(hid: int, available: set, sim: HeroesSimulator,
                     beam: int = 40) -> list:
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

def greedy_phase(sim: HeroesSimulator, beam: int = 40,
                 verbose: bool = True) -> dict:
    available = set(sim.obj_day.keys())
    hero_routes: dict = {}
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
# Repair pass — remove late visits (safety net)
# ─────────────────────────────────────────────────────────────────────────────

def repair_lates(hero_routes: dict, sim: HeroesSimulator,
                 verbose: bool = True) -> dict:
    """Drop any late-arriving object from every route."""
    removed = 0
    for hid in list(hero_routes.keys()):
        journey = sim.hero_journey(hid, hero_routes[hid])
        clean = [s["obj"] for s in journey if s["reward"] > 0]
        if len(clean) < len(hero_routes[hid]):
            removed += len(hero_routes[hid]) - len(clean)
            hero_routes[hid] = clean
        if not hero_routes[hid]:
            del hero_routes[hid]
    if verbose and removed:
        print(f"  Repair: removed {removed} late visit(s).")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Simulated Annealing (strict no-new-lates feasibility)
# ─────────────────────────────────────────────────────────────────────────────

def _delta_relocate(hero_routes, cache, src, idx, dst, pos, sim):
    """relocate obj from src[idx] → dst at pos.  Returns (delta, feasible)."""
    src_route = hero_routes[src]
    dst_route = hero_routes[dst]
    if idx >= len(src_route):
        return 0.0, False

    obj = src_route[idx]
    new_src = src_route[:idx] + src_route[idx + 1:]
    new_dst = dst_route[:pos] + [obj] + dst_route[pos:]

    # ── Strict: every object in modified routes must be on-time ──────────────
    # new_src may be empty → trivially ok
    if new_src and not _all_ontime(src, new_src, sim):
        return 0.0, False
    if not _all_ontime(dst, new_dst, sim):
        return 0.0, False

    r_src_old = cache.get(src)
    r_dst_old = cache.get(dst)
    r_src_new = cache.reward_for_route(src, new_src)
    r_dst_new = cache.reward_for_route(dst, new_dst)
    delta_r = (r_src_new - r_src_old) + (r_dst_new - r_dst_old)

    # Hero cost: src might become empty and be the current max
    old_max = max(hero_routes)
    if not new_src and src == old_max:
        remaining = [h for h in hero_routes if h != src]
        new_max = max(remaining) if remaining else 0
        delta_heroes = (new_max - old_max) * HERO_COST   # negative → savings
    else:
        delta_heroes = 0

    return delta_r - delta_heroes, True


def _delta_swap(hero_routes, cache, ha, ia, hb, ib, sim):
    ra, rb = hero_routes[ha], hero_routes[hb]
    if ia >= len(ra) or ib >= len(rb):
        return 0.0, False

    new_ra = ra[:ia] + [rb[ib]] + ra[ia + 1:]
    new_rb = rb[:ib] + [ra[ia]] + rb[ib + 1:]

    if not _all_ontime(ha, new_ra, sim):
        return 0.0, False
    if not _all_ontime(hb, new_rb, sim):
        return 0.0, False

    delta_r = (
        (cache.reward_for_route(ha, new_ra) - cache.get(ha)) +
        (cache.reward_for_route(hb, new_rb) - cache.get(hb))
    )
    return delta_r, True


def _delta_oropt2(hero_routes, cache, src, idx, dst, pos, sim):
    src_route = hero_routes[src]
    dst_route = hero_routes[dst]
    if idx + 1 >= len(src_route):
        return 0.0, False

    pair = src_route[idx:idx + 2]
    new_src = src_route[:idx] + src_route[idx + 2:]
    new_dst = dst_route[:pos] + pair + dst_route[pos:]

    if new_src and not _all_ontime(src, new_src, sim):
        return 0.0, False
    if not _all_ontime(dst, new_dst, sim):
        return 0.0, False

    r_src_old = cache.get(src)
    r_dst_old = cache.get(dst)
    r_src_new = cache.reward_for_route(src, new_src)
    r_dst_new = cache.reward_for_route(dst, new_dst)
    delta_r = (r_src_new - r_src_old) + (r_dst_new - r_dst_old)

    old_max = max(hero_routes)
    if not new_src and src == old_max:
        remaining = [h for h in hero_routes if h != src]
        new_max = max(remaining) if remaining else 0
        delta_heroes = (new_max - old_max) * HERO_COST
    else:
        delta_heroes = 0

    return delta_r - delta_heroes, True


def _delta_2opt(hero_routes, cache, hid, i, j, sim):
    route = hero_routes[hid]
    if j >= len(route) or i >= j:
        return 0.0, False
    new_route = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
    if not _all_ontime(hid, new_route, sim):
        return 0.0, False
    delta_r = cache.reward_for_route(hid, new_route) - cache.get(hid)
    return delta_r, True


def _apply_move(hero_routes: dict, cache: RewardCache, move: tuple):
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
    elif kind == 'oropt2':
        _, src, idx, dst, pos = move
        pair = hero_routes[src][idx:idx + 2]
        del hero_routes[src][idx:idx + 2]
        for k, o in enumerate(pair):
            hero_routes[dst].insert(pos + k, o)
        cache.invalidate(src); cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
    elif kind == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j + 1] = hero_routes[hid][i:j + 1][::-1]
        cache.invalidate(hid)


def _random_move(hero_routes: dict, rng: random.Random) -> tuple | None:
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None

    max_id = max(hero_ids)
    kind = rng.choice(['relocate', 'relocate', 'relocate', 'swap', 'oropt2', '2opt'])

    if kind in ('relocate', 'oropt2'):
        # src biased towards HIGH-id heroes — the ones we want to shrink
        weights = [(hid / max_id) ** 2 for hid in hero_ids]
        total_w = sum(weights)
        r = rng.random() * total_w
        cumw, src = 0.0, hero_ids[-1]
        for hid, w in zip(hero_ids, weights):
            cumw += w
            if r <= cumw:
                src = hid
                break
        # dst biased towards LOW-id heroes — pack them fuller
        low_ids = [h for h in hero_ids if h != src]
        low_ids.sort()
        dst = rng.choice(low_ids[:max(1, len(low_ids) // 3 + 1)])

        src_r = hero_routes[src]
        dst_r = hero_routes[dst]
        if kind == 'relocate' and src_r:
            return ('relocate', src, rng.randrange(len(src_r)),
                    dst, rng.randint(0, len(dst_r)))
        elif kind == 'oropt2' and len(src_r) >= 2:
            return ('oropt2', src, rng.randrange(len(src_r) - 1),
                    dst, rng.randint(0, len(dst_r)))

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


def sa_phase(hero_routes: dict, sim: HeroesSimulator,
             n_iters: int = 80_000,
             T_start: float = 3000.0,
             T_end:   float = 0.5,
             seed:    int = 42,
             verbose: bool = True) -> dict:
    """
    SA with strict no-new-lates feasibility.
    Every accepted state is guaranteed to have 0 late visits.
    Best seen solution is always returned.
    """
    rng = random.Random(seed)
    current = _copy_routes(hero_routes)
    cache = RewardCache(current, sim)
    current_score = cache.total_score()

    best = _copy_routes(current)
    best_score = current_score

    cooling = (T_end / T_start) ** (1.0 / n_iters)
    T = T_start
    accepted = improved = skipped = 0
    log_every = max(1, n_iters // 10)

    for it in range(n_iters):
        move = _random_move(current, rng)
        if move is None:
            T *= cooling
            continue

        kind = move[0]
        if kind == 'relocate':
            delta, ok = _delta_relocate(current, cache, *move[1:], sim)
        elif kind == 'swap':
            delta, ok = _delta_swap(current, cache, *move[1:], sim)
        elif kind == 'oropt2':
            delta, ok = _delta_oropt2(current, cache, *move[1:], sim)
        elif kind == '2opt':
            delta, ok = _delta_2opt(current, cache, *move[1:], sim)
        else:
            T *= cooling
            continue

        if not ok:
            skipped += 1
            T *= cooling
            continue

        if delta > 0 or rng.random() < math.exp(delta / T):
            _apply_move(current, cache, move)
            current_score += delta
            accepted += 1
            if current_score > best_score:
                best = _copy_routes(current)
                best_score = current_score
                improved += 1

        T *= cooling

        if verbose and (it + 1) % log_every == 0:
            n_heroes = max(current) if current else 0
            print(f"    iter {it+1:6d}/{n_iters}  T={T:7.2f}  "
                  f"cur={current_score:,}  best={best_score:,}  "
                  f"acc={100*accepted/(it+1):.1f}%  "
                  f"best_max_hero={max(best) if best else 0}  "
                  f"new_best={improved}")

    return best

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Hero compression (strict: no new lates allowed)
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes: dict, sim: HeroesSimulator,
                      verbose: bool = True) -> dict:
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim = hero_routes[max_id][:]
        temp = _copy_routes(hero_routes)
        absorbed_all = True

        for obj in victim:
            best_delta, best_hid, best_pos = -1, None, None
            for hid in sorted(temp.keys()):
                if hid == max_id:
                    continue
                cur_r = _route_reward(hid, temp[hid], sim)
                for pos in range(len(temp[hid]) + 1):
                    new_route = temp[hid][:pos] + [obj] + temp[hid][pos:]
                    # Strict: entire new route must be on-time
                    if not _all_ontime(hid, new_route, sim):
                        continue
                    new_r = _route_reward(hid, new_route, sim)
                    delta = new_r - cur_r
                    if delta > best_delta:
                        best_delta, best_hid, best_pos = delta, hid, pos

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
                    print(f"  Eliminated hero {max_id} → max {max(hero_routes)} "
                          f"| Δ {new_s - old_s:+,}")

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Output + pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes: dict) -> pd.DataFrame:
    rows = [{"hero_id": hid, "object_id": obj}
            for hid in sorted(hero_routes)
            for obj in hero_routes[hid]]
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])


def solve(data_path: str = "data/",
          out_path:  str = "solutions/submit.csv",
          sa_iters:  int = 80_000,
          sa_T0:     float = 3000.0,
          sa_Tend:   float = 0.5,
          seed:      int = 42,
          verbose:   bool = True) -> pd.DataFrame:

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    print("\n[Phase 1] Greedy sequential construction …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Greedy  : {s1:>10,}  (max hero {max(hero_routes)})")

    print("\n[Repair] Removing any late visits …")
    hero_routes = repair_lates(hero_routes, sim, verbose=verbose)

    print(f"\n[Phase 2] Simulated Annealing ({sa_iters:,} iters, strict no-lates) …")
    hero_routes = sa_phase(hero_routes, sim,
                           n_iters=sa_iters, T_start=sa_T0, T_end=sa_Tend,
                           seed=seed, verbose=verbose)
    s2 = _total_score(hero_routes, sim)
    lates_sa = sum(
        1 for hid, r in hero_routes.items()
        for s in sim.hero_journey(hid, r) if s["reward"] == 0
    )
    print(f"\n  After SA: {s2:>10,}  (max hero {max(hero_routes)})  "
          f"Δ {s2-s1:+,}  late={lates_sa}")

    print("\n[Phase 3] Hero compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose)
    s3 = _total_score(hero_routes, sim)
    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    late_final = sum(
        1 for hid, r in hero_routes.items()
        for s in sim.hero_journey(hid, r) if s["reward"] == 0
    )
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  On-time   : {len(submit) - late_final}  (late: {late_final})")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s3:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v4")
    ap.add_argument("--data",     default="data/",                help="Data directory")
    ap.add_argument("--out",      default="solutions/submit.csv", help="Output CSV path")
    ap.add_argument("--sa-iters", type=int,   default=80_000,     help="SA iterations (default 80k)")
    ap.add_argument("--sa-T0",    type=float, default=3000.0,     help="SA initial temperature")
    ap.add_argument("--sa-Tend",  type=float, default=0.5,        help="SA final temperature")
    ap.add_argument("--seed",     type=int,   default=42,         help="Random seed")
    ap.add_argument("--quiet",    action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          sa_iters=args.sa_iters, sa_T0=args.sa_T0, sa_Tend=args.sa_Tend,
          seed=args.seed, verbose=not args.quiet)
