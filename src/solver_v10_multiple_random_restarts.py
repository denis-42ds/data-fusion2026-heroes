"""
solver.py — Heroes VRPTW solver v10
─────────────────────────────────────────────────────────────────────────────
Why all v2-v9 couldn't beat 282k:

  The greedy is fully deterministic — always produces the same 30-hero
  solution. SA then finds 0 improvements because the obj-reward gate blocks
  ALL moves involving day-6/7 objects (they can't get their reward in any
  foreign route slot). Compression stops at hero 27 with 7 lates every time.

  v1 got 282k with the same compression logic but a DIFFERENT greedy output
  (v1 likely had a different look-ahead or tie-breaking).

v10 strategy: Multiple Random Restarts
  Run N independent greedy+compression trials, each with a different random
  perturbation of the look-ahead score (Gaussian noise on the scoring key).
  This produces structurally different route packings — some will allow
  compression to proceed further than hero 27.
  Keep the best score across all trials.

  After selecting the best restart, run SA to polish (with score-delta, no
  obj-reward gate — SA is allowed to temporarily make objects late if it
  helps total score).

  Then final compression pass.
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py                         # 10 restarts, 40k SA iters
    python src/solver.py --restarts 20 --sa-iters 80000
"""

import argparse
import math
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
    return sum(_route_reward(h, r, sim) for h, r in hero_routes.items()) \
           - max(hero_routes) * HERO_COST

def _copy_routes(r):
    return {k: v[:] for k, v in r.items()}

def _count_lates(hero_routes, sim):
    return sum(1 for h, r in hero_routes.items()
               for s in sim.hero_journey(h, r) if s["reward"] == 0)

def _stats_str(hero_routes, sim):
    s = _total_score(hero_routes, sim)
    lates = _count_lates(hero_routes, sim)
    return f"score={s:,}  max_hero={max(hero_routes)}  late={lates}"

# ─────────────────────────────────────────────────────────────────────────────
# Greedy with random perturbation (noise on look-ahead)
# ─────────────────────────────────────────────────────────────────────────────

def _look_ahead(step, available, sim, hid, beam=25, noise=0.0, rng=None):
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    base = -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0
    if noise > 0 and rng:
        base += rng.gauss(0, noise)
    return base


def build_route(hid, available, sim, beam=40, noise=0.0, rng=None):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
    route = []
    while available:
        cands = [o for o in available
                 if state["day"] <= sim.obj_day[o] <= 7]
        if not cands:
            break
        if len(cands) > beam:
            cands = sorted(cands,
                           key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hid, state, o) for o in cands]
        reachable = [s for s in reachable
                     if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable,
                   key=lambda s: _look_ahead(s, available, sim, hid,
                                             noise=noise, rng=rng))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route


def greedy_phase(sim, beam=40, noise=0.0, seed=None, verbose=False):
    rng = random.Random(seed) if seed is not None else None
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, 101):
        if not available:
            break
        route = build_route(hid, available, sim, beam=beam,
                            noise=noise, rng=rng)
        if not route:
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d}: {len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Compression — exact v1 logic (always max_id victim, pure linear)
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
# SA — score-delta (no obj-reward gate; allows temporary lates if score +)
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    def __init__(self, hero_routes, sim):
        self.sim = sim
        self.hero_routes = hero_routes
        self._c = {}

    def get(self, hid):
        if hid not in self._c:
            self._c[hid] = _route_reward(
                hid, self.hero_routes.get(hid, []), self.sim)
        return self._c[hid]

    def inv(self, hid):
        self._c.pop(hid, None)

    def score(self):
        if not self.hero_routes:
            return 0
        return sum(self.get(h) for h in self.hero_routes) \
               - max(self.hero_routes) * HERO_COST

    def rr(self, hid, route):
        return _route_reward(hid, route, self.sim)


def _delta_and_move(hero_routes, cache, move, sim):
    k = move[0]
    old_max = max(hero_routes)

    if k == 'relocate':
        _, src, idx, dst, pos = move
        sr = hero_routes.get(src, [])
        dr = hero_routes.get(dst, [])
        if not sr or idx >= len(sr):
            return 0.0, False
        obj = sr[idx]
        new_src = sr[:idx] + sr[idx+1:]
        new_dst = dr[:pos] + [obj] + dr[pos:]
        delta_r = (cache.rr(src, new_src) - cache.get(src)) + \
                  (cache.rr(dst, new_dst) - cache.get(dst))
        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
            delta_h = (new_max - old_max) * HERO_COST
        else:
            delta_h = 0
        return delta_r - delta_h, True

    elif k == 'swap':
        _, ha, ia, hb, ib = move
        ra = hero_routes.get(ha, [])
        rb = hero_routes.get(hb, [])
        if ia >= len(ra) or ib >= len(rb):
            return 0.0, False
        new_ra = ra[:ia] + [rb[ib]] + ra[ia+1:]
        new_rb = rb[:ib] + [ra[ia]] + rb[ib+1:]
        delta_r = (cache.rr(ha, new_ra) - cache.get(ha)) + \
                  (cache.rr(hb, new_rb) - cache.get(hb))
        return delta_r, True

    elif k == '2opt':
        _, hid, i, j = move
        route = hero_routes.get(hid, [])
        if j >= len(route) or i >= j:
            return 0.0, False
        new_r = route[:i] + route[i:j+1][::-1] + route[j+1:]
        return cache.rr(hid, new_r) - cache.get(hid), True

    return 0.0, False


def _apply_sa(hero_routes, cache, move):
    k = move[0]
    if k == 'relocate':
        _, src, idx, dst, pos = move
        obj = hero_routes[src].pop(idx)
        hero_routes[dst].insert(pos, obj)
        cache.inv(src); cache.inv(dst)
        if not hero_routes[src]:
            del hero_routes[src]
    elif k == 'swap':
        _, ha, ia, hb, ib = move
        hero_routes[ha][ia], hero_routes[hb][ib] = \
            hero_routes[hb][ib], hero_routes[ha][ia]
        cache.inv(ha); cache.inv(hb)
    elif k == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j+1] = hero_routes[hid][i:j+1][::-1]
        cache.inv(hid)


def _rand_move(hero_routes, rng):
    ids = list(hero_routes.keys())
    if len(ids) < 2:
        return None
    max_id = max(ids)
    k = rng.choice(['relocate', 'relocate', 'relocate', 'swap', 'swap', '2opt'])
    if k == 'relocate':
        weights = [(h / max_id) ** 2 for h in ids]
        tw = sum(weights)
        r = rng.random() * tw
        cum, src = 0.0, ids[-1]
        for h, w in zip(ids, weights):
            cum += w
            if r <= cum:
                src = h; break
        lows = sorted(h for h in ids if h != src)
        if not lows:
            return None
        dst = rng.choice(lows[:max(1, len(lows) // 3 + 1)])
        sr = hero_routes[src]
        if sr:
            return ('relocate', src, rng.randrange(len(sr)),
                    dst, rng.randint(0, len(hero_routes[dst])))
    elif k == 'swap':
        ha = rng.choice(ids)
        hb = rng.choice([h for h in ids if h != ha])
        ra, rb = hero_routes[ha], hero_routes[hb]
        if ra and rb:
            return ('swap', ha, rng.randrange(len(ra)),
                    hb, rng.randrange(len(rb)))
    elif k == '2opt':
        hid = rng.choice(ids)
        r = hero_routes[hid]
        if len(r) >= 3:
            i = rng.randrange(len(r) - 1)
            j = rng.randint(i + 1, min(i + 15, len(r) - 1))
            return ('2opt', hid, i, j)
    return None


def sa_phase(hero_routes, sim, n_iters=40_000, T_start=1500.0,
             T_end=0.5, seed=42, verbose=False):
    rng = random.Random(seed)
    cur = _copy_routes(hero_routes)
    cache = RewardCache(cur, sim)
    cur_score = cache.score()
    best = _copy_routes(cur)
    best_score = cur_score
    cooling = (T_end / T_start) ** (1.0 / max(1, n_iters))
    T = T_start
    acc = imp = 0
    log_every = max(1, n_iters // 5)

    for it in range(n_iters):
        move = _rand_move(cur, rng)
        if move is None:
            T *= cooling; continue
        d, ok = _delta_and_move(cur, cache, move, sim)
        if not ok:
            T *= cooling; continue
        if d > 0 or rng.random() < math.exp(d / T):
            _apply_sa(cur, cache, move)
            cur_score += d
            acc += 1
            if cur_score > best_score:
                best = _copy_routes(cur)
                best_score = cur_score
                imp += 1
        T *= cooling
        if verbose and (it + 1) % log_every == 0:
            print(f"      SA {it+1:6d}/{n_iters}  T={T:7.2f}  "
                  f"best={best_score:,}  max_hero={max(best) if best else 0}  "
                  f"imp={imp}")
    return best

# ─────────────────────────────────────────────────────────────────────────────
# Single trial: greedy(noise) → compress → SA → compress
# ─────────────────────────────────────────────────────────────────────────────

def run_trial(sim, noise, gseed, sa_iters, sa_seed, verbose=False):
    hr = greedy_phase(sim, beam=40, noise=noise, seed=gseed)
    hr = compression_phase(hr, sim, verbose=verbose, tag=f"  C(g{gseed})")
    if sa_iters > 0:
        hr = sa_phase(hr, sim, n_iters=sa_iters, seed=sa_seed, verbose=verbose)
        hr = compression_phase(hr, sim, verbose=False)
    return hr

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes):
    return pd.DataFrame(
        [{"hero_id": h, "object_id": o}
         for h in sorted(hero_routes) for o in hero_routes[h]],
        columns=["hero_id", "object_id"])


def solve(data_path="data/", out_path="solutions/submit.csv",
          restarts=10, noise=5.0,
          sa_iters=40_000,
          base_seed=42, verbose=True):

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    # Trial 0: deterministic (noise=0) — always reproduce v1-style result
    print(f"\n[Restart 0/det] greedy(no noise) + compress + SA + compress …")
    best_routes = run_trial(sim, noise=0.0, gseed=None,
                            sa_iters=sa_iters, sa_seed=base_seed, verbose=True)
    best_score = _total_score(best_routes, sim)
    print(f"  → {_stats_str(best_routes, sim)}")

    # Trials 1..restarts: with random noise
    for trial in range(1, restarts + 1):
        gseed = base_seed + trial
        sseed = base_seed + 1000 + trial
        print(f"\n[Restart {trial}/{restarts}] seed={gseed} noise={noise} …")
        hr = run_trial(sim, noise=noise, gseed=gseed,
                       sa_iters=sa_iters, sa_seed=sseed, verbose=False)
        s = _total_score(hr, sim)
        print(f"  → {_stats_str(hr, sim)}")
        if s > best_score:
            best_score = s
            best_routes = hr
            print(f"  ★ New best!")

    # Final polish on best solution
    print(f"\n[Final polish] SA on best solution …")
    best_routes = sa_phase(best_routes, sim, n_iters=sa_iters,
                           T_start=1500, T_end=0.5,
                           seed=base_seed + 9999, verbose=True)
    best_routes = compression_phase(best_routes, sim, verbose=True, tag="Cfinal")

    # Report
    s_final = _total_score(best_routes, sim)
    n_h = max(best_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in best_routes.items())
    lates = _count_lates(best_routes, sim)
    submit = routes_to_df(best_routes)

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
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v10")
    ap.add_argument("--data",      default="data/")
    ap.add_argument("--out",       default="solutions/submit.csv")
    ap.add_argument("--restarts",  type=int,   default=10,
                    help="Number of random restarts (default 10)")
    ap.add_argument("--noise",     type=float, default=5.0,
                    help="Std of Gaussian noise on look-ahead score (default 5.0)")
    ap.add_argument("--sa-iters",  type=int,   default=40_000,
                    help="SA iterations per trial (default 40k)")
    ap.add_argument("--seed",      type=int,   default=42)
    ap.add_argument("--quiet",     action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          restarts=args.restarts, noise=args.noise,
          sa_iters=args.sa_iters,
          base_seed=args.seed, verbose=not args.quiet)
