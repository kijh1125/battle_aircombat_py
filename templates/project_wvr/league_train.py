from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

import arena
from aircombat_gym.wvr import obs as O
from aircombat_gym.wvr.engagement import MUZZLE_MS

HERE = pathlib.Path(__file__).resolve().parent
FT_PER_M = 1.0 / 0.3048
KT_PER_MS = 1.0 / 0.514444
MAX_DH_RAD = math.radians(30.0)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _arg(name: str):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


# Load design folder modules before defining trainer
CFG = arena.load_config(_arg("--config"))
_given = _arg("--design")
DESIGN = arena.team_path(dict(CFG, red=_given) if _given else CFG, "red")
if isinstance(DESIGN, str) or not (DESIGN / "policy.py").exists():
    raise SystemExit(f"Invalid --design folder: {DESIGN}")

sys.path.insert(0, str(DESIGN))
from policy import Policy  # noqa: E402
from wrappers import ACTION_MODE, RewardFunction, Shaped, State  # noqa: E402


# =============================================================================
# Built-in Boss Bots (sparring partners for league training)
# =============================================================================

def _parse_geom(obs):
    d = O.unpack(obs)
    dx = d["opp_x"] - d["own_x"]
    dy = d["opp_y"] - d["own_y"]
    dz = d["opp_h"] - d["own_h"]
    r = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
    dvx = d["opp_vx"] - d["own_vx"]
    dvy = d["opp_vy"] - d["own_vy"]
    own_v_kt = math.sqrt(d["own_vx"] ** 2 + d["own_vy"] ** 2 + d["own_vz"] ** 2) * KT_PER_MS
    opp_v_kt = math.sqrt(d["opp_vx"] ** 2 + d["opp_vy"] ** 2 + d["opp_vz"] ** 2) * KT_PER_MS
    los = math.atan2(dx, dy)
    ata = _wrap(los - d["own_psi"])
    tof = min(r / MUZZLE_MS, 2.5)
    lead = _wrap(math.atan2(dx + dvx * tof, dy + dvy * tof) - d["own_psi"])
    alt_ft = d["own_h"] * FT_PER_M
    return d, r, own_v_kt, opp_v_kt, ata, lead, alt_ft


def _boss_hunter(obs) -> np.ndarray:
    """Aggressive precision lead tracker with speed matching."""
    d, r, own_v, opp_v, ata, lead, alt_ft = _parse_geom(obs)
    if abs(alt_ft - 20_000.0) > 650.0 or own_v < 245.0:
        return np.array([0.0, 1.0], dtype=np.float32)
    h_cmd = _clip((lead - 0.10 * d["own_r"]) / MAX_DH_RAD)
    target_v = 480.0 if r > 1800.0 else _clip(opp_v + (r - 650.0) * 0.14, 300.0, 560.0)
    s_cmd = _clip((target_v - own_v) / 20.0)
    return np.array([h_cmd, s_cmd], dtype=np.float32)


def _boss_rate(obs) -> np.ndarray:
    """Corner-speed turn-rate specialist that offsets head-on merges."""
    d, r, own_v, opp_v, ata, lead, alt_ft = _parse_geom(obs)
    if abs(alt_ft - 20_000.0) > 650.0 or own_v < 250.0:
        return np.array([0.0, 1.0], dtype=np.float32)
    # Offset merge to avoid head-on trade, then pull maximum sustained turn
    if 1200.0 < r < 3500.0 and abs(ata) < math.radians(20.0):
        offset = math.radians(25.0) if ata >= 0.0 else -math.radians(25.0)
        h_cmd = _clip((ata + offset) / MAX_DH_RAD)
    else:
        h_cmd = _clip(lead / MAX_DH_RAD)
    target_v = 385.0 if abs(lead) > math.radians(35.0) else _clip(opp_v + 20.0, 340.0, 500.0)
    s_cmd = _clip((target_v - own_v) / 20.0)
    return np.array([h_cmd, s_cmd], dtype=np.float32)


def _boss_jinker(obs) -> np.ndarray:
    """Defensive lock-breaker that snaps locks and counter-attacks."""
    d, r, own_v, opp_v, ata, lead, alt_ft = _parse_geom(obs)
    if abs(alt_ft - 20_000.0) > 650.0 or own_v < 245.0:
        return np.array([0.0, 1.0], dtype=np.float32)
    if d["opp_in_wez"] > 0.5 and d["opp_track_time"] >= 0.50:
        turn_dir = (-1.0 if ata >= 0.0 else 1.0) if abs(ata) < math.radians(85.0) else (1.0 if ata >= 0.0 else -1.0)
        target_v = 310.0 if r < 600.0 else 410.0
        return np.array([turn_dir, _clip((target_v - own_v) / 20.0)], dtype=np.float32)
    h_cmd = _clip((lead - 0.10 * d["own_r"]) / MAX_DH_RAD)
    target_v = _clip(opp_v + (r - 700.0) * 0.12, 310.0, 540.0)
    return np.array([h_cmd, _clip((target_v - own_v) / 20.0)], dtype=np.float32)


def make_builtin_bosses() -> list[arena.Team]:
    return [
        arena.Team("boss_hunter", act=_boss_hunter, mode="continuous", note="lead hunter"),
        arena.Team("boss_rate", act=_boss_rate, mode="continuous", note="rate fighter"),
        arena.Team("boss_jinker", act=_boss_jinker, mode="continuous", note="lock-breaker"),
    ]


# =============================================================================
# PFSP League Environment
# =============================================================================

class LeagueArenaEnv(arena.ArenaEnv):
    """Samples opponents via Prioritized Fictitious Self-Play (PFSP)."""

    def __init__(self, start: dict, opponents: list[arena.Team], *,
                 swap_seats=True, altitude_band_ft=1000.0,
                 action_mode="continuous", seed=None):
        self.opponents = list(opponents)
        self.ema_win = {t.name: 0.5 for t in self.opponents}
        self._current_opp = self.opponents[0]
        self._pick_rng = np.random.default_rng(None if seed is None else seed + 777)
        super().__init__(
            start, self.opponents[0],
            swap_seats=swap_seats,
            altitude_band_ft=altitude_band_ft,
            action_mode=action_mode,
            seed=seed,
        )

    def sample(self, rng):
        # Prioritize opponents with lower win rate
        weights = np.array(
            [(1.25 - self.ema_win[t.name]) ** 1.2 for t in self.opponents],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        idx = int(self._pick_rng.choice(len(self.opponents), p=probs))
        self._current_opp = self.opponents[idx]
        self.opponent = self._current_opp
        return super().sample(rng)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            won = 1.0 if info.get("won") else 0.0
            name = self._current_opp.name
            self.ema_win[name] = 0.90 * self.ema_win[name] + 0.10 * won
        return obs, reward, terminated, truncated, info


def evaluate_pool(act, start: dict, opponents: list[arena.Team],
                  altitude_band_ft: float, swap: bool,
                  n_per_opp: int, seed0: int = 900_000) -> dict:
    per_opp = {}
    total_kills, total_n, kill_ts = 0, 0, []
    seats = arena.SIDES if swap else ("red",)

    for opp in opponents:
        env = arena.ArenaEnv(
            start, opp,
            swap_seats=swap,
            altitude_band_ft=altitude_band_ft,
            decide_on_health=True,
            action_mode=ACTION_MODE,
        )
        kills, played = 0, 0
        half = max(1, n_per_opp // len(seats))
        for seat in seats:
            for i in range(half):
                obs, _ = env.reset(seed=seed0 + i, options={"seat": seat})
                while True:
                    obs, _, term, trunc, info = env.step(act(obs))
                    if term or trunc:
                        played += 1
                        if info.get("won"):
                            kills += 1
                            kill_ts.append(info["t"])
                        break
        per_opp[opp.name] = (kills, played)
        total_kills += kills
        total_n += played

    min_rate = min(k / max(n, 1) for k, n in per_opp.values())
    mean_t = sum(kill_ts) / len(kill_ts) if kill_ts else 999.0
    return dict(
        kills=total_kills,
        n=total_n,
        rate=total_kills / max(total_n, 1),
        min_rate=min_rate,
        t_kill=mean_t,
        per_opp=per_opp,
    )


def build_opponents(extra_entries: list[str], include_defaults: bool) -> list[arena.Team]:
    pool: list[arena.Team] = []
    if include_defaults:
        pool.append(arena.load_team("ace"))
        pool.append(arena.load_team("lead"))
        pool.extend(make_builtin_bosses())
    for entry in extra_entries:
        p = arena.team_path(dict(CFG, blue=entry), "blue")
        pool.append(arena.load_team(p))
    if not pool:
        raise SystemExit("Opponent pool is empty.")
    return pool


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--design", default=None)
    ap.add_argument("--opponents", nargs="*", default=[],
                    help="Extra opponent folders or scripted names (e.g. players/v1 players/friend)")
    ap.add_argument("--no-default-pool", action="store_true",
                    help="Train only against --opponents")
    ap.add_argument("--resume", default=None,
                    help="Path to existing policy_net.zip to continue training from")
    ap.add_argument("--lr", type=float, default=1.5e-4,
                    help="Learning rate when using --resume")
    ap.add_argument("--steps", type=int, default=Policy.TOTAL_STEPS)
    ap.add_argument("--val-every", dest="val_every", type=int, default=25_000)
    ap.add_argument("--val-per-opp", type=int, default=10,
                    help="Validation games per opponent (even number for swap_seats)")
    ap.add_argument("--expand-rand", action="store_true",
                    help="Widen training initial randomization for better generalization")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="_league")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args(argv)

    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    swap = bool(CFG["swap_seats"])
    alt_band = float(CFG["altitude_band_ft"] or 1000.0)

    train_start = json.loads(json.dumps(CFG["start"]))
    if args.expand_rand:
        rz = train_start.setdefault("randomize", {})
        rz["position_m"] = max(float(rz.get("position_m", 0)), 1500.0)
        rz["heading_deg"] = max(float(rz.get("heading_deg", 0)), 40.0)
        rz["speed_frac"] = max(float(rz.get("speed_frac", 0)), 0.15)

    opponents = build_opponents(args.opponents, not args.no_default_pool)

    def make_env(seed=None, shaped=True):
        env = LeagueArenaEnv(
            train_start, opponents,
            swap_seats=swap,
            altitude_band_ft=alt_band,
            action_mode=ACTION_MODE,
            seed=seed,
        )
        return Shaped(env, State(), RewardFunction()) if shaped else env

    out = pathlib.Path(args.out) / DESIGN.name / f"s{args.seed}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    if args.resume:
        env = Monitor(make_env(args.seed))
        lr_val = args.lr
        model = SAC.load(
            args.resume,
            env=env,
            device=device,
            custom_objects={
                "learning_rate": lr_val,
                "lr_schedule": lambda _: lr_val,
            },
        )
    else:
        model = Policy.make_learner(make_env, args.seed, device)

    training_policy = Policy(model=model)
    opp_names = ", ".join(t.name for t in opponents)
    print(f"=== LEAGUE: {DESIGN.name} vs [{opp_names}] ===")
    print(f"=== seed {args.seed} / {training_policy} / {args.steps:,} steps / {device} ===",
          flush=True)

    best_score = (-1.0, -1.0, -1e9)
    t0 = time.time()
    rounds = max(1, args.steps // args.val_every)

    for i in range(1, rounds + 1):
        model.learn(total_timesteps=args.val_every, reset_num_timesteps=False, progress_bar=False)
        m = evaluate_pool(
            training_policy.act, CFG["start"], opponents,
            alt_band, swap, args.val_per_opp,
        )

        # Rank by: overall win rate -> worst-case opponent win rate -> faster kill
        current_score = (round(m["rate"], 4), round(m["min_rate"], 4), -m["t_kill"])
        marker = ""
        if current_score > best_score:
            best_score = current_score
            model.save(out / "policy_net")
            marker = " *BEST*"

        detail = " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in m["per_opp"].items())
        print(
            f"  {i * args.val_every:>9,} steps | {m['kills']:>2}/{m['n']} ({m['rate']*100:5.1f}%) "
            f"| {detail} | {(time.time() - t0)/60:.1f}m{marker}",
            flush=True,
        )

    result = dict(
        design=DESIGN.name,
        opponents=[t.name for t in opponents],
        seed=args.seed,
        policy=str(training_policy),
        steps=rounds * args.val_every,
        best_rate=best_score[0],
        best_min_rate=best_score[1],
        minutes=round((time.time() - t0) / 60, 1),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"\nSaved best -> {out / 'policy_net.zip'} (overall {best_score[0]*100:.1f}%, min {best_score[1]*100:.1f}%)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())