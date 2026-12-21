"""240-Game Unseen-Seed Stress Test for Aircombat WVR Models.

Evaluates a target player (default: players/my_ace_v6) across 6 core opponents
(40 unseen random seeds each: 20 red + 20 blue = 240 total engagements).
Tracks altitude-band DQs, max altitude margin, side symmetry, kill times,
95% confidence intervals, and Bo1 tournament survival/championship odds.

Run inside templates/project_wvr:
  python stress_test_240.py
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import arena
from aircombat_gym.wvr import obs as O

HERE = pathlib.Path(__file__).resolve().parent
FT_PER_M = 1.0 / 0.3048

DEFAULT_OPPONENTS = [
    "players/policy_01_share",
    "lead",
    "ace",
    "pursuit",
    "circler",
    "players/policy_02_share",
]

TIER1_CORE = {"policy_01_share", "lead", "ace"}
OFFICIAL_4 = {"policy_01_share", "lead", "ace", "policy_02_share"}


def wilson_ci_95(successes: float, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (returns percentage tuple)."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.96
    p = max(0.0, min(1.0, successes / n))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def make_expanded_start(base_start: dict) -> dict:
    s = json.loads(json.dumps(base_start))
    rz = s.setdefault("randomize", {})
    rz["position_m"] = max(float(rz.get("position_m", 0)), 1500.0)
    rz["heading_deg"] = max(float(rz.get("heading_deg", 0)), 40.0)
    rz["speed_frac"] = max(float(rz.get("speed_frac", 0)), 0.15)
    return s


def extract_alt_err(obs, info: dict) -> float:
    if "own_alt" in info:
        alt_ft = float(info["own_alt"])
    else:
        alt_ft = float(O.unpack(obs)["own_h"]) * FT_PER_M
    return abs(alt_ft - 20_000.0)


def eval_opponent(
    red_team: arena.Team,
    opp_team: arena.Team,
    start: dict,
    alt_band: float,
    swap: bool,
    games: int,
    seed_base: int,
) -> dict:
    seats = arena.SIDES if swap else ("red",)
    per_seat = max(1, games // len(seats))
    total_games = per_seat * len(seats)

    env = arena.ArenaEnv(
        start,
        opp_team,
        swap_seats=swap,
        altitude_band_ft=alt_band,
        action_mode=red_team.mode,
    )

    seat_stats = {s: {"w": 0, "l": 0, "m": 0, "to": 0, "dq": 0} for s in seats}
    kill_times: list[float] = []
    worst_alt_err = 0.0
    played = 0

    for seat in seats:
        for i in range(per_seat):
            obs, _ = env.reset(seed=seed_base + i, options={"seat": seat})
            ep_max_alt_err = extract_alt_err(obs, {})
            while True:
                obs, _, term, trunc, info = env.step(red_team.act(obs))
                err = extract_alt_err(obs, info)
                if err > ep_max_alt_err:
                    ep_max_alt_err = err
                if term or trunc:
                    if ep_max_alt_err > worst_alt_err:
                        worst_alt_err = ep_max_alt_err

                    outcome = str(info.get("outcome", "")).lower()
                    won = info.get("won")
                    st = seat_stats[seat]

                    if won is True:
                        st["w"] += 1
                        if "t" in info:
                            kill_times.append(float(info["t"]))
                    elif outcome == "mutual":
                        st["m"] += 1
                        if ep_max_alt_err >= alt_band - 25.0:
                            st["dq"] += 1
                    elif outcome in ("timeout", "draw") or (trunc and not term and won is not True):
                        st["to"] += 1
                    else:
                        st["l"] += 1
                        if ep_max_alt_err >= alt_band - 50.0 or "alt" in outcome:
                            st["dq"] += 1
                    break

            played += 1
            if played % 5 == 0 or played == total_games:
                w_now = sum(v["w"] for v in seat_stats.values())
                l_now = sum(v["l"] for v in seat_stats.values())
                m_now = sum(v["m"] for v in seat_stats.values())
                t_now = sum(v["to"] for v in seat_stats.values())
                dq_now = sum(v["dq"] for v in seat_stats.values())
                print(
                    f"\r  [{opp_team.name:<16}] {played:>2}/{total_games} | "
                    f"{w_now}W-{l_now}L-{m_now}M-{t_now}T (DQ:{dq_now}, maxAltErr:{worst_alt_err:5.0f}ft)",
                    end="",
                    flush=True,
                )

    print()  # newline after opponent finishes

    w = sum(v["w"] for v in seat_stats.values())
    l = sum(v["l"] for v in seat_stats.values())
    m = sum(v["m"] for v in seat_stats.values())
    to = sum(v["to"] for v in seat_stats.values())
    dq = sum(v["dq"] for v in seat_stats.values())
    n = w + l + m + to

    rematch_p = (w / (w + l)) if (w + l) > 0 else 0.5
    judged_p = (w + 0.5 * (m + to)) / max(n, 1)
    avg_t = (sum(kill_times) / len(kill_times)) if kill_times else 0.0

    return {
        "opponent": opp_team.name,
        "games": n,
        "wins": w,
        "losses": l,
        "mutuals": m,
        "timeouts": to,
        "dqs": dq,
        "solo_win_pct": round(100.0 * w / max(n, 1), 1),
        "rematch_pct": round(100.0 * rematch_p, 1),
        "judged_pct": round(100.0 * judged_p, 1),
        "worst_alt_err_ft": round(worst_alt_err, 1),
        "avg_kill_sec": round(avg_t, 1),
        "seats": seat_stats,
    }


def agg_rows(rows: list[dict]) -> dict:
    w = sum(r["wins"] for r in rows)
    l = sum(r["losses"] for r in rows)
    m = sum(r["mutuals"] for r in rows)
    to = sum(r["timeouts"] for r in rows)
    dq = sum(r["dqs"] for r in rows)
    n = w + l + m + to
    rematch_p = (w / (w + l)) if (w + l) > 0 else 0.5
    judged_p = (w + 0.5 * (m + to)) / max(n, 1)
    r_lo, r_hi = wilson_ci_95(w, w + l)
    j_lo, j_hi = wilson_ci_95(w + 0.5 * (m + to), n)
    worst_err = max((r["worst_alt_err_ft"] for r in rows), default=0.0)
    return {
        "games": n,
        "wins": w,
        "losses": l,
        "mutuals": m,
        "timeouts": to,
        "dqs": dq,
        "solo_win_pct": round(100.0 * w / max(n, 1), 1),
        "rematch_p": rematch_p,
        "rematch_pct": round(100.0 * rematch_p, 1),
        "rematch_ci95": (round(r_lo, 1), round(r_hi, 1)),
        "judged_p": judged_p,
        "judged_pct": round(100.0 * judged_p, 1),
        "judged_ci95": (round(j_lo, 1), round(j_hi, 1)),
        "worst_alt_err_ft": round(worst_err, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="240-game unseen random-seed stress test")
    ap.add_argument("--config", default=None)
    ap.add_argument("--red", default="players/my_ace_v6",
                    help="Target player folder (default: players/my_ace_v6)")
    ap.add_argument("--opponents", nargs="+", default=DEFAULT_OPPONENTS,
                    help="Opponent list (default: p01, lead, ace, pursuit, circler, p02)")
    ap.add_argument("--games-per-opp", type=int, default=40,
                    help="Even number of unseen games per opponent (default: 40 -> 240 total)")
    ap.add_argument("--seed-base", type=int, default=770_000,
                    help="Unseen base seed offset (default: 770000)")
    ap.add_argument("--expand-rand", action="store_true",
                    help="Use wider initial randomization instead of official tournament start")
    ap.add_argument("--out", default=None,
                    help="Optional JSON output path")
    args = ap.parse_args()

    cfg = arena.load_config(args.config)
    swap = bool(cfg["swap_seats"])
    alt_band = float(cfg["altitude_band_ft"] or 1000.0)
    start = make_expanded_start(cfg["start"]) if args.expand_rand else cfg["start"]

    red_spec = arena.team_path(dict(cfg, red=args.red), "red")
    red_team = arena.load_team(red_spec)

    opponents: list[arena.Team] = []
    for entry in args.opponents:
        spec = arena.team_path(dict(cfg, blue=entry), "blue")
        opponents.append(arena.load_team(spec))

    total_planned = len(opponents) * args.games_per_opp
    mode_label = "EXPANDED-RAND" if args.expand_rand else "OFFICIAL-START"

    print("=" * 98)
    print(f"STRESS TEST: {red_team.name} ({red_team.note})")
    print(
        f"Mode: {mode_label} | {len(opponents)} opponents x {args.games_per_opp} games "
        f"= {total_planned} unseen games | seed_base={args.seed_base} | alt_band=+/-{alt_band:.0f}ft"
    )
    print("=" * 98, flush=True)

    t0 = time.time()
    rows: list[dict] = []
    for idx, opp in enumerate(opponents):
        row = eval_opponent(
            red_team=red_team,
            opp_team=opp,
            start=start,
            alt_band=alt_band,
            swap=swap,
            games=args.games_per_opp,
            seed_base=args.seed_base + idx * 1000,
        )
        rows.append(row)

    elapsed_min = (time.time() - t0) / 60.0

    # Print formatted summary table
    print("\n" + "=" * 108)
    print(
        f"{'Opponent':<17} | {'W-L-M-T':<13} | {'Red(W-L)':<8} | {'Blu(W-L)':<8} | "
        f"{'Solo%':>6} | {'Rematch%':>8} | {'Judged%':>7} | {'DQ':>2} | {'MaxAltErr':>9} | {'KillT':>5}"
    )
    print("-" * 108)
    for r in rows:
        w_l_m_t = f"{r['wins']:>2}-{r['losses']:<2}-{r['mutuals']:<2}-{r['timeouts']}"
        red_s = r["seats"].get("red", {"w": 0, "l": 0})
        blu_s = r["seats"].get("blue", {"w": 0, "l": 0})
        red_str = f"{red_s['w']:>2}-{red_s['l']:<2}"
        blu_str = f"{blu_s['w']:>2}-{blu_s['l']:<2}"
        print(
            f"{r['opponent']:<17} | {w_l_m_t:<13} | {red_str:<8} | {blu_str:<8} | "
            f"{r['solo_win_pct']:5.1f}% | {r['rematch_pct']:7.1f}% | {r['judged_pct']:6.1f}% | "
            f"{r['dqs']:>2} | {r['worst_alt_err_ft']:7.0f}ft | {r['avg_kill_sec']:4.1f}s"
        )
    print("=" * 108)

    all_agg = agg_rows(rows)
    early_rows = [r for r in rows if r["opponent"] in TIER1_CORE]
    off4_rows = [r for r in rows if r["opponent"] in OFFICIAL_4]

    def print_agg(title: str, a: dict):
        print(
            f"  {title:<26}: {a['wins']}W-{a['losses']}L-{a['mutuals']}M-{a['timeouts']}T / {a['games']} "
            f"| DQ={a['dqs']} (maxErr={a['worst_alt_err_ft']:.0f}ft)"
        )
        print(
            f"    -> Solo {a['solo_win_pct']:5.1f}% | "
            f"Rematch {a['rematch_pct']:5.1f}% (95% CI {a['rematch_ci95'][0]}~{a['rematch_ci95'][1]}%) | "
            f"Judged50:50 {a['judged_pct']:5.1f}% (95% CI {a['judged_ci95'][0]}~{a['judged_ci95'][1]}%)"
        )

    print("\n[Summary Statistics]")
    print_agg(f"ALL ({all_agg['games']} games)", all_agg)
    if off4_rows:
        off4_agg = agg_rows(off4_rows)
        print_agg(f"Official 4 ({off4_agg['games']} games)", off4_agg)
    else:
        off4_agg = all_agg
    if early_rows:
        early_agg = agg_rows(early_rows)
        print_agg(f"Early Tier1 ({early_agg['games']} games)", early_agg)
    else:
        early_agg = all_agg

    # Tournament projection
    r3_rem = (early_agg["rematch_p"] ** 3) * 100.0
    r3_jud = (early_agg["judged_p"] ** 3) * 100.0
    c16_rem = (off4_agg["rematch_p"] ** 4) * 100.0
    c32_rem = (off4_agg["rematch_p"] ** 5) * 100.0
    c16_jud = (off4_agg["judged_p"] ** 4) * 100.0
    c32_jud = (off4_agg["judged_p"] ** 5) * 100.0

    print("\n[Bo1 Tournament Projection]")
    print(f"  Early 3-Win Streak (32->16->8, Tier1) : Rematch {r3_rem:5.1f}% | Judged50:50 {r3_jud:5.1f}%")
    print(f"  16-Player Title (4 wins, Official 4)  : Rematch {c16_rem:5.1f}% | Judged50:50 {c16_jud:5.1f}%")
    print(f"  32-Player Title (5 wins, Official 4)  : Rematch {c32_rem:5.1f}% | Judged50:50 {c32_jud:5.1f}%")

    # Final Gate Verdict
    p01_row = next((r for r in rows if r["opponent"] == "policy_01_share"), None)
    p01_ok = (p01_row is None) or (p01_row["losses"] == 0)
    dq_ok = (all_agg["dqs"] == 0)
    early_ok = (early_agg["rematch_pct"] >= 95.0)
    verdict = "PASS (TOURNAMENT READY)" if (dq_ok and p01_ok and early_ok) else "CHECK NEEDED"

    print(f"\n[Final Gate Verdict] {verdict}  (elapsed: {elapsed_min:.1f}m)")
    print(
        f"  - Zero Altitude DQ ({all_agg['games']}g): {'OK' if dq_ok else 'FAIL'} ({all_agg['dqs']} DQs, max {all_agg['worst_alt_err_ft']:.0f}ft / {alt_band:.0f}ft)"
    )
    if p01_row:
        print(f"  - policy_01_share 0 Loss : {'OK' if p01_ok else 'FAIL'} ({p01_row['wins']}W-{p01_row['losses']}L)")
    print(f"  - Early Tier1 Rematch >=95%: {'OK' if early_ok else 'WARN'} ({early_agg['rematch_pct']:.1f}%)")

    out_path = pathlib.Path(args.out) if args.out else (
        HERE / "results" / f"stress_test_{red_team.name}_{all_agg['games']}g.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "red": red_team.name,
        "mode": mode_label,
        "seed_base": args.seed_base,
        "games_per_opp": args.games_per_opp,
        "elapsed_min": round(elapsed_min, 2),
        "verdict": verdict,
        "rows": rows,
        "summary": {
            "all": all_agg,
            "official4": off4_agg,
            "early_tier1": early_agg,
            "early_3streak_rematch_pct": round(r3_rem, 1),
            "early_3streak_judged_pct": round(r3_jud, 1),
            "title_16_rematch_pct": round(c16_rem, 1),
            "title_32_rematch_pct": round(c32_rem, 1),
            "title_16_judged_pct": round(c16_jud, 1),
            "title_32_judged_pct": round(c32_jud, 1),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())