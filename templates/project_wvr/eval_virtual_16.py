import argparse
import pathlib
import time
import arena
from aircombat_gym.wvr import obs as O

FT_PER_M = 1.0 / 0.3048
DEFAULT_OPPS = [
    "players/policy_01_share",
    "lead",
    "ace",
    "pursuit",
    "circler",
    "players/policy_02_share",
    "players/bot_hit_and_run",
    "players/bot_rl_hit_and_run",
    "players/my_ace_r10",
    "players/my_ace_v5",
]


def eval_opp(cfg, red, opp_spec: str, n_seeds: int, seed_base: int):
    opp = arena.load_team(arena.team_path(dict(cfg, blue=opp_spec), "blue"))
    env = arena.ArenaEnv(
        cfg["start"],
        opp,
        swap_seats=True,
        altitude_band_ft=float(cfg.get("altitude_band_ft", 1000.0)),
        action_mode=red.mode,
    )
    w = l = m = t_draw = jw = jl = dq = 0
    max_alt_err = 0.0

    for i in range(n_seeds):
        for seat in ("red", "blue"):
            obs, _ = env.reset(seed=seed_base + i, options={"seat": seat})
            while True:
                act = red.act(obs)
                obs, _, term, trunc, info = env.step(act)
                d = O.unpack(obs)
                alt_err = abs(d["own_h"] * FT_PER_M - 20_000.0)
                if alt_err > max_alt_err:
                    max_alt_err = alt_err
                if term or trunc:
                    outcome = info.get("outcome")
                    won = info.get("won")
                    hp_diff = float(d["own_health"] - d["opp_health"])
                    if outcome == "kill":
                        w += 1
                    elif outcome == "mutual":
                        m += 1
                    elif outcome == "timeout" or (trunc and outcome != "died"):
                        if hp_diff > 0.02:
                            w += 1
                            jw += 1
                        elif hp_diff < -0.02:
                            l += 1
                            jl += 1
                        else:
                            t_draw += 1
                    elif outcome == "died" or won is False:
                        l += 1
                        if alt_err >= 950.0:
                            dq += 1
                    elif won is True:
                        w += 1
                    else:
                        t_draw += 1
                    break

    return opp.name, w, l, m, t_draw, jw, jl, dq, max_alt_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", default="players/my_ace")
    ap.add_argument("--n", type=int, default=5, help="seeds per opp (x2 seats = 10 games)")
    ap.add_argument("--seed-base", type=int, default=120000)
    args = ap.parse_args()

    cfg = arena.load_config(None)
    red = arena.load_team(arena.team_path(dict(cfg, red=args.red), "red"))
    opps = [
        o for o in DEFAULT_OPPS
        if (not o.startswith("players/")) or pathlib.Path(o).is_dir()
    ]

    t0 = time.time()
    print("=" * 94)
    print(f"VIRTUAL-16 Bo{args.n * 2} BENCHMARK | {red.name} ({red.mode}) | {len(opps)} opps x {args.n * 2}g = {len(opps) * args.n * 2}g")
    print("Rule: 120s limit, HP diff > 0.02 judged win, alt_band = +/-1000ft")
    print("=" * 94)
    print(f"{'Opponent':22s} | {'W - L - M - T':15s} | {'Judge(W/L)':10s} | {'Series':6s} | {'DQ':2s} | {'MaxAlt':7s}")
    print("-" * 94)

    tot_w = tot_l = tot_m = tot_t = tot_dq = 0
    ser_w = ser_d = ser_l = 0

    for idx, opp_spec in enumerate(opps):
        name, w, l, m, td, jw, jl, dq, max_err = eval_opp(
            cfg, red, opp_spec, args.n, args.seed_base + idx * 100
        )
        tot_w += w
        tot_l += l
        tot_m += m
        tot_t += td
        tot_dq += dq
        if w > l:
            ser = "WIN"
            ser_w += 1
        elif w < l:
            ser = "LOSS"
            ser_l += 1
        else:
            ser = "DRAW"
            ser_d += 1
        print(
            f"{name:22s} | {w:2d}-{l:2d}-{m:2d}-{td:2d}      | {jw:2d}W / {jl:2d}L  | {ser:6s} | {dq:2d} | {max_err:5.0f}ft"
        )

    print("=" * 94)
    print(f"SERIES RECORD : {ser_w}W - {ser_d}D - {ser_l}L / {len(opps)} opponents")
    print(f"GAME TOTAL    : {tot_w}W - {tot_l}L - {tot_m}M - {tot_t}T | Total DQ = {tot_dq} | elapsed = {(time.time()-t0)/60:.1f}m")
    print("=" * 94)


if __name__ == "__main__":
    main()
