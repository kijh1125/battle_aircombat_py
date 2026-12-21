"""Overnight optimal evolution runner (125k steps + decaying LR + match.py gatekeeper).

Run inside templates/project_wvr:
  python auto_evolve.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import os
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PLAYERS_DIR = HERE / "players"
DESIGN_NAME = "my_ace"
DESIGN_DIR = PLAYERS_DIR / DESIGN_NAME
CAND_NAME = "my_ace_cand"
CAND_DIR = PLAYERS_DIR / CAND_NAME
RESULTS_DIR = HERE / "results" / DESIGN_NAME
LOG_PATH = HERE / "overnight_log.txt"

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_prevent_sleep(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def log_line(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_stream(cmd: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    log_line("CMD: " + " ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        cwd=str(HERE),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    chunks: list[str] = []
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
            chunks.append(line)
    return proc.wait(), "".join(chunks)


def run_match(py: str, red: str, blue: str) -> tuple[int, int, int, int]:
    """Run official match.py and return (red_wins, blue_wins, mutual, timeout)."""
    cmd = [py, "match.py", "--red", red, "--blue", blue]
    rc, out = run_stream(cmd)
    if rc != 0:
        log_line(f"WARN: match.py failed ({red} vs {blue})")
        return 0, 20, 0, 0
    m = re.search(r"^\s*total\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out, re.MULTILINE)
    if not m:
        log_line(f"WARN: could not parse match.py output ({red} vs {blue})")
        return 0, 20, 0, 0
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


def existing_versions() -> list[int]:
    versions = []
    for p in PLAYERS_DIR.iterdir():
        if not p.is_dir():
            continue
        m = re.fullmatch(rf"{DESIGN_NAME}_v(\d+)", p.name)
        if m and (p / "policy_net.zip").exists():
            versions.append(int(m.group(1)))
    return sorted(versions)


def pick_past_opponents(versions: list[int], max_past: int) -> list[str]:
    if not versions:
        return []
    if len(versions) <= max_past:
        chosen = versions
    else:
        chosen = sorted(set([versions[0]] + versions[-(max_past - 1):]))
    return [f"players/{DESIGN_NAME}_v{v}" for v in chosen]


def stage_candidate(weights_zip: pathlib.Path) -> None:
    shutil.rmtree(CAND_DIR, ignore_errors=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DESIGN_DIR / "policy.py", CAND_DIR / "policy.py")
    shutil.copy2(DESIGN_DIR / "wrappers.py", CAND_DIR / "wrappers.py")
    shutil.copy2(weights_zip, CAND_DIR / "policy_net.zip")


def promote_candidate(ver: int, weights_zip: pathlib.Path) -> None:
    shutil.copy2(weights_zip, DESIGN_DIR / "policy_net.zip")
    snap_dir = PLAYERS_DIR / f"{DESIGN_NAME}_v{ver}"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("policy.py", "wrappers.py", "policy_net.zip"):
        shutil.copy2(DESIGN_DIR / fname, snap_dir / fname)
    log_line(f"*** PROMOTED -> players/{snap_dir.name} & updated players/{DESIGN_NAME}/policy_net.zip ***")


def evaluate_and_gatekeep(
    py: str,
    cand_zip: pathlib.Path,
    next_ver: int,
    champ_ace_net: int,
    champ_p2_net: int,
) -> tuple[bool, int, int]:
    """Verify candidate via official match.py; promote ONLY if it truly beats champion."""
    stage_candidate(cand_zip)
    try:
        log_line(f"--- Gatekeeper Evaluation for candidate -> v{next_ver} ---")
        h2h = run_match(py, f"players/{CAND_NAME}", f"players/{DESIGN_NAME}")
        vs_ace = run_match(py, f"players/{CAND_NAME}", "ace")
        vs_p2 = (0, 0, 0, 0)
        has_p2 = (PLAYERS_DIR / "policy_02_share").is_dir()
        if has_p2:
            vs_p2 = run_match(py, f"players/{CAND_NAME}", "players/policy_02_share")

        h2h_net = h2h[0] - h2h[1]
        ace_net = vs_ace[0] - vs_ace[1]
        p2_net = vs_p2[0] - vs_p2[1]
        bench_net = ace_net + p2_net
        champ_bench_net = champ_ace_net + champ_p2_net

        ace_ok = ace_net >= min(champ_ace_net - 3, 14)
        p2_ok = (not has_p2) or (p2_net >= min(champ_p2_net - 3, 12))
        beats_champ = (h2h_net >= 2) or (h2h_net >= 0 and bench_net >= champ_bench_net + 2)

        log_line(
            f"GATEKEEPER: vs_champ={h2h[0]}-{h2h[1]}(m:{h2h[2]}) | "
            f"vs_ace={vs_ace[0]}-{vs_ace[1]}(m:{vs_ace[2]}) | "
            f"vs_p02={vs_p2[0]}-{vs_p2[1]}(m:{vs_p2[2]})"
        )

        if ace_ok and p2_ok and beats_champ:
            promote_candidate(next_ver, cand_zip)
            return True, ace_net, p2_net

        log_line("--- REJECTED: Champion kept intact ---")
        return False, champ_ace_net, champ_p2_net
    finally:
        shutil.rmtree(CAND_DIR, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight optimal gatekept evolution runner")
    ap.add_argument("--rounds", type=int, default=16,
                    help="Number of 125k-step evolution rounds (default: 16, ~4 hours)")
    ap.add_argument("--steps", type=int, default=125_000,
                    help="Training steps per round (default: 125,000)")
    ap.add_argument("--val-every", type=int, default=25_000)
    ap.add_argument("--val-per-opp", type=int, default=4)
    ap.add_argument("--friends", nargs="*", default=[],
                    help="Extra classmate opponent folders (e.g. players/friend_share)")
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    cuda_flag = ["--cuda"] if args.cuda else []
    has_p1 = (PLAYERS_DIR / "policy_01_share").is_dir()
    has_p2 = (PLAYERS_DIR / "policy_02_share").is_dir()

    # Ensure current champion weights exist
    champ_zip = DESIGN_DIR / "policy_net.zip"
    versions = existing_versions()
    if not champ_zip.exists():
        if versions:
            shutil.copy2(PLAYERS_DIR / f"{DESIGN_NAME}_v{versions[-1]}" / "policy_net.zip", champ_zip)
        elif (RESULTS_DIR / "s1_v1" / "policy_net.zip").exists():
            shutil.copy2(RESULTS_DIR / "s1_v1" / "policy_net.zip", champ_zip)
        else:
            raise SystemExit("No starting policy_net.zip found in players/my_ace.")

    if not versions:
        promote_candidate(1, champ_zip)
        versions = [1]

    lr_schedule = [5e-5, 5e-5, 4e-5, 4e-5, 3.5e-5, 3.5e-5, 3e-5, 3e-5, 2.5e-5, 2.5e-5, 2e-5]

    set_prevent_sleep(True)
    log_line("============================================================")
    log_line(f"START OVERNIGHT OPTIMAL EVOLUTION (rounds={args.rounds}, steps={args.steps:,})")
    log_line("============================================================")

    try:
        # 1. Measure current champion baseline
        log_line(f"--- Measuring Current Champion (v{versions[-1]}) ---")
        c_ace = run_match(py, f"players/{DESIGN_NAME}", "ace")
        c_p2 = run_match(py, f"players/{DESIGN_NAME}", "players/policy_02_share") if has_p2 else (0, 0, 0, 0)
        champ_ace_net = c_ace[0] - c_ace[1]
        champ_p2_net = c_p2[0] - c_p2[1]
        log_line(
            f"CHAMPION BASELINE (v{versions[-1]}): "
            f"vs_ace={c_ace[0]}-{c_ace[1]}(m:{c_ace[2]}) | "
            f"vs_p02={c_p2[0]}-{c_p2[1]}(m:{c_p2[2]})"
        )

        # 2. If s2_v2 finished earlier and v2 isn't promoted yet, verify it first
        pending_v2 = RESULTS_DIR / "s2_v2" / "policy_net.zip"
        if versions[-1] == 1 and pending_v2.exists():
            ok, champ_ace_net, champ_p2_net = evaluate_and_gatekeep(
                py, pending_v2, 2, champ_ace_net, champ_p2_net
            )
            if ok:
                versions.append(2)

        # 3. Main overnight evolution loop (125k steps, decaying LR, alternating pools)
        promotions = 0
        for r_idx in range(1, args.rounds + 1):
            seed = 100 + r_idx
            lr = lr_schedule[min(r_idx - 1, len(lr_schedule) - 1)]
            use_boss_pool = (r_idx % 2 == 0)
            tag = f"_auto_r{r_idx:02d}"

            if use_boss_pool:
                # Default pool includes: ace, lead, boss_hunter, boss_rate, boss_jinker
                extra = []
                if has_p2:
                    extra.append("players/policy_02_share")
                extra += pick_past_opponents(versions, max_past=2)
                extra += list(args.friends)
                pool_label = "BOSS+SELFPLAY"
                cmd = [
                    py, "league_train.py",
                    "--design", f"players/{DESIGN_NAME}",
                    "--resume", str(champ_zip),
                    "--steps", str(args.steps),
                    "--lr", str(lr),
                    "--val-every", str(args.val_every),
                    "--val-per-opp", str(args.val_per_opp),
                    "--seed", str(seed),
                    "--tag", tag,
                    "--expand-rand",
                    *cuda_flag,
                ]
                if extra:
                    cmd += ["--opponents", *extra]
            else:
                # Official + Self-Play focus
                opps = ["ace", "lead"]
                if has_p1:
                    opps.append("players/policy_01_share")
                if has_p2:
                    opps.append("players/policy_02_share")
                opps += pick_past_opponents(versions, max_past=3)
                opps += list(args.friends)
                pool_label = "OFFICIAL+SELFPLAY"
                cmd = [
                    py, "league_train.py",
                    "--design", f"players/{DESIGN_NAME}",
                    "--resume", str(champ_zip),
                    "--no-default-pool",
                    "--opponents", *opps,
                    "--steps", str(args.steps),
                    "--lr", str(lr),
                    "--val-every", str(args.val_every),
                    "--val-per-opp", str(args.val_per_opp),
                    "--seed", str(seed),
                    "--tag", tag,
                    "--expand-rand",
                    *cuda_flag,
                ]

            log_line(f"=== ROUND {r_idx}/{args.rounds} [{pool_label}] | champ=v{versions[-1]} | lr={lr} | seed={seed} ===")
            rc, _ = run_stream(cmd)
            cand_zip = RESULTS_DIR / f"s{seed}{tag}" / "policy_net.zip"
            if rc != 0 or not cand_zip.exists():
                log_line(f"WARN: Round {r_idx} did not produce weights. Continuing safely.")
                continue

            next_ver = versions[-1] + 1
            ok, champ_ace_net, champ_p2_net = evaluate_and_gatekeep(
                py, cand_zip, next_ver, champ_ace_net, champ_p2_net
            )
            if ok:
                versions.append(next_ver)
                promotions += 1

        # 4. Morning final scoreboard
        log_line("============================================================")
        log_line(f"OVERNIGHT COMPLETE | Final Champion: v{versions[-1]} (promoted {promotions} times)")
        f_v1 = run_match(py, f"players/{DESIGN_NAME}", f"players/{DESIGN_NAME}_v1")
        f_ace = run_match(py, f"players/{DESIGN_NAME}", "ace")
        f_p1 = run_match(py, f"players/{DESIGN_NAME}", "players/policy_01_share") if has_p1 else (0, 0, 0, 0)
        f_p2 = run_match(py, f"players/{DESIGN_NAME}", "players/policy_02_share") if has_p2 else (0, 0, 0, 0)
        log_line(
            f"MORNING REPORT (v{versions[-1]}): "
            f"vs_v1={f_v1[0]}-{f_v1[1]}(m:{f_v1[2]}) | "
            f"vs_ace={f_ace[0]}-{f_ace[1]}(m:{f_ace[2]}) | "
            f"vs_p01={f_p1[0]}-{f_p1[1]}(m:{f_p1[2]}) | "
            f"vs_p02={f_p2[0]}-{f_p2[1]}(m:{f_p2[2]})"
        )
        log_line("============================================================")
        return 0

    except KeyboardInterrupt:
        log_line("Stopped manually (Ctrl+C). Current champion is safely preserved.")
        return 130
    finally:
        shutil.rmtree(CAND_DIR, ignore_errors=True)
        set_prevent_sleep(False)


if __name__ == "__main__":
    raise SystemExit(main())