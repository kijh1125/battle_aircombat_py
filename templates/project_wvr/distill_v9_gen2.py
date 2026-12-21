import importlib.util
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
import arena
from aircombat_gym.wvr import obs as O

FT_PER_M = 1.0 / 0.3048
V9_DIR = pathlib.Path("players/my_ace_v9").resolve()

# (opponent_spec, teacher_dir, target_pure_wins, max_attempts, route_weight)
ROUTES = [
    ("players/policy_01_share",   "players/my_ace_v7",  14, 24, 1.2),
    ("lead",                      "players/my_ace_v7",  14, 28, 1.2),
    ("ace",                       "players/my_ace_v7",  14, 24, 1.2),
    ("circler",                   "players/my_ace_v7",  14, 24, 1.1),
    ("players/policy_02_share",   "players/my_ace_v7",  14, 28, 1.3),
    ("pursuit",                   "players/my_ace_r10", 14, 24, 1.1),
    ("players/bot_hit_and_run",   "players/my_ace_v5",  12, 70, 1.5),
    ("players/bot_rl_hit_and_run","players/my_ace_r10", 12, 50, 1.2),
    ("players/bot_rl_hit_and_run","players/my_ace_v5",   8, 50, 1.1),
    ("players/my_ace_r10",        "players/my_ace_v5",  12, 60, 1.4),
    ("players/my_ace_v7",         "players/my_ace_v5",  12, 60, 1.3),
    ("players/my_ace_v5",         "players/my_ace_r10",  6, 50, 1.1),
]

DAGGER_MAP = [
    ("players/policy_01_share",   "players/my_ace_v7"),
    ("lead",                      "players/my_ace_v7"),
    ("ace",                       "players/my_ace_v7"),
    ("pursuit",                   "players/my_ace_r10"),
    ("circler",                   "players/my_ace_v7"),
    ("players/policy_02_share",   "players/my_ace_v7"),
    ("players/bot_hit_and_run",   "players/my_ace_v5"),
    ("players/bot_rl_hit_and_run","players/my_ace_r10"),
    ("players/my_ace_r10",        "players/my_ace_v5"),
    ("players/my_ace_v5",         "players/my_ace_v5"),
]


def load_module_isolated(mod_name: str, file_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TeacherBundle:
    def __init__(self, folder: str, v9w):
        p = pathlib.Path(folder).resolve()
        self.name = p.name
        self.w = load_module_isolated(f"_tw_{self.name}", p / "wrappers.py")
        self.state = self.w.State()
        self.model = SAC.load(str(p / "policy_net.zip"), device="cpu")
        self.v9w = v9w

        # Verify action-space compatibility with v9
        test_obs = np.zeros(O.STATE_DIM, dtype=np.float32)
        test_obs[2] = 20_000.0 * 0.3048
        test_obs[3] = 240.0
        test_obs[10] = 1200.0
        test_obs[12] = 20_000.0 * 0.3048
        test_obs[13] = -240.0
        test_rl = np.array([0.4, -0.25], dtype=np.float32)
        a_t = self.w.combine_action(test_obs, test_rl)
        a_9 = self.v9w.combine_action(test_obs, test_rl)
        self.direct_rl = bool(np.allclose(a_t, a_9, atol=1e-4))
        print(f"[Teacher] {self.name}: state_dim={self.state.dim}, direct_rl_space={self.direct_rl}", flush=True)

    def query(self, obs):
        rl_a, _ = self.model.predict(self.state(obs), deterministic=True)
        rl_a = np.asarray(rl_a, dtype=np.float32)
        act = self.w.combine_action(obs, rl_a)
        if self.direct_rl:
            target_rl = rl_a
        else:
            v9_base, v9_scale = self.v9w.base_control(obs)
            if v9_scale > 1e-6:
                target_rl = np.clip((act - v9_base) / v9_scale, -1.0, 1.0).astype(np.float32)
            else:
                target_rl = np.zeros(2, dtype=np.float32)
        return act, target_rl


def classify_episode(info, d, trunc, max_alt_err):
    outcome = info.get("outcome")
    won = info.get("won")
    hp_diff = float(d["own_health"] - d["opp_health"])
    dq = (outcome == "died" or won is False) and (max_alt_err >= 950.0)
    if outcome == "kill":
        return "win", False, dq
    if outcome == "mutual":
        return "mutual", False, dq
    if outcome == "timeout" or (trunc and outcome != "died"):
        if hp_diff > 0.02:
            return "win", True, dq
        if hp_diff < -0.02:
            return "loss", True, dq
        return "draw", False, dq
    if outcome == "died" or won is False:
        return "loss", False, dq
    if won is True:
        return "win", False, dq
    return "draw", False, dq


def collect_route_wins(cfg, v9w, opp_team, teacher: TeacherBundle, target_wins: int, max_attempts: int, seed0: int):
    env = arena.ArenaEnv(
        cfg["start"], opp_team,
        swap_seats=True,
        altitude_band_ft=float(cfg.get("altitude_band_ft", 1000.0)),
        decide_on_health=True,
        action_mode="continuous",
    )
    win_S, win_A = [], []
    backup_S, backup_A = [], []
    wins = 0

    for ep in range(max_attempts):
        if wins >= target_wins:
            break
        seat = "red" if (ep % 2 == 0) else "blue"
        obs, _ = env.reset(seed=seed0 + ep // 2, options={"seat": seat})
        st9 = v9w.State()
        ep_S, ep_A = [], []
        max_alt_err = 0.0

        while True:
            s9 = st9(obs)
            _, v9_scale = v9w.base_control(obs)
            t_act, t_rl = teacher.query(obs)
            if v9_scale > 0.0:
                ep_S.append(s9)
                ep_A.append(t_rl)
            obs, _, term, trunc, info = env.step(t_act)
            d = O.unpack(obs)
            err = abs(d["own_h"] * FT_PER_M - 20_000.0)
            if err > max_alt_err:
                max_alt_err = err
            if term or trunc:
                res, _, dq = classify_episode(info, d, trunc, max_alt_err)
                hp_diff = float(d["own_health"] - d["opp_health"])
                if res == "win" and not dq:
                    wins += 1
                    win_S.extend(ep_S)
                    win_A.extend(ep_A)
                elif res in ("mutual", "draw") and not dq and hp_diff >= -0.01 and len(backup_S) < 4000:
                    backup_S.extend(ep_S)
                    backup_A.extend(ep_A)
                break

    used_backup = False
    if wins < 3 and backup_S:
        win_S.extend(backup_S)
        win_A.extend(backup_A)
        used_backup = True
    return win_S, win_A, wins, ep + 1, used_backup


def collect_dagger(cfg, v9w, student, opp_team, teacher: TeacherBundle, n_seeds: int, seed0: int):
    env = arena.ArenaEnv(
        cfg["start"], opp_team,
        swap_seats=True,
        altitude_band_ft=float(cfg.get("altitude_band_ft", 1000.0)),
        decide_on_health=True,
        action_mode="continuous",
    )
    S_list, A_list, W_list = [], [], []
    w_cnt = l_cnt = 0

    for i in range(n_seeds):
        for seat in ("red", "blue"):
            obs, _ = env.reset(seed=seed0 + i, options={"seat": seat})
            st9 = v9w.State()
            ep_S, ep_A = [], []
            max_alt_err = 0.0

            while True:
                s9 = st9(obs)
                _, v9_scale = v9w.base_control(obs)
                rl_stu, _ = student.predict(s9, deterministic=True)
                act_stu = v9w.combine_action(obs, rl_stu)
                if v9_scale > 0.0:
                    _, t_rl = teacher.query(obs)
                    ep_S.append(s9)
                    ep_A.append(t_rl)
                obs, _, term, trunc, info = env.step(act_stu)
                d = O.unpack(obs)
                err = abs(d["own_h"] * FT_PER_M - 20_000.0)
                if err > max_alt_err:
                    max_alt_err = err
                if term or trunc:
                    res, _, _ = classify_episode(info, d, trunc, max_alt_err)
                    if res == "win":
                        w_cnt += 1
                        wt = 0.4
                    elif res == "loss":
                        l_cnt += 1
                        wt = 2.5
                    else:
                        wt = 1.4
                    S_list.extend(ep_S)
                    A_list.extend(ep_A)
                    W_list.extend([wt] * len(ep_S))
                    break

    return S_list, A_list, W_list, w_cnt, l_cnt


def train_bc(student: SAC, S_np: np.ndarray, A_np: np.ndarray, W_np: np.ndarray, epochs: int, lr: float, batch_size: int = 512):
    actor = student.policy.actor
    student.policy.set_training_mode(True)
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    N = len(S_np)
    S_t = torch.as_tensor(S_np, dtype=torch.float32)
    A_t = torch.as_tensor(A_np, dtype=torch.float32)
    W_t = torch.as_tensor(W_np, dtype=torch.float32)

    last_loss = 0.0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N)
        ep_loss = 0.0
        batches = 0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            pred = actor(S_t[idx], deterministic=True)
            per_sample = F.smooth_l1_loss(pred, A_t[idx], beta=0.1, reduction="none").mean(dim=1)
            loss = (per_sample * W_t[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            batches += 1
        sched.step()
        last_loss = ep_loss / max(batches, 1)
    student.policy.set_training_mode(False)
    return last_loss


def eval_virtual16(cfg, v9w, student: SAC, opp_teams: dict, n_seeds: int = 4, seed_base: int = 500_000):
    student.policy.set_training_mode(False)
    ser_w = ser_d = ser_l = 0
    tot_w = tot_l = tot_m = tot_t = tot_dq = 0
    rows = []

    for idx, (opp_spec, _) in enumerate(DAGGER_MAP):
        opp = opp_teams[opp_spec]
        env = arena.ArenaEnv(
            cfg["start"], opp,
            swap_seats=True,
            altitude_band_ft=float(cfg.get("altitude_band_ft", 1000.0)),
            decide_on_health=True,
            action_mode="continuous",
        )
        w = l = m = td = dq = 0
        max_alt = 0.0
        for i in range(n_seeds):
            for seat in ("red", "blue"):
                obs, _ = env.reset(seed=seed_base + idx * 100 + i, options={"seat": seat})
                st9 = v9w.State()
                ep_max = 0.0
                while True:
                    rl_a, _ = student.predict(st9(obs), deterministic=True)
                    obs, _, term, trunc, info = env.step(v9w.combine_action(obs, rl_a))
                    d = O.unpack(obs)
                    err = abs(d["own_h"] * FT_PER_M - 20_000.0)
                    if err > ep_max:
                        ep_max = err
                    if err > max_alt:
                        max_alt = err
                    if term or trunc:
                        res, _, is_dq = classify_episode(info, d, trunc, ep_max)
                        if res == "win":
                            w += 1
                        elif res == "loss":
                            l += 1
                            if is_dq:
                                dq += 1
                        elif res == "mutual":
                            m += 1
                        else:
                            td += 1
                        break
        tot_w += w; tot_l += l; tot_m += m; tot_t += td; tot_dq += dq
        if w > l:
            ser_w += 1; tag = "W"
        elif w < l:
            ser_l += 1; tag = "L"
        else:
            ser_d += 1; tag = "D"
        rows.append(f"{opp.name[:12]}:{w}-{l}-{m}({tag})")

    score = (1 if tot_dq == 0 else 0, ser_w - ser_l, tot_w - tot_l, -tot_dq)
    summary = f"Series {ser_w}W-{ser_d}D-{ser_l}L | Games {tot_w}W-{tot_l}L-{tot_m}M-{tot_t}T | DQ={tot_dq}"
    return score, summary, " | ".join(rows)


def main():
    t0 = time.time()
    cfg = arena.load_config(None)

    # 1) Preload all unique opponent teams via arena before importing v9 modules
    unique_opps = sorted(set([r[0] for r in ROUTES] + [d[0] for d in DAGGER_MAP]))
    opp_teams = {}
    for spec in unique_opps:
        opp_teams[spec] = arena.load_team(arena.team_path(dict(cfg, blue=spec), "blue"))

    # 2) Load v9 modules cleanly
    sys.path.insert(0, str(V9_DIR))
    v9w = load_module_isolated("_v9_wrappers", V9_DIR / "wrappers.py")
    sys.modules["wrappers"] = v9w
    v9p = load_module_isolated("_v9_policy", V9_DIR / "policy.py")

    def make_dummy_env(seed=0):
        env = arena.ArenaEnv(
            cfg["start"], opp_teams["lead"],
            swap_seats=True,
            altitude_band_ft=float(cfg.get("altitude_band_ft", 1000.0)),
            action_mode="continuous",
        )
        return v9w.Shaped(env, v9w.State(), v9w.RewardFunction())

    student = v9p.Policy.make_learner(make_dummy_env, seed=901, device="cpu")

    # Sanity check actor differentiability & deterministic match
    dummy_s = np.zeros((4, v9w.State().dim), dtype=np.float32)
    student.policy.set_training_mode(True)
    pred_t = student.policy.actor(torch.as_tensor(dummy_s), deterministic=True)
    assert pred_t.shape == (4, 2) and pred_t.requires_grad, "Actor grad check failed"
    student.policy.set_training_mode(False)
    p1, _ = student.predict(dummy_s[0], deterministic=True)
    p2 = student.policy.actor(torch.as_tensor(dummy_s[:1]), deterministic=True).detach().cpu().numpy()[0]
    assert np.allclose(p1, p2, atol=1e-5), "Deterministic predict mismatch"
    print(f"[Student] Gen-2 Ready: {v9w.State().dim}->[384, 384]->2 (grad & predict verified)", flush=True)

    # 3) Load specialist teachers
    unique_teachers = sorted(set([r[1] for r in ROUTES] + [d[1] for d in DAGGER_MAP]))
    teachers = {tdir: TeacherBundle(tdir, v9w) for tdir in unique_teachers}

    # 4) Round 0: Pure-Win Extraction across all 12 routes
    print("\n=== STAGE 1: Extracting Pure-Win Trajectories from v7 / v5 / r10 ===", flush=True)
    all_S, all_A, all_W = [], [], []
    for r_idx, (opp_spec, t_dir, tgt_w, max_att, r_wt) in enumerate(ROUTES):
        s_list, a_list, wins, tried, used_bk = collect_route_wins(
            cfg, v9w, opp_teams[opp_spec], teachers[t_dir], tgt_w, max_att, seed0=300_000 + r_idx * 1000
        )
        n_frames = len(s_list)
        if n_frames > 0:
            # Normalize per-route total weight so every matchup contributes evenly
            per_frame_w = (r_wt * 3000.0) / n_frames
            all_S.extend(s_list)
            all_A.extend(a_list)
            all_W.extend([per_frame_w] * n_frames)
        bk_str = " (+draw_backup)" if used_bk else ""
        print(
            f"  [{r_idx+1:2d}/{len(ROUTES)}] {opp_teams[opp_spec].name:20s} <- {teachers[t_dir].name:10s} "
            f"| wins={wins:2d}/{tried:2d} | frames={n_frames:5d}{bk_str}",
            flush=True,
        )

    S_np = np.asarray(all_S, dtype=np.float32)
    A_np = np.asarray(all_A, dtype=np.float32)
    W_np = np.asarray(all_W, dtype=np.float32)
    W_np = W_np / (W_np.mean() + 1e-8)
    print(f"Total Pure-Win Dataset: {len(S_np):,} frames | elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    out_dir = pathlib.Path("results/my_ace_v9/gen2_best")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = (-1, -999, -999, -999)

    # Round 0 BC Training + Eval
    loss0 = train_bc(student, S_np, A_np, W_np, epochs=35, lr=3e-4)
    sc0, sum0, det0 = eval_virtual16(cfg, v9w, student, opp_teams, n_seeds=4, seed_base=500_000)
    print(f"\n[Round 0 BC] loss={loss0:.5f} | {sum0} | {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"  {det0}", flush=True)
    if sc0 > best_score:
        best_score = sc0
        student.save(str(out_dir / "policy_net"))
        student.save(str(V9_DIR / "policy_net"))
        print("  -> *SAVED BEST* to players/my_ace_v9/policy_net.zip", flush=True)

    # 5) Stage 2: 2 Rounds of DAgger Correction
    for d_round in (1, 2):
        print(f"\n=== STAGE 2.{d_round}: DAgger Round {d_round} (Student Rollout -> Specialist Correction) ===", flush=True)
        dS, dA, dW = [], [], []
        for idx, (opp_spec, t_dir) in enumerate(DAGGER_MAP):
            s_l, a_l, w_l, wc, lc = collect_dagger(
                cfg, v9w, student, opp_teams[opp_spec], teachers[t_dir],
                n_seeds=3, seed0=400_000 + d_round * 10_000 + idx * 100
            )
            dS.extend(s_l); dA.extend(a_l); dW.extend(w_l)
            print(f"  DAgger {opp_teams[opp_spec].name:20s} <- {teachers[t_dir].name:10s} | W={wc} L={lc} | +{len(s_l)} frames", flush=True)

        S_np = np.concatenate([S_np, np.asarray(dS, dtype=np.float32)], axis=0)
        A_np = np.concatenate([A_np, np.asarray(dA, dtype=np.float32)], axis=0)
        dW_np = np.asarray(dW, dtype=np.float32)
        W_np = np.concatenate([W_np, dW_np], axis=0)
        W_np = W_np / (W_np.mean() + 1e-8)

        lr_d = 1.5e-4 if d_round == 1 else 7e-5
        loss_d = train_bc(student, S_np, A_np, W_np, epochs=20, lr=lr_d)
        sc_d, sum_d, det_d = eval_virtual16(cfg, v9w, student, opp_teams, n_seeds=4, seed_base=500_000)
        print(f"[DAgger Round {d_round}] loss={loss_d:.5f} | {sum_d} | {(time.time()-t0)/60:.1f}m", flush=True)
        print(f"  {det_d}", flush=True)
        if sc_d > best_score:
            best_score = sc_d
            student.save(str(out_dir / "policy_net"))
            student.save(str(V9_DIR / "policy_net"))
            print("  -> *SAVED BEST* to players/my_ace_v9/policy_net.zip", flush=True)

    print(f"\nDONE! Total elapsed={(time.time()-t0)/60:.1f}m | Best validation score={best_score}", flush=True)


if __name__ == "__main__":
    main()
