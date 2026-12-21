"""Dream-Team Policy Distillation + DAgger + Buffer-Prefilled SAC.

Combines specialist teachers into a single standard `policy_net.zip`
without modifying frozen `wrappers.py` or `policy.py`.

Default specialist routing:
  - ace              -> players/my_ace_v4    (20-0 specialist)
  - policy_01_share  -> players/my_ace_s203  (20-0, 0 DQ specialist)
  - lead             -> players/my_ace_s203  (17-2 specialist)
  - pursuit          -> players/my_ace_s203  (early-round coverage)
  - policy_02_share  -> players/my_ace_s203  (16-0 RL boss specialist)

Run inside templates/project_wvr:
  python distill_dreamteam.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

import arena

HERE = pathlib.Path(__file__).resolve().parent


def _arg(name: str):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


CFG = arena.load_config(_arg("--config"))
_given = _arg("--design")
DESIGN = arena.team_path(dict(CFG, red=_given) if _given else CFG, "red")
if isinstance(DESIGN, str) or not (DESIGN / "policy.py").exists():
    raise SystemExit(f"Invalid --design folder: {DESIGN}")

sys.path.insert(0, str(DESIGN))
from policy import Policy  # noqa: E402
from wrappers import ACTION_MODE, RewardFunction, Shaped, State  # noqa: E402


DEFAULT_ROUTES = [
    ("ace", "players/my_ace_v4", 1.6),
    ("players/policy_01_share", "players/my_ace_s203", 1.8),
    ("lead", "players/my_ace_s203", 1.6),
    ("pursuit", "players/my_ace_s203", 1.0),
    ("players/policy_02_share", "players/my_ace_s203", 1.4),
]

EARLY_TIER_NAMES = {"policy_01_share", "lead", "ace", "pursuit", "circler"}


class MultiOppArenaEnv(arena.ArenaEnv):
    """Balanced multi-opponent env for online SAC polish with early-round weights."""

    def __init__(self, start: dict, opponents: list[arena.Team], weights: list[float], *,
                 swap_seats=True, altitude_band_ft=1000.0,
                 action_mode="continuous", seed=None):
        self.opponents = list(opponents)
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / w.sum()
        self._pick_rng = np.random.default_rng(None if seed is None else seed + 777)
        super().__init__(
            start, self.opponents[0],
            swap_seats=swap_seats,
            altitude_band_ft=altitude_band_ft,
            action_mode=action_mode,
            seed=seed,
        )

    def sample(self, rng):
        idx = int(self._pick_rng.choice(len(self.opponents), p=self.probs))
        self.opponent = self.opponents[idx]
        return super().sample(rng)


def make_expanded_start(base_start: dict) -> dict:
    s = json.loads(json.dumps(base_start))
    rz = s.setdefault("randomize", {})
    rz["position_m"] = max(float(rz.get("position_m", 0)), 1500.0)
    rz["heading_deg"] = max(float(rz.get("heading_deg", 0)), 40.0)
    rz["speed_frac"] = max(float(rz.get("speed_frac", 0)), 0.15)
    return s


def parse_routes(route_args: list[str]) -> list[tuple[str, str, float]]:
    if not route_args:
        return list(DEFAULT_ROUTES)
    parsed = []
    for item in route_args:
        if "=" not in item:
            raise SystemExit(f"Invalid --route format (expected opp=teacher[:weight]): {item}")
        opp_s, rhs = item.split("=", 1)
        if ":" in rhs:
            t_s, w_s = rhs.rsplit(":", 1)
            weight = float(w_s)
        else:
            t_s, weight = rhs, 1.0
        parsed.append((opp_s, t_s, weight))
    return parsed


def load_teacher_models(routes: list[tuple[str, str, float]], device: str) -> dict[str, SAC]:
    models: dict[str, SAC] = {}
    for _, t_path, _ in routes:
        if t_path in models:
            continue
        p = HERE / t_path / "policy_net.zip"
        if not p.exists():
            raise SystemExit(f"Teacher weights not found: {p}")
        m = SAC.load(str(p), device=device)
        m.policy.set_training_mode(False)
        models[t_path] = m
    return models


@torch.no_grad()
def query_actor_det(model: SAC, state_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs_t = torch.as_tensor(state_np, dtype=torch.float32, device=model.device).unsqueeze(0)
    mu, log_std, _ = model.policy.actor.get_action_dist_params(obs_t)
    act = torch.tanh(mu).squeeze(0).cpu().numpy().astype(np.float32)
    ls = log_std.squeeze(0).cpu().numpy().astype(np.float32)
    return act, ls


def collect_specialist_wins(
    opp_team: arena.Team,
    teacher: SAC,
    weight: float,
    std_start: dict,
    exp_start: dict,
    alt_band: float,
    swap: bool,
    target_wins: int,
    max_attempts: int,
    seed_base: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], list[tuple], dict]:
    """Collect clean winning episodes (won=True & max_alt_err <= 920ft)."""
    env_std = Shaped(
        arena.ArenaEnv(std_start, opp_team, swap_seats=swap,
                       altitude_band_ft=alt_band, action_mode=ACTION_MODE),
        State(), RewardFunction(),
    )
    env_exp = Shaped(
        arena.ArenaEnv(exp_start, opp_team, swap_seats=swap,
                       altitude_band_ft=alt_band, action_mode=ACTION_MODE),
        State(), RewardFunction(),
    )

    bc_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    rl_transitions: list[tuple] = []
    seats = arena.SIDES if swap else ("red",)

    wins, attempts, dqs = 0, 0, 0
    while wins < target_wins and attempts < max_attempts:
        use_std = (attempts % 3 == 0)
        env = env_std if use_std else env_exp
        seat = seats[attempts % len(seats)]
        s, _ = env.reset(seed=seed_base + attempts, options={"seat": seat})

        ep_bc = []
        ep_rl = []
        max_alt_err = 0.0
        won = False

        while True:
            act, ls = query_actor_det(teacher, s)
            ns, rew, term, trunc, info = env.step(act)
            alt_err = abs(float(info.get("own_alt", 20_000.0)) - 20_000.0)
            if alt_err > max_alt_err:
                max_alt_err = alt_err

            ep_bc.append((s.copy(), act.copy(), ls.copy(), weight))
            ep_rl.append((s.copy(), ns.copy(), act.copy(), float(rew), bool(term), bool(trunc)))
            s = ns

            if term or trunc:
                won = bool(info.get("won") is True)
                if (info.get("won") is False) and max_alt_err > 950.0:
                    dqs += 1
                break

        attempts += 1
        # Keep strictly clean winning episodes with safe altitude margin
        if won and max_alt_err <= 920.0:
            wins += 1
            bc_samples.extend(ep_bc)
            rl_transitions.extend(ep_rl)

    stats = dict(wins=wins, attempts=attempts, dqs=dqs, steps=len(bc_samples))
    return bc_samples, rl_transitions, stats


def collect_dagger_corrections(
    student: SAC,
    opp_team: arena.Team,
    teacher: SAC,
    weight: float,
    std_start: dict,
    exp_start: dict,
    alt_band: float,
    swap: bool,
    n_episodes: int,
    seed_base: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], list[tuple], dict]:
    """Roll out student on-policy; query specialist teacher at every visited state."""
    student.policy.set_training_mode(False)
    env_std = Shaped(
        arena.ArenaEnv(std_start, opp_team, swap_seats=swap,
                       altitude_band_ft=alt_band, action_mode=ACTION_MODE),
        State(), RewardFunction(),
    )
    env_exp = Shaped(
        arena.ArenaEnv(exp_start, opp_team, swap_seats=swap,
                       altitude_band_ft=alt_band, action_mode=ACTION_MODE),
        State(), RewardFunction(),
    )

    bc_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    rl_transitions: list[tuple] = []
    seats = arena.SIDES if swap else ("red",)
    wins, losses, mutuals, dqs = 0, 0, 0, 0

    for i in range(n_episodes):
        env = env_std if (i % 2 == 0) else env_exp
        seat = seats[i % len(seats)]
        s, _ = env.reset(seed=seed_base + i, options={"seat": seat})
        max_alt_err = 0.0

        while True:
            stu_act, _ = query_actor_det(student, s)
            t_act, t_ls = query_actor_det(teacher, s)
            ns, rew, term, trunc, info = env.step(stu_act)
            alt_err = abs(float(info.get("own_alt", 20_000.0)) - 20_000.0)
            if alt_err > max_alt_err:
                max_alt_err = alt_err

            # Extra weight on states where student deviates from teacher
            diff = float(np.mean(np.abs(stu_act - t_act)))
            sample_w = weight * (1.0 + 1.5 * min(diff, 1.0))
            bc_samples.append((s.copy(), t_act.copy(), t_ls.copy(), sample_w))
            rl_transitions.append((s.copy(), ns.copy(), stu_act.copy(), float(rew), bool(term), bool(trunc)))
            s = ns

            if term or trunc:
                if info.get("won") is True:
                    wins += 1
                elif info.get("outcome") == "mutual":
                    mutuals += 1
                else:
                    losses += 1
                    if max_alt_err > 950.0:
                        dqs += 1
                break

    stats = dict(wins=wins, losses=losses, mutuals=mutuals, dqs=dqs, steps=len(bc_samples))
    return bc_samples, rl_transitions, stats


def train_actor_distillation(
    student: SAC,
    dataset: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> float:
    """Supervised policy distillation into SAC Actor (mu + log_std)."""
    device = student.device
    states = np.asarray([x[0] for x in dataset], dtype=np.float32)
    actions = np.asarray([x[1] for x in dataset], dtype=np.float32)
    log_stds = np.asarray([x[2] for x in dataset], dtype=np.float32)
    weights = np.asarray([x[3] for x in dataset], dtype=np.float32)
    weights = weights / max(float(weights.mean()), 1e-6)

    n = len(states)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(student.policy.actor.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    student.policy.actor.train()
    last_loss = 0.0
    for ep in range(epochs):
        perm = rng.permutation(n)
        ep_loss, batches = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            obs_t = torch.as_tensor(states[idx], device=device)
            act_t = torch.as_tensor(actions[idx], device=device)
            ls_t = torch.as_tensor(log_stds[idx], device=device)
            w_t = torch.as_tensor(weights[idx], device=device).unsqueeze(1)

            mu, pred_ls, _ = student.policy.actor.get_action_dist_params(obs_t)
            pred_act = torch.tanh(mu)

            act_loss = F.smooth_l1_loss(pred_act, act_t, reduction="none", beta=0.05)
            ls_loss = F.mse_loss(pred_ls, ls_t, reduction="none")
            loss = (w_t * (act_loss + 0.05 * ls_loss)).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.policy.actor.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item())
            batches += 1
        scheduler.step()
        last_loss = ep_loss / max(batches, 1)

    student.policy.set_training_mode(False)
    return last_loss


def prefill_replay_buffer(student: SAC, transitions: list[tuple]) -> int:
    """Populate SAC replay buffer with specialist & DAgger transitions."""
    rb = student.replay_buffer
    cap = rb.buffer_size
    if len(transitions) > cap:
        transitions = transitions[-cap:]
    for s, ns, act, rew, term, trunc in transitions:
        done = bool(term or trunc)
        info = {"TimeLimit.truncated": bool(trunc and not term)}
        if trunc and not term:
            info["terminal_observation"] = ns
        rb.add(
            s.reshape(1, -1),
            ns.reshape(1, -1),
            act.reshape(1, -1),
            np.array([rew], dtype=np.float32),
            np.array([float(done)], dtype=np.float32),
            [info],
        )
    return rb.size()


def warmup_critic_only(student: SAC, steps: int, batch_size: int = 256, lr: float = 1e-4) -> float:
    """Train SAC critic on prefilled buffer while keeping distilled actor frozen."""
    if student.replay_buffer.size() < batch_size:
        return 0.0

    for p in student.policy.actor.parameters():
        p.requires_grad_(False)
    student.policy.actor.eval()
    student.policy.critic.train()

    if getattr(student, "log_ent_coef", None) is not None:
        student.log_ent_coef.data.fill_(-3.0)
        ent_coef = torch.exp(student.log_ent_coef.detach())
    else:
        ent_coef = torch.tensor(0.05, device=student.device)

    for g in student.policy.critic.optimizer.param_groups:
        g["lr"] = lr

    tau = float(student.tau)
    gamma = float(student.gamma)
    losses = []

    for _ in range(steps):
        data = student.replay_buffer.sample(batch_size)
        with torch.no_grad():
            next_actions, next_log_prob = student.policy.actor.action_log_prob(data.next_observations)
            next_q = torch.cat(student.policy.critic_target(data.next_observations, next_actions), dim=1)
            next_q, _ = torch.min(next_q, dim=1, keepdim=True)
            next_q = next_q - ent_coef * next_log_prob.reshape(-1, 1)
            target_q = data.rewards + (1.0 - data.dones) * gamma * next_q

        curr_q = student.policy.critic(data.observations, data.actions)
        critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in curr_q)

        student.policy.critic.optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(student.policy.critic.parameters(), 5.0)
        student.policy.critic.optimizer.step()

        for p, tp in zip(student.policy.critic.parameters(), student.policy.critic_target.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        losses.append(float(critic_loss.item()))

    for p in student.policy.actor.parameters():
        p.requires_grad_(True)
    student.policy.set_training_mode(False)
    return float(np.mean(losses)) if losses else 0.0


def evaluate_early_weighted(
    policy_obj: Policy,
    start: dict,
    opponents: list[arena.Team],
    alt_band: float,
    swap: bool,
    n_per_opp: int,
    seed0: int = 900_000,
) -> dict:
    """Evaluate with match.py rules + early-round weighted score & DQ count."""
    policy_obj.model.policy.set_training_mode(False)
    seats = arena.SIDES if swap else ("red",)
    half = max(1, n_per_opp // len(seats))

    per_opp = {}
    total_w, total_l, total_m, total_n, total_dq = 0, 0, 0, 0, 0
    weighted_score = 0.0

    for opp in opponents:
        env = arena.ArenaEnv(
            start, opp,
            swap_seats=swap,
            altitude_band_ft=alt_band,
            action_mode=ACTION_MODE,
        )
        w, l, m, dq = 0, 0, 0, 0
        for seat in seats:
            for i in range(half):
                obs, _ = env.reset(seed=seed0 + i, options={"seat": seat})
                max_alt_err = 0.0
                while True:
                    obs, _, term, trunc, info = env.step(policy_obj.act(obs))
                    alt_err = abs(float(info.get("own_alt", 20_000.0)) - 20_000.0)
                    if alt_err > max_alt_err:
                        max_alt_err = alt_err
                    if term or trunc:
                        if info.get("won") is True:
                            w += 1
                        elif info.get("outcome") == "mutual":
                            m += 1
                        else:
                            l += 1
                            if max_alt_err > 950.0:
                                dq += 1
                        break

        played = w + l + m
        per_opp[opp.name] = (w, l, m, dq)
        total_w += w
        total_l += l
        total_m += m
        total_n += played
        total_dq += dq

        if opp.name in EARLY_TIER_NAMES:
            weighted_score += (2.0 * w + 0.5 * m - 4.0 * l)
        else:
            weighted_score += (1.0 * w + 0.3 * m - 1.5 * l)

    weighted_score -= 25.0 * total_dq
    return dict(
        wins=total_w,
        losses=total_l,
        mutuals=total_m,
        n=total_n,
        dqs=total_dq,
        score=round(weighted_score, 2),
        per_opp=per_opp,
    )


def format_eval(ev: dict) -> str:
    detail = " ".join(
        f"{k}:{v[0]}W-{v[1]}L-{v[2]}M" + (f"(DQ{v[3]})" if v[3] else "")
        for k, v in ev["per_opp"].items()
    )
    return (
        f"score={ev['score']:>6.1f} | {ev['wins']}W-{ev['losses']}L-{ev['mutuals']}M/{ev['n']} "
        f"(DQ:{ev['dqs']}) | {detail}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Dream-Team Specialist Distillation + DAgger + SAC Polish")
    ap.add_argument("--config", default=None)
    ap.add_argument("--design", default=None)
    ap.add_argument("--route", action="append", default=[],
                    help="Custom routing opp=teacher_dir[:weight] (repeatable)")
    ap.add_argument("--wins-per-opp", type=int, default=25,
                    help="Clean winning episodes to collect per specialist (default: 25)")
    ap.add_argument("--dagger-rounds", type=int, default=2,
                    help="Number of DAgger on-policy correction rounds (default: 2)")
    ap.add_argument("--dagger-eps", type=int, default=12,
                    help="Student episodes per opponent per DAgger round (default: 12)")
    ap.add_argument("--bc-epochs", type=int, default=30,
                    help="Initial distillation epochs (default: 30)")
    ap.add_argument("--dagger-epochs", type=int, default=20,
                    help="Re-distillation epochs per DAgger round (default: 20)")
    ap.add_argument("--critic-warmup", type=int, default=2500,
                    help="Critic-only Bellman warmup steps on prefilled buffer (default: 2500)")
    ap.add_argument("--online-steps", type=int, default=50_000,
                    help="Short buffer-prefilled online SAC polish steps (0 to skip, default: 50000)")
    ap.add_argument("--online-lr", type=float, default=1e-5,
                    help="Learning rate for online SAC polish (default: 1e-5)")
    ap.add_argument("--val-per-opp", type=int, default=6,
                    help="Validation episodes per opponent (even number, default: 6)")
    ap.add_argument("--seed", type=int, default=501)
    ap.add_argument("--tag", default="dreamteam_v1")
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    swap = bool(CFG["swap_seats"])
    alt_band = float(CFG["altitude_band_ft"] or 1000.0)
    std_start = CFG["start"]
    exp_start = make_expanded_start(std_start)

    routes = parse_routes(args.route)
    teachers = load_teacher_models(routes, device)

    opponents: list[arena.Team] = []
    opp_teachers: list[SAC] = []
    opp_weights: list[float] = []
    for opp_entry, t_path, w in routes:
        p = arena.team_path(dict(CFG, blue=opp_entry), "blue")
        opponents.append(arena.load_team(p))
        opp_teachers.append(teachers[t_path])
        opp_weights.append(w)

    out_dir = HERE / "results" / DESIGN.name / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print("==========================================================================")
    print(f"DREAM-TEAM DISTILLATION -> {out_dir}")
    for opp, (_, t_path, w) in zip(opponents, routes):
        print(f"  Route: {opp.name:<18} <- {t_path:<24} (weight={w})")
    print("==========================================================================", flush=True)

    # Create fresh student SAC with exact frozen Policy architecture
    def make_online_env(seed=None, shaped=True):
        env = MultiOppArenaEnv(
            exp_start, opponents, opp_weights,
            swap_seats=swap, altitude_band_ft=alt_band,
            action_mode=ACTION_MODE, seed=seed,
        )
        return Shaped(env, State(), RewardFunction()) if shaped else env

    student = Policy.make_learner(make_online_env, args.seed, device)
    student_policy = Policy(model=student)

    # -------------------------------------------------------------------------
    # Phase 1: Collect strictly winning, 0-DQ specialist trajectories
    # -------------------------------------------------------------------------
    print("\n[Phase 1] Collecting clean winning specialist trajectories...", flush=True)
    bc_dataset: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    rl_dataset: list[tuple] = []

    for idx, (opp, teacher, w) in enumerate(zip(opponents, opp_teachers, opp_weights)):
        bc_part, rl_part, st = collect_specialist_wins(
            opp, teacher, w, std_start, exp_start, alt_band, swap,
            target_wins=args.wins_per_opp,
            max_attempts=args.wins_per_opp * 3,
            seed_base=args.seed * 1000 + idx * 200,
        )
        bc_dataset.extend(bc_part)
        rl_dataset.extend(rl_part)
        print(
            f"  {opp.name:<18} | clean wins: {st['wins']:>2}/{st['attempts']:<2} "
            f"(DQ:{st['dqs']}) | +{st['steps']:>6,} steps | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Phase 2: Initial Distillation + DAgger Correction Rounds
    # -------------------------------------------------------------------------
    print(f"\n[Phase 2] Initial Actor distillation on {len(bc_dataset):,} steps ({args.bc_epochs} epochs)...", flush=True)
    loss0 = train_actor_distillation(student, bc_dataset, args.bc_epochs, 512, 3e-4, args.seed)
    ev = evaluate_early_weighted(student_policy, std_start, opponents, alt_band, swap, args.val_per_opp)
    print(f"  BC Init   | loss={loss0:.5f} | {format_eval(ev)} | {(time.time()-t0)/60:.1f}m *BEST*", flush=True)

    best_score = ev["score"]
    best_stage = "bc_init"
    student.save(out_dir / "policy_net")
    student.save(out_dir / "policy_net_dagger")

    for r in range(1, args.dagger_rounds + 1):
        print(f"\n[Phase 2.{r}] DAgger round {r}/{args.dagger_rounds} (student rollout + teacher correction)...", flush=True)
        for idx, (opp, teacher, w) in enumerate(zip(opponents, opp_teachers, opp_weights)):
            bc_part, rl_part, st = collect_dagger_corrections(
                student, opp, teacher, w, std_start, exp_start, alt_band, swap,
                n_episodes=args.dagger_eps,
                seed_base=args.seed * 1000 + r * 5000 + idx * 200,
            )
            bc_dataset.extend(bc_part)
            rl_dataset.extend(rl_part)
            print(
                f"  DAgger {opp.name:<16} | stu={st['wins']}W-{st['losses']}L-{st['mutuals']}M "
                f"(DQ:{st['dqs']}) | +{st['steps']:>5,} corrected steps",
                flush=True,
            )

        loss_r = train_actor_distillation(
            student, bc_dataset, args.dagger_epochs, 512, 2e-4 / r, args.seed + r
        )
        ev = evaluate_early_weighted(student_policy, std_start, opponents, alt_band, swap, args.val_per_opp)
        marker = ""
        if ev["score"] >= best_score:
            best_score = ev["score"]
            best_stage = f"dagger_r{r}"
            student.save(out_dir / "policy_net")
            student.save(out_dir / "policy_net_dagger")
            marker = " *BEST*"
        print(f"  DAgger r{r} | loss={loss_r:.5f} | {format_eval(ev)} | {(time.time()-t0)/60:.1f}m{marker}", flush=True)

    # Reload best DAgger weights before Phase 3
    best_dagger_zip = out_dir / "policy_net_dagger.zip"
    if best_dagger_zip.exists():
        student = SAC.load(
            str(best_dagger_zip),
            env=Monitor(make_online_env(args.seed + 99)),
            device=device,
            custom_objects={
                "learning_rate": args.online_lr,
                "lr_schedule": lambda _: args.online_lr,
            },
        )
        student_policy = Policy(model=student)

    # -------------------------------------------------------------------------
    # Phase 3: Prefill Replay Buffer + Critic-Only Warmup + Short Online SAC
    # -------------------------------------------------------------------------
    if args.online_steps > 0:
        print(f"\n[Phase 3] Prefilling replay buffer ({len(rl_dataset):,} transitions) + Critic warmup...", flush=True)
        n_buf = prefill_replay_buffer(student, rl_dataset)
        c_loss = warmup_critic_only(student, steps=args.critic_warmup, batch_size=256, lr=1e-4)
        print(
            f"  Buffer filled: {n_buf:,} / {student.replay_buffer.buffer_size:,} | "
            f"Critic warmup ({args.critic_warmup} steps) avg_loss={c_loss:.4f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )

        student.learning_starts = 0
        student.learning_rate = args.online_lr
        student.lr_schedule = lambda _: args.online_lr

        chunk = 25_000
        n_chunks = max(1, args.online_steps // chunk)
        for ci in range(1, n_chunks + 1):
            student.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
            ev = evaluate_early_weighted(student_policy, std_start, opponents, alt_band, swap, args.val_per_opp)
            marker = ""
            if ev["score"] > best_score:
                best_score = ev["score"]
                best_stage = f"online_{ci * chunk}"
                student.save(out_dir / "policy_net")
                marker = " *BEST*"
            print(
                f"  Online {ci * chunk:>6,} | {format_eval(ev)} | {(time.time()-t0)/60:.1f}m{marker}",
                flush=True,
            )

    summary = dict(
        tag=args.tag,
        best_stage=best_stage,
        best_score=best_score,
        bc_samples=len(bc_dataset),
        rl_transitions=len(rl_dataset),
        minutes=round((time.time() - t0) / 60, 1),
        routes=routes,
    )
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2))
    print("\n==========================================================================")
    print(f"DONE ({summary['minutes']}m) | Best stage: {best_stage} (score={best_score})")
    print(f"  Best overall : {out_dir / 'policy_net.zip'}")
    print(f"  Best DAgger  : {out_dir / 'policy_net_dagger.zip'}")
    print("==========================================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())