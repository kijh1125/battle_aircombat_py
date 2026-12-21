from __future__ import annotations

from collections import deque
import io
import math
import pathlib
import zipfile

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from aircombat_gym.wvr import obs as O
from wrappers import ACTION_MODE, State, combine_action

NET_ARCH = [256, 256]
ACTIVATION = torch.nn.ReLU

FT_PER_M = 1.0 / 0.3048
TARGET_ALT_FT = 20_000.0
T_MAX_S = 120.0
EMBEDDED_V5_KEY = "experts/v5_policy_net.zip"


def _resolve_zip_path(weights) -> pathlib.Path | None:
    if weights is None:
        return None
    p = pathlib.Path(weights)
    if p.is_file():
        return p
    pz = p.with_suffix(".zip")
    if pz.is_file():
        return pz
    return None


def _load_embedded_expert(zip_path: pathlib.Path | None, member: str, device: str):
    if zip_path is None:
        return None
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if member in zf.namelist():
                raw = zf.read(member)
                return SAC.load(io.BytesIO(raw), device=device)
    except Exception:
        return None
    return None


class Policy:

    ACTION_MODE = ACTION_MODE
    TOTAL_STEPS = 300_000

    @staticmethod
    def make_learner(make_env, seed: int, device: str):
        return SAC(
            "MlpPolicy",
            Monitor(make_env(seed)),
            seed=seed,
            device=device,
            learning_rate=1e-4,
            buffer_size=400_000,
            learning_starts=2_000,
            batch_size=256,
            gamma=0.995,
            tau=0.002,
            train_freq=4,
            gradient_steps=1,
            ent_coef="auto",
            target_entropy=-1.5,
            policy_kwargs=dict(net_arch=NET_ARCH, activation_fn=ACTIVATION),
            verbose=0,
        )

    def __init__(self, weights=None, device: str = "cpu", model=None):
        self.state = State()
        self.model = model if model is not None else SAC.load(weights, device=device)
        zip_path = _resolve_zip_path(weights) if model is None else None
        self.v5_model = _load_embedded_expert(zip_path, EMBEDDED_V5_KEY, device)

        # Calibrated Adaptive Dual-Expert Router (v7 primary <-> v5 counter-expert)
        self.active = "v7"
        self._v7_fail_score = 0.0
        self._v7_consec_nonwin = 0
        self._v7_recent = deque(maxlen=5)
        self._v5_games = 0
        self._v5_wins = 0
        self._v5_losses = 0

        # Episode penultimate-tick telemetry trackers
        self._ep_started = False
        self._ep_steps = 0
        self._last_t_rem = T_MAX_S
        self._last_own_hp = 1.0
        self._last_opp_hp = 1.0
        self._last_r = 5000.0
        self._last_alt_err = 0.0
        self._last_opp_alt_err = 0.0

    def _classify_finished_episode(self) -> tuple[str, bool]:
        hp_diff = self._last_own_hp - self._last_opp_hp

        # 1) True 120s timeout (official HP judge rule: +/- 0.02)
        if self._last_t_rem <= 1.5:
            if hp_diff > 0.02:
                return "win", False
            if hp_diff < -0.02:
                return "loss", True
            return "draw", (self._last_r > 2000.0)

        # 2) Altitude DQ check
        if self._last_alt_err >= 930.0:
            return "loss", False
        if self._last_opp_alt_err >= 900.0 and self._last_own_hp > 0.05:
            return "win", False

        # 3) Gun kill / death / mutual (calibrated to penultimate-tick HP telemetry)
        if self._last_opp_hp <= 0.035 and self._last_own_hp >= 0.04 and hp_diff >= 0.025:
            return "win", False
        if self._last_own_hp <= 0.035 and self._last_opp_hp >= 0.04 and hp_diff <= -0.025:
            return "loss", False
        if self._last_own_hp <= 0.04 and self._last_opp_hp <= 0.04:
            return "mutual", False
        if self._last_r < 180.0:
            return "mutual", False
        if hp_diff >= 0.08:
            return "win", False
        if hp_diff <= -0.08:
            return "loss", False
        return "mutual", False

    def _update_router(self, res: str, is_hnr_timeout: bool) -> None:
        if self.v5_model is None:
            return

        if self.active == "v7":
            recent_wins = sum(1 for x in self._v7_recent if x == "win")
            self._v7_recent.append(res)

            if res == "win":
                self._v7_fail_score = 0.0
                self._v7_consec_nonwin = 0
            elif res == "loss":
                self._v7_consec_nonwin += 1
                if is_hnr_timeout or recent_wins < 3:
                    self._v7_fail_score += 2.0
                else:
                    self._v7_fail_score += 1.0
            else:  # mutual or draw
                self._v7_consec_nonwin += 1
                if is_hnr_timeout:
                    self._v7_fail_score += 1.5
                elif self._v7_consec_nonwin >= 3:
                    self._v7_fail_score = 2.0
                elif self._v7_fail_score >= 1.0:
                    self._v7_fail_score += 1.0
                else:
                    self._v7_fail_score += 0.5

            if self._v7_fail_score >= 2.0:
                self.active = "v5"
                self._v5_games = 0
                self._v5_wins = 0
                self._v5_losses = 0
        else:
            self._v5_games += 1
            if res == "win":
                self._v5_wins += 1
            elif res == "loss":
                self._v5_losses += 1

            # Hold v5 for full remaining Bo10 (9 games), or bail if v5 struggles badly
            if self._v5_losses >= 3 or (self._v5_losses >= 2 and self._v5_wins == 0) or self._v5_games >= 9:
                self.active = "v7"
                self._v7_fail_score = 0.0
                self._v7_consec_nonwin = 0
                self._v7_recent.clear()

    def _track_obs(self, obs) -> None:
        d = O.unpack(obs)
        t_rem = float(d["t_remaining"])

        is_new_ep = self._ep_started and (
            t_rem > self._last_t_rem + 1.0
            or (t_rem >= T_MAX_S - 0.05 and self._ep_steps > 5)
        )
        if is_new_ep:
            res, is_hnr = self._classify_finished_episode()
            self._update_router(res, is_hnr)
            self._ep_steps = 0

        self._ep_started = True
        self._ep_steps += 1

        dx = float(d["opp_x"] - d["own_x"])
        dy = float(d["opp_y"] - d["own_y"])
        dz = float(d["opp_h"] - d["own_h"])

        self._last_t_rem = t_rem
        self._last_own_hp = float(d["own_health"])
        self._last_opp_hp = float(d["opp_health"])
        self._last_r = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
        self._last_alt_err = abs(float(d["own_h"]) * FT_PER_M - TARGET_ALT_FT)
        self._last_opp_alt_err = abs(float(d["opp_h"]) * FT_PER_M - TARGET_ALT_FT)

    def act(self, obs):
        if self.v5_model is not None:
            self._track_obs(obs)
            net = self.v5_model if self.active == "v5" else self.model
        else:
            net = self.model

        rl_a, _ = net.predict(self.state(obs), deterministic=True)
        if ACTION_MODE == "discrete":
            return int(rl_a)
        return combine_action(obs, rl_a)

    def __str__(self) -> str:
        arch = getattr(self.model.policy, "net_arch", NET_ARCH)
        act_dim = (
            self.model.action_space.n
            if ACTION_MODE == "discrete"
            else self.model.action_space.shape[0]
        )
        tag = "Adaptive-MoE-v10.1[v7+v5]" if self.v5_model is not None else "Residual-SAC"
        return f"{tag} {self.state.dim}->{arch}->{act_dim}"
