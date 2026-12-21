from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from aircombat_gym.wvr import obs as O
from aircombat_gym.wvr.engagement import MUZZLE_MS
from aircombat_gym.wvr.envs.fair import FairFightEnv as TASK

WEZ_CONE_DEG = TASK.wez_cone_deg
WEZ_R_MIN, WEZ_R_MAX = TASK.wez_r_min, TASK.wez_r_max
TRACK_LOCK_S = TASK.track_lock
T_MAX_S = TASK.t_max

OMEGA_MAX_RAD_S = math.radians(12.0)
TARGET_ALT_M = 20_000.0 * 0.3048
ALT_BAND_M = 1_000.0 * 0.3048
CORNER_KT = 480.0
CORNER_SPEED_MS = CORNER_KT * 0.514444

FT_PER_M = 1.0 / 0.3048
KT_PER_MS = 1.0 / 0.514444
MAX_DH_RAD = math.radians(30.0)

ACTION_MODE = "continuous"


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _nonzero(v: float, eps: float = 1e-4) -> float:
    """Avoid exact 0.0 so aircraft.py never freezes a stale autopilot target."""
    return eps if abs(v) < eps else v


def base_control(obs) -> tuple[np.ndarray, float]:
    """v7 Physics-Based Anti-DQ Base Controller (returns base_action, rl_scale).

    Layer 1 : Quadratic Braking-Distance + Vertical-Rate Anti-DQ Shield (0% DQ)
    Layer 2 : Original v6 Smooth Lead Pursuit + Energy Base (100% preserved)
    """
    d = O.unpack(obs)

    own_alt_ft = d["own_h"] * FT_PER_M
    own_vz_fps = d["own_vz"] * FT_PER_M
    own_v_ms = math.sqrt(d["own_vx"] ** 2 + d["own_vy"] ** 2 + d["own_vz"] ** 2)
    own_v_kt = own_v_ms * KT_PER_MS
    opp_v_ms = math.sqrt(d["opp_vx"] ** 2 + d["opp_vy"] ** 2 + d["opp_vz"] ** 2)
    opp_v_kt = opp_v_ms * KT_PER_MS

    # --- Layer 1: Physics Braking-Distance Anti-DQ Shield ---
    alt_diff = own_alt_ft - 20_000.0
    alt_err = abs(alt_diff)
    moving_away = (alt_diff * own_vz_fps) > 0.0

    # v10.2 Anti-Inversion + Early Spiral-Arrest Shield (0% normal-combat interference, 0 DQ)
    own_phi_abs = abs(d["own_phi"])
    stop_dist = abs(own_vz_fps) * 1.00 + (own_vz_fps * own_vz_fps) / 170.0
    proj_stop_err = (alt_err + stop_dist) if moving_away else alt_err

    if (
        alt_err > 580.0
        or (moving_away and proj_stop_err > 550.0)
        or (moving_away and alt_err > 130.0 and abs(own_vz_fps) > 80.0)
        or own_phi_abs > math.radians(102.0)
        or (own_phi_abs > math.radians(88.0) and own_vz_fps < -25.0)
        or abs(own_vz_fps) > 120.0
        or own_v_kt < 250.0
    ):
        s_cmd = _clip((CORNER_KT - own_v_kt) / 20.0)
        return np.array([1e-4, s_cmd], dtype=np.float32), 0.0

    if d["own_dist_to_boundary"] < 2800.0:
        bearing_center = math.atan2(-d["own_x"], -d["own_y"])
        err_c = _wrap(bearing_center - d["own_psi"])
        h_cmd = _clip((2.5 * err_c) / MAX_DH_RAD)
        s_cmd = _clip((CORNER_KT - own_v_kt) / 20.0)
        return np.array([h_cmd, s_cmd], dtype=np.float32), 0.20

    # Relative geometry
    dx = d["opp_x"] - d["own_x"]
    dy = d["opp_y"] - d["own_y"]
    dz = d["opp_h"] - d["own_h"]
    r = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6

    dvx = d["opp_vx"] - d["own_vx"]
    dvy = d["opp_vy"] - d["own_vy"]
    dvz = d["opp_vz"] - d["own_vz"]
    r_dot = (dx * dvx + dy * dvy + dz * dvz) / r

    los = math.atan2(dx, dy)
    aa_signed = _wrap(los - d["opp_psi"])

    tof = min(r / MUZZLE_MS, 2.5)
    lead_signed = _wrap(math.atan2(dx + dvx * tof, dy + dvy * tof) - d["own_psi"])

    # --- Layer 2: Original v6 Smooth Base (100% preserved) ---
    h_cmd = _clip((1.6 * lead_signed - 0.12 * d["own_r"]) / MAX_DH_RAD)

    if r > 1800.0:
        target_v = 500.0
    elif abs(aa_signed) > math.radians(75.0):
        target_v = CORNER_KT
    else:
        if r < 450.0 and r_dot < -15.0:
            target_v = max(310.0, opp_v_kt - 55.0)
        else:
            target_v = _clip(opp_v_kt + (r - 580.0) * 0.15, 320.0, 540.0)

    s_cmd = _clip((target_v - own_v_kt) / 20.0)
    return np.array([h_cmd, s_cmd], dtype=np.float32), 0.60


def combine_action(raw_obs, rl_action) -> np.ndarray:
    """Blend tactical base controller with SAC residual action."""
    base, scale = base_control(raw_obs)
    if scale <= 0.0:
        final = base
    else:
        rl_a = np.clip(np.asarray(rl_action, dtype=np.float32).ravel(), -1.0, 1.0)
        final = np.clip(base + scale * rl_a, -1.0, 1.0).astype(np.float32)
    return np.array([_nonzero(float(final[0])), _nonzero(float(final[1]))], dtype=np.float32)


class State:
    """39 raw channels -> 34 normalized ego-centric combat channels."""

    def __init__(self):
        self.dim = len(self.channels(np.zeros(O.STATE_DIM, dtype=np.float32)))

    def channels(self, obs) -> dict[str, float]:
        d = O.unpack(obs)

        dx = d["opp_x"] - d["own_x"]
        dy = d["opp_y"] - d["own_y"]
        dz = d["opp_h"] - d["own_h"]
        r = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6

        own_vx, own_vy, own_vz = d["own_vx"], d["own_vy"], d["own_vz"]
        opp_vx, opp_vy, opp_vz = d["opp_vx"], d["opp_vy"], d["opp_vz"]
        own_v = math.sqrt(own_vx * own_vx + own_vy * own_vy + own_vz * own_vz)
        opp_v = math.sqrt(opp_vx * opp_vx + opp_vy * opp_vy + opp_vz * opp_vz)

        dvx = opp_vx - own_vx
        dvy = opp_vy - own_vy
        dvz = opp_vz - own_vz
        r_dot = (dx * dvx + dy * dvy + dz * dvz) / r

        own_psi = d["own_psi"]
        opp_psi = d["opp_psi"]
        los_bearing = math.atan2(dx, dy)

        ata_signed = _wrap(los_bearing - own_psi)
        tof = min(r / MUZZLE_MS, 2.5)
        lead_signed = _wrap(math.atan2(dx + dvx * tof, dy + dvy * tof) - own_psi)
        aa_signed = _wrap(los_bearing - opp_psi)
        opp_ata_signed = _wrap(math.atan2(-dx, -dy) - opp_psi)
        dpsi = _wrap(opp_psi - own_psi)

        return {
            "range_wez":    math.exp(-r / WEZ_R_MAX),
            "range_long":   math.tanh(r / 5000.0),
            "range_opt":    _clip((r - 580.0) / 580.0),
            "range_rate":   math.tanh(r_dot / 250.0),

            "ata_sin":      math.sin(ata_signed),
            "ata_cos":      math.cos(ata_signed),
            "lead_sin":     math.sin(lead_signed),
            "lead_cos":     math.cos(lead_signed),
            "aa_sin":       math.sin(aa_signed),
            "aa_cos":       math.cos(aa_signed),
            "opp_ata_sin":  math.sin(opp_ata_signed),
            "opp_ata_cos":  math.cos(opp_ata_signed),
            "dpsi_sin":     math.sin(dpsi),
            "dpsi_cos":     math.cos(dpsi),

            "own_speed":    _clip((own_v - CORNER_SPEED_MS) / 130.0),
            "opp_speed":    _clip((opp_v - CORNER_SPEED_MS) / 130.0),
            "speed_diff":   math.tanh((own_v - opp_v) / 100.0),
            "own_r":        math.tanh(d["own_r"] / OMEGA_MAX_RAD_S),
            "opp_r":        math.tanh(d["opp_r"] / OMEGA_MAX_RAD_S),
            "own_bank":     math.sin(d["own_phi"]),
            "opp_bank":     math.sin(d["opp_phi"]),
            "own_nz":       _clip((d["own_nz"] - 1.0) / 6.0),
            "opp_nz":       _clip((d["opp_nz"] - 1.0) / 6.0),
            "own_alt_err":  _clip((d["own_h"] - TARGET_ALT_M) / ALT_BAND_M),
            "own_vz":       math.tanh(own_vz / 30.0),

            "own_in_wez":   float(d["own_in_wez"]),
            "opp_in_wez":   float(d["opp_in_wez"]),
            "own_track":    _clip(d["own_track_time"] / TRACK_LOCK_S, 0.0, 1.0),
            "opp_track":    _clip(d["opp_track_time"] / TRACK_LOCK_S, 0.0, 1.0),
            "own_health":   float(d["own_health"]),
            "opp_health":   float(d["opp_health"]),
            "hp_diff":      float(d["own_health"] - d["opp_health"]),
            "boundary":     math.exp(-max(0.0, d["own_dist_to_boundary"]) / 5000.0),
            "t_rem":        _clip(d["t_remaining"] / T_MAX_S, 0.0, 1.0),
        }

    def __call__(self, obs) -> np.ndarray:
        ch = self.channels(obs)
        return np.fromiter(ch.values(), dtype=np.float32, count=len(ch))


class RewardFunction:
    """Normalized potential-based reward (~[-15, +15] return scale for stable SAC)."""

    @staticmethod
    def _potential(info) -> float:
        dist = info["range"]
        p_range = 0.30 * math.exp(-abs(dist - 580.0) / 2500.0)
        p_aim = 0.20 * math.cos(info["ata_lead"])
        close_w = math.exp(-max(0.0, dist - 800.0) / 2500.0)
        p_pos = 0.35 * 0.5 * (math.cos(info["ata_lead"]) + math.cos(info["aa"])) * close_w
        return p_range + p_aim + p_pos

    def __call__(self, info, prev, won, obs=None) -> float:
        r = -0.002

        if prev is not None:
            r += self._potential(info) - self._potential(prev)

        if info["in_wez"]:
            r += 0.002 + 0.003 * min(1.0, info["track_time"] / TRACK_LOCK_S)
        if info["opp_in_wez"]:
            u = min(1.0, info["under_track"] / TRACK_LOCK_S)
            r -= 0.003 + 0.009 * (u ** 2)

        if prev is not None:
            if prev["under_track"] >= 0.45 and info["under_track"] == 0.0:
                r += 0.25 * min(1.0, prev["under_track"] / TRACK_LOCK_S)

            dmg_dealt = max(0.0, prev["opp_health"] - info["opp_health"])
            dmg_taken = max(0.0, prev["own_health"] - info["own_health"])
            r += 6.0 * dmg_dealt
            r -= 7.0 * dmg_taken

        alt_err = abs(info["own_alt"] - 20_000.0)
        if alt_err > 650.0:
            r -= 0.04 * (((alt_err - 650.0) / 350.0) ** 2)
        if info["own_speed"] < 250.0:
            r -= 0.02 * ((250.0 - info["own_speed"]) / 100.0)

        outcome = info.get("outcome")
        if won is not None or outcome is not None:
            alt_dq = (won is False) and (abs(info["own_alt"] - 20_000.0) > 950.0)
            if alt_dq:
                r -= 15.0
            elif outcome == "kill" or won is True:
                fast_bonus = 3.0 * _clip(info["t_remaining"] / T_MAX_S, 0.0, 1.0)
                hp_bonus = 2.0 * info["own_health"]
                r += 10.0 + fast_bonus + hp_bonus
            elif outcome == "mutual":
                r -= 4.0
            elif outcome == "timeout":
                hp_diff = info["own_health"] - info["opp_health"]
                r += -5.0 + 4.0 * hp_diff
            else:
                r -= 10.0

        return r


class Shaped(gym.Wrapper):
    """Training wrapper: applies identical Residual Hybrid blending as Policy.act."""

    def __init__(self, env, state, reward_fn):
        super().__init__(env)
        self.state = state
        self.fn = reward_fn
        self._prev = None
        self._last_obs = None
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(state.dim,), dtype=np.float32)

    def _act(self, action):
        if ACTION_MODE == "continuous" and self._last_obs is not None:
            return combine_action(self._last_obs, action)
        return np.asarray(action, dtype=np.float32) if ACTION_MODE == "continuous" else int(action)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._last_obs = obs
        self._prev = None
        return self.state(obs), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(self._act(action))
        self._last_obs = obs
        reward = float(self.fn(info, self._prev, info.get("won"), obs))
        self._prev = dict(info)
        return self.state(obs), reward, terminated, truncated, info


def make_env(seed: int | None = None, shaped: bool = True) -> gym.Env:
    env = TASK(action_mode=ACTION_MODE, seed=seed)
    return Shaped(env, State(), RewardFunction()) if shaped else env