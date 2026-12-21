from __future__ import annotations

import math
import numpy as np

from aircombat_gym.wvr import obs as O
from aircombat_gym.wvr.engagement import MUZZLE_MS

FT_PER_M = 1.0 / 0.3048
KT_PER_MS = 1.0 / 0.514444
MAX_DH_RAD = math.radians(30.0)
CORNER_KT = 480.0
HP_LEAD_RUN = 0.021  # official 120s judgment threshold is 0.02


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _nonzero(v: float, eps: float = 1e-4) -> float:
    return eps if abs(v) < eps else v


def _safety_shield(d: dict) -> np.ndarray | None:
    own_alt_ft = d["own_h"] * FT_PER_M
    own_vz_fps = d["own_vz"] * FT_PER_M
    own_v_kt = math.sqrt(d["own_vx"]**2 + d["own_vy"]**2 + d["own_vz"]**2) * KT_PER_MS
    alt_diff = own_alt_ft - 20_000.0
    alt_err = abs(alt_diff)
    moving_away = (alt_diff * own_vz_fps) > 0.0
    stop_dist = abs(own_vz_fps) * 0.65 + (own_vz_fps * own_vz_fps) / 240.0
    proj_stop_err = (alt_err + stop_dist) if moving_away else alt_err
    if (
        alt_err > 780.0
        or (moving_away and proj_stop_err > 760.0)
        or (moving_away and alt_err > 160.0 and abs(own_vz_fps) > 120.0)
        or own_v_kt < 245.0
    ):
        s_cmd = _clip((CORNER_KT - own_v_kt) / 20.0)
        return np.array([_nonzero(0.0), _nonzero(s_cmd)], dtype=np.float32)
    return None


def _evade_action(d: dict) -> np.ndarray:
    shield = _safety_shield(d)
    if shield is not None:
        return shield

    own_v_kt = math.sqrt(d["own_vx"]**2 + d["own_vy"]**2 + d["own_vz"]**2) * KT_PER_MS
    dx = d["opp_x"] - d["own_x"]
    dy = d["opp_y"] - d["own_y"]
    away = math.atan2(-dx, -dy)

    if d["own_dist_to_boundary"] < 5000.0:
        to_center = math.atan2(-d["own_x"], -d["own_y"])
        c1 = _wrap(to_center + 0.42 * math.pi)
        c2 = _wrap(to_center - 0.42 * math.pi)
        desired = c1 if abs(_wrap(c1 - away)) < abs(_wrap(c2 - away)) else c2
    else:
        desired = away

    err = _wrap(desired - d["own_psi"])
    h_cmd = _clip((1.6 * err - 0.12 * d["own_r"]) / MAX_DH_RAD)
    if abs(err) > math.radians(35.0):
        s_cmd = _clip((CORNER_KT - own_v_kt) / 20.0)
    else:
        s_cmd = 1.0  # full afterburner straight flee
    return np.array([_nonzero(h_cmd), _nonzero(s_cmd)], dtype=np.float32)


class Policy:
    ACTION_MODE = "continuous"

    def __init__(self, weights=None, device: str = "cpu", model=None):
        pass

    def act(self, obs):
        d = O.unpack(obs)
        if (d["own_health"] - d["opp_health"]) >= HP_LEAD_RUN:
            return _evade_action(d)

        shield = _safety_shield(d)
        if shield is not None:
            return shield

        own_v_kt = math.sqrt(d["own_vx"]**2 + d["own_vy"]**2 + d["own_vz"]**2) * KT_PER_MS
        if d["own_dist_to_boundary"] < 2800.0:
            to_center = math.atan2(-d["own_x"], -d["own_y"])
            err = _wrap(to_center - d["own_psi"])
            h_cmd = _clip((2.5 * err) / MAX_DH_RAD)
            s_cmd = _clip((CORNER_KT - own_v_kt) / 20.0)
            return np.array([_nonzero(h_cmd), _nonzero(s_cmd)], dtype=np.float32)

        dx = d["opp_x"] - d["own_x"]
        dy = d["opp_y"] - d["own_y"]
        dz = d["opp_h"] - d["own_h"]
        r = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
        dvx = d["opp_vx"] - d["own_vx"]
        dvy = d["opp_vy"] - d["own_vy"]
        tof = min(r / MUZZLE_MS, 2.5)
        lead = _wrap(math.atan2(dx + dvx * tof, dy + dvy * tof) - d["own_psi"])
        h_cmd = _clip((1.6 * lead - 0.12 * d["own_r"]) / MAX_DH_RAD)
        s_cmd = _clip((CORNER_KT - own_v_kt) / 20.0)
        return np.array([_nonzero(h_cmd), _nonzero(s_cmd)], dtype=np.float32)

    def __str__(self) -> str:
        return "Hit-and-Run (Lead -> Flee >=2.1% HP)"
