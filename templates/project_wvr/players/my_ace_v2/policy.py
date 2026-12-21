from __future__ import annotations

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from wrappers import ACTION_MODE, State, combine_action

NET_ARCH = [256, 256]
ACTIVATION = torch.nn.ReLU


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

    def act(self, obs):
        rl_a, _ = self.model.predict(self.state(obs), deterministic=True)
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
        return f"Residual-SAC {self.state.dim}->{arch}->{act_dim}"