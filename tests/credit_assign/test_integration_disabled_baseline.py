# Copyright 2025 verl-agent contributors
# Licensed under the Apache License, Version 2.0
"""When memory_credit is disabled the trainer integration must be a no-op."""

from __future__ import annotations

import numpy as np
import torch
from omegaconf import OmegaConf

from credit_assign import (
    TypedTransitionMemory,
    apply_memory_credit_advantage,
)


def _baseline_advantages(bsz: int, T: int) -> torch.Tensor:
    base = torch.linspace(-1.0, 1.0, steps=bsz).view(bsz, 1)
    mask = torch.ones(bsz, T)
    return base * mask


def test_disabled_returns_advantages_unchanged():
    bsz, T = 4, 8
    advantages = _baseline_advantages(bsz, T)
    response_mask = torch.ones(bsz, T)
    responses = torch.zeros(bsz, T, dtype=torch.long)

    cfg = OmegaConf.create({"algorithm": {"memory_credit": {"enabled": False}}})
    new_adv, metrics = apply_memory_credit_advantage(
        advantages=advantages,
        response_mask=response_mask,
        responses=responses,
        traj_uid=np.array(["u0"] * bsz),
        anchor_obs=np.array(["obs"] * bsz),
        step_index=np.arange(bsz, dtype=np.int64),
        episode_rewards=np.zeros(bsz),
        is_action_valid=np.ones(bsz, dtype=bool),
        raw_prompts=None,
        memory=TypedTransitionMemory(),
        config=cfg,
        iteration=0,
        tokenizer=None,
        env_name="webshop",
    )
    assert torch.equal(advantages, new_adv)
    assert metrics["memory_credit/enabled"] == 0


def test_warmup_does_not_modify_advantages_but_updates_memory():
    bsz, T = 6, 4
    advantages = torch.full((bsz, T), 0.5)
    response_mask = torch.ones(bsz, T)
    responses = torch.zeros(bsz, T, dtype=torch.long)
    traj_uid = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)
    step_index = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    anchor_obs = np.array(
        [
            "WebShop home page [Search Bar]",  # a, step 0
            "Page 1 (Total results: 50) B07ABC1234 red shirt",  # a, step 1
            "B07ABC1234 red shirt [Buy Now]",  # a, step 2
            "WebShop home page [Search Bar]",  # b, step 0
            "Page 1 (Total results: 50) B07ABC1234 red shirt",  # b, step 1
            "B07ABC1234 red shirt [Buy Now]",  # b, step 2
        ],
        dtype=object,
    )
    cfg = OmegaConf.create(
        {
            "algorithm": {
                "memory_credit": {
                    "enabled": True,
                    "env": "webshop",
                    "alpha": 0.05,
                    "kappa": 10.0,
                    "clip": 1.0,
                    "warmup_iters": 100,  # never apply
                    "gate": "none",
                    "score_timing": "after_update",
                    "update_mode": "cumulative",
                    "beta": 0.1,
                    "min_count": 1,
                    "max_size": None,
                    "min_std": 1e-6,
                    "log_top_edges": 0,
                }
            }
        }
    )
    memory = TypedTransitionMemory(min_count=1)

    class FakeTokenizer:
        def batch_decode(self, ids, skip_special_tokens=True):
            return ["<action>search[red shirt]</action>"] * ids.shape[0]

    new_adv, metrics = apply_memory_credit_advantage(
        advantages=advantages,
        response_mask=response_mask,
        responses=responses,
        traj_uid=traj_uid,
        anchor_obs=anchor_obs,
        step_index=step_index,
        episode_rewards=np.array([10.0] * 3 + [0.0] * 3),
        is_action_valid=np.ones(bsz, dtype=bool),
        raw_prompts=None,
        memory=memory,
        config=cfg,
        iteration=0,
        tokenizer=FakeTokenizer(),
        env_name="webshop",
    )
    assert torch.allclose(advantages, new_adv)
    assert metrics["memory_credit/enabled"] == 1
    assert metrics["memory_credit/applied"] == 0
    assert metrics["memory_credit/num_edges"] >= 1
