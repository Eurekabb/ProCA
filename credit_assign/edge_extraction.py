# Copyright 2025 verl-agent contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
"""Trajectory-aligned typed transition edge extraction.

A trajectory is represented as an ordered list of step dicts, one per agent
environment step. Each dict should contain at minimum:

    {
        "obs": str,             # observation BEFORE the action (anchor_obs)
        "action_text": str,     # the agent's response text (or projected action)
        "info": dict | None,    # optional info from env (won, available_actions, ...)
        "reward": float | None, # optional per-step reward
        "done": bool | None,    # optional terminal flag for the NEXT state
        "task": str | None,     # optional task description
    }

The output is a list of edges with the same length as the input trajectory.
Each edge is ``(v_pre, action_pattern, v_post)``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .webshop_abstraction import (
    abstract_webshop_action,
    abstract_webshop_state,
    STATE_TERM_FAILURE,
    STATE_TERM_SUCCESS,
)


Edge = Tuple[str, str, str]


SUPPORTED_ENVS = ("webshop",)


def _normalize_env_name(env_name: str) -> str:
    return (env_name or "").strip().lower()


def extract_transition_edges(
    trajectory: Sequence[Dict[str, Any]],
    env_name: str,
    final_episode_reward: Optional[float] = None,
) -> List[Edge]:
    """Extract typed transition edges aligned with agent environment steps.

    Args:
        trajectory: ordered list of step dicts (see module docstring).
        env_name: which environment-specific abstraction to use. Currently
            only ``webshop`` is supported; other envs return an empty list and
            log a warning at the call site.
        final_episode_reward: optional final trajectory reward used to
            disambiguate terminal_success vs terminal_failure when the per-step
            ``reward`` / ``info["won"]`` are missing on the last step.

    Returns:
        List of edges aligned with steps. Length equals ``len(trajectory)``.
    """
    env_key = _normalize_env_name(env_name)
    if env_key not in SUPPORTED_ENVS:
        return []

    if not trajectory:
        return []

    history: List[Dict[str, Any]] = []
    edges: List[Edge] = []
    n = len(trajectory)

    # Pre-compute v_pre for each step.
    v_list: List[str] = []
    for t, step in enumerate(trajectory):
        obs = step.get("obs", "")
        info = step.get("info") or {}
        task = step.get("task") or ""
        v = abstract_webshop_state(
            observation=obs,
            history=history,
            task=task,
            info=info,
            done=False,
            reward=None,
        )
        v_list.append(v)
        history = list(history) + [{"action": step.get("action_text", "")}]

    # Compute action labels.
    k_list: List[str] = []
    for t, step in enumerate(trajectory):
        action_text = step.get("action_text", "")
        obs = step.get("obs", "")
        task = step.get("task") or ""
        info = step.get("info") or {}
        k = abstract_webshop_action(
            action=action_text,
            observation=obs,
            task=task,
            info=info,
        )
        k_list.append(k)

    # Compute v_post for each step. v_post[t] is v_pre[t+1] when t < n-1.
    # For the last step, derive a terminal label from done/reward signals.
    for t in range(n):
        v_pre = v_list[t]
        action_label = k_list[t]
        if t + 1 < n:
            v_post = v_list[t + 1]
        else:
            step = trajectory[t]
            step_info = step.get("info") or {}
            # Prefer info["won"] when present, else infer from final episode reward.
            won = bool(step_info.get("won", False))
            done = bool(step.get("done", True))  # last step; assume terminal-ish
            reward = step.get("reward", None)
            if not won and final_episode_reward is not None and final_episode_reward > 0:
                # WebShop sets the terminal reward to 10 only on success, so a
                # positive episode reward unambiguously implies a win.
                won = True
            # Make a shallow copy of info with the inferred ``won`` flag so the
            # state abstraction sees a consistent terminal signal.
            info = dict(step_info)
            info["won"] = won
            effective_reward = reward
            if effective_reward is None and final_episode_reward is not None:
                effective_reward = final_episode_reward
            v_post = abstract_webshop_state(
                observation=step.get("obs", ""),
                history=history,
                task=step.get("task") or "",
                info=info,
                done=done,
                reward=effective_reward,
            )
            # Defensive fallback if the abstraction could not commit.
            if v_post not in (STATE_TERM_SUCCESS, STATE_TERM_FAILURE):
                v_post = STATE_TERM_SUCCESS if won else STATE_TERM_FAILURE
        edges.append((str(v_pre), str(action_label), str(v_post)))

    return edges
