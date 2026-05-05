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
"""Integration glue between TypedTransitionMemory and the trainer flow.

This module is intentionally framework-light: it works with any object that
exposes ``advantages``, ``response_mask``, ``responses`` tensors and
``traj_uid``, ``anchor_obs`` arrays in shape ``(B, ...)``. In practice it is
called on a ``DataProto`` after ``compute_advantage``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .edge_extraction import extract_transition_edges
from .typed_transition_memory import TypedTransitionMemory


def _safe_decode_responses(
    responses: torch.Tensor, tokenizer
) -> List[str]:
    if tokenizer is None:
        return ["" for _ in range(responses.shape[0])]
    try:
        return tokenizer.batch_decode(responses, skip_special_tokens=True)
    except Exception:
        out: List[str] = []
        for r in responses:
            try:
                out.append(tokenizer.decode(r, skip_special_tokens=True))
            except Exception:
                out.append("")
        return out


def _outcome_gate(adv: float, gate: str) -> float:
    if gate == "none":
        return 1.0
    if gate == "positive":
        return 1.0 if adv > 0 else 0.0
    if gate == "sigmoid":
        try:
            return float(1.0 / (1.0 + math.exp(-float(adv))))
        except OverflowError:
            return 0.0 if adv < 0 else 1.0
    return 1.0


def _per_row_episode_advantage(
    advantages: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    """Recover the scalar ``A_i^E`` per row from a broadcast ``(B, T)`` advantage tensor.

    Uses the average over masked tokens; for GRPO/DAPO this is just the
    broadcast scalar value.
    """
    if advantages is None:
        raise ValueError("advantages tensor is required")
    mask = response_mask.to(advantages.dtype)
    denom = mask.sum(dim=-1).clamp(min=1.0)
    return (advantages * mask).sum(dim=-1) / denom


def apply_memory_credit_advantage(
    *,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    responses: torch.Tensor,
    traj_uid: np.ndarray,
    anchor_obs: np.ndarray,
    step_index: Optional[np.ndarray],
    episode_rewards: Optional[np.ndarray],
    is_action_valid: Optional[np.ndarray],
    raw_prompts: Optional[np.ndarray],
    memory: TypedTransitionMemory,
    config,
    iteration: int,
    tokenizer,
    env_name: str,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Update memory with the current rollout batch and modify ``advantages``.

    Returns the modified advantages tensor (same shape as input) and a metrics
    dict suitable for logging. The function is a no-op when
    ``config.algorithm.memory_credit.enabled`` is False.
    """
    metrics: Dict[str, Any] = {}
    cfg = config.algorithm.memory_credit
    if not bool(getattr(cfg, "enabled", False)):
        metrics["memory_credit/enabled"] = 0
        return advantages, metrics

    metrics["memory_credit/enabled"] = 1
    metrics["memory_credit/score_timing"] = str(getattr(cfg, "score_timing", "after_update"))
    metrics["memory_credit/update_mode"] = str(getattr(cfg, "update_mode", "cumulative"))
    metrics["memory_credit/alpha"] = float(getattr(cfg, "alpha", 0.05))

    env_supported = (env_name or "").strip().lower() == str(getattr(cfg, "env", "webshop")).strip().lower()
    if not env_supported:
        metrics["memory_credit/skipped_env_mismatch"] = 1
        return advantages, metrics

    bsz = int(advantages.shape[0])
    if bsz == 0:
        return advantages, metrics

    # 1. Decode responses for action text.
    response_texts = _safe_decode_responses(responses, tokenizer)

    # 2. Extract per-row task description from raw_prompt when available.
    def _task_from_prompt(prompt_obj) -> str:
        try:
            if prompt_obj is None:
                return ""
            text = ""
            if isinstance(prompt_obj, (list, tuple)) and prompt_obj:
                first = prompt_obj[0]
                if isinstance(first, dict):
                    text = str(first.get("content", ""))
                else:
                    text = str(first)
            else:
                text = str(prompt_obj)
            marker = "Your task is to: "
            idx = text.find(marker)
            if idx == -1:
                return ""
            tail = text[idx + len(marker):]
            stop = tail.find("\n")
            return tail[:stop].strip().rstrip(".") if stop != -1 else tail.strip().rstrip(".")
        except Exception:
            return ""

    tasks_per_row: List[str] = []
    if raw_prompts is not None:
        for i in range(bsz):
            tasks_per_row.append(_task_from_prompt(raw_prompts[i]))
    else:
        tasks_per_row = ["" for _ in range(bsz)]

    # 3. Group rows by traj_uid, ordered by step_index when available, else by
    #    physical row order (which preserves trajectory order before reordering).
    if step_index is None:
        # Use a stable per-uid counter assuming current physical order.
        per_uid_counter: Dict[str, int] = defaultdict(int)
        step_indices = np.zeros(bsz, dtype=np.int64)
        for i in range(bsz):
            uid = str(traj_uid[i])
            step_indices[i] = per_uid_counter[uid]
            per_uid_counter[uid] += 1
    else:
        step_indices = np.asarray(step_index).astype(np.int64).reshape(-1)

    # uid -> dict: step_idx -> list of row indices (handles duplicate rows
    # introduced by adjust_batch(mode="copy") that share the same (uid, step)).
    uid_to_step_rows: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i in range(bsz):
        uid = str(traj_uid[i])
        s = int(step_indices[i])
        uid_to_step_rows[uid][s].append(i)

    # uid -> ordered list of (step_idx, representative_row_idx, all_row_indices)
    uid_to_rows: Dict[str, List[Tuple[int, int, List[int]]]] = {}
    for uid, step_dict in uid_to_step_rows.items():
        ordered = sorted(step_dict.keys())
        uid_to_rows[uid] = [
            (s, step_dict[s][0], list(step_dict[s])) for s in ordered
        ]

    # 4. Recover scalar A_i^E per row, then per trajectory take any row's scalar.
    A_E_row = _per_row_episode_advantage(advantages, response_mask).detach().cpu().float().numpy()

    # 5. Build per-trajectory step dicts and edges.
    trajectories_for_memory: List[List[Tuple[str, str, str]]] = []
    trajectory_keys: List[str] = []
    A_E_per_traj: List[float] = []

    # Map from row idx -> (traj idx, step within traj)
    row_to_traj_step: Dict[int, Tuple[int, int]] = {}
    final_eps_reward_per_traj: List[Optional[float]] = []

    for traj_idx, (uid, rows) in enumerate(uid_to_rows.items()):
        steps_payload: List[Dict[str, Any]] = []
        for ti, (s, rep_idx, all_idx) in enumerate(rows):
            obs = anchor_obs[rep_idx] if anchor_obs is not None else ""
            if isinstance(obs, np.ndarray):
                try:
                    obs = obs.item()
                except Exception:
                    obs = str(obs)
            obs_text = obs if isinstance(obs, str) else str(obs)
            steps_payload.append(
                {
                    "obs": obs_text,
                    "action_text": response_texts[rep_idx],
                    "task": tasks_per_row[rep_idx],
                    "info": {
                        "is_action_valid": (
                            None if is_action_valid is None else bool(is_action_valid[rep_idx])
                        ),
                    },
                    "reward": None,
                    "done": (ti == len(rows) - 1),
                }
            )
            for r in all_idx:
                row_to_traj_step[r] = (traj_idx, ti)

        ep_reward = None
        if episode_rewards is not None and len(rows) > 0:
            ep_reward = float(episode_rewards[rows[0][1]])
        final_eps_reward_per_traj.append(ep_reward)

        edges = extract_transition_edges(
            trajectory=steps_payload,
            env_name=env_name,
            final_episode_reward=ep_reward,
        )
        trajectories_for_memory.append(edges)
        trajectory_keys.append(uid)
        # Trajectory advantage = scalar from the representative row of step 0.
        A_E_per_traj.append(float(A_E_row[rows[0][1]]))

    # 6. Decide on score timing.
    score_timing = str(getattr(cfg, "score_timing", "after_update")).lower()
    warmup_iters = int(getattr(cfg, "warmup_iters", 20))
    apply_correction = iteration >= warmup_iters

    if score_timing == "after_update":
        update_info = memory.update(
            trajectories=trajectories_for_memory,
            episode_advantages=A_E_per_traj,
            iteration=iteration,
        )
        per_step_utilities = memory.compute_step_utilities(trajectories_for_memory)
    elif score_timing == "before_update":
        per_step_utilities = memory.compute_step_utilities(trajectories_for_memory)
        update_info = memory.update(
            trajectories=trajectories_for_memory,
            episode_advantages=A_E_per_traj,
            iteration=iteration,
        )
    else:
        raise ValueError(f"Unknown score_timing: {score_timing}")

    metrics["memory_credit/delta_unique_edges"] = int(update_info["delta_unique_edges"])
    metrics["memory_credit/new_edges"] = int(update_info["new_edges"])
    metrics["memory_credit/evicted_edges"] = int(update_info["evicted_edges"])

    # 7. Compute fraction of unseen edges in the current batch.
    total_edges = 0
    unseen_edges = 0
    for traj_edges in trajectories_for_memory:
        for e in traj_edges:
            total_edges += 1
            rec = memory.get(e)
            if rec is None or rec["count"] < memory.min_count:
                unseen_edges += 1
    if total_edges > 0:
        metrics["memory_credit/unseen_edge_frac"] = unseen_edges / total_edges
    else:
        metrics["memory_credit/unseen_edge_frac"] = 0.0

    # Raw utility statistics.
    flat_u = [u for traj_u in per_step_utilities for u in traj_u]
    if flat_u:
        flat_arr = np.asarray(flat_u, dtype=np.float64)
        metrics["memory_credit/mean_utility"] = float(np.mean(flat_arr))
        metrics["memory_credit/std_utility"] = float(np.std(flat_arr))
    else:
        metrics["memory_credit/mean_utility"] = 0.0
        metrics["memory_credit/std_utility"] = 0.0

    # 8. Normalize and clip to obtain A^M.
    normalized = memory.normalize_utilities(per_step_utilities)
    flat_n = [u for traj_u in normalized for u in traj_u]
    if flat_n:
        flat_arr = np.asarray(flat_n, dtype=np.float64)
        metrics["memory_credit/mean_mem_adv"] = float(np.mean(flat_arr))
        metrics["memory_credit/std_mem_adv"] = float(np.std(flat_arr))
    else:
        metrics["memory_credit/mean_mem_adv"] = 0.0
        metrics["memory_credit/std_mem_adv"] = 0.0

    mem_stats = memory.stats()
    metrics["memory_credit/num_edges"] = mem_stats["num_edges"]
    metrics["memory_credit/mean_q"] = mem_stats["mean_q"]
    metrics["memory_credit/std_q"] = mem_stats["std_q"]
    metrics["memory_credit/mean_conf"] = mem_stats["mean_conf"]

    # Top-edge logging strings.
    log_top = int(getattr(cfg, "log_top_edges", 0))
    if log_top > 0:
        pos_edges = memory.format_top_edges(memory.top_edges(k=log_top, positive=True))
        neg_edges = memory.format_top_edges(memory.top_edges(k=log_top, positive=False))
        metrics["memory_credit/top_positive_edges"] = " | ".join(pos_edges)
        metrics["memory_credit/top_negative_edges"] = " | ".join(neg_edges)

    metrics["memory_credit/used_step_level_alignment"] = 1
    metrics["memory_credit/fallback_trajectory_level"] = 0

    # 9. Modify advantages tensor (no-op during warmup).
    if not apply_correction:
        metrics["memory_credit/applied"] = 0
        return advantages, metrics

    alpha = float(getattr(cfg, "alpha", 0.05))
    gate_kind = str(getattr(cfg, "gate", "none")).lower()

    new_advantages = advantages.clone()

    for r_idx in range(bsz):
        traj_idx, step_in_traj = row_to_traj_step[r_idx]
        a_e = float(A_E_row[r_idx])
        a_m = float(normalized[traj_idx][step_in_traj])
        gate_val = _outcome_gate(a_e, gate_kind)
        delta = alpha * gate_val * a_m
        if not math.isfinite(delta):
            continue
        a_final = a_e + delta
        # Keep zero where mask is zero.
        mask_i = response_mask[r_idx].to(advantages.dtype)
        new_advantages[r_idx] = torch.tensor(
            a_final, dtype=advantages.dtype, device=advantages.device
        ) * mask_i

    # Sanity NaN/Inf check.
    if torch.isnan(new_advantages).any() or torch.isinf(new_advantages).any():
        # Fall back to original advantages and report.
        metrics["memory_credit/nan_inf_detected"] = 1
        metrics["memory_credit/applied"] = 0
        return advantages, metrics

    metrics["memory_credit/applied"] = 1
    return new_advantages, metrics


def assign_memory_advantages_inplace(batch, new_advantages: torch.Tensor) -> None:
    """Helper that writes ``new_advantages`` back into a ``DataProto`` in place."""
    batch.batch["advantages"] = new_advantages
    batch.batch["returns"] = new_advantages
