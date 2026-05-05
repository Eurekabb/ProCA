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
"""Global typed transition memory for step-level credit assignment.

Stores cumulative statistics per typed edge ``e = (v_pre, action_pattern, v_post)``
collected from all rollout trajectories so far during training. The memory is
non-parametric and not differentiable.

Key fields per edge:
    sum_adv : float  -- cumulative sum of trajectory-level advantages
                        across trajectories that contained the edge
                        (trajectory-level presence, not step-level frequency).
    count   : int    -- cumulative number of trajectories containing the edge.
    q       : float  -- contribution score = sum_adv / count
                        (or EMA-smoothed when update_mode == "ema").
    conf    : float  -- confidence = count / (count + kappa).
    last_seen : int  -- latest training iteration that saw the edge.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Edge = Tuple[str, str, str]


def _is_finite(x: float) -> bool:
    return x is not None and math.isfinite(float(x))


class TypedTransitionMemory:
    """Cumulative typed transition memory used for memory-based credit assignment.

    The memory stores statistics for each unique ``(v_pre, action_pattern, v_post)``
    edge. It is updated using trajectory-level presence: an edge that occurs
    multiple times within a single trajectory only contributes once per update.
    """

    def __init__(
        self,
        kappa: float = 10.0,
        max_abs_adv: float = 1.0,
        max_size: Optional[int] = None,
        min_count: int = 1,
        min_std: float = 1e-6,
        update_mode: str = "cumulative",
        beta: float = 0.1,
        epsilon: float = 1e-8,
    ) -> None:
        if update_mode not in ("cumulative", "ema"):
            raise ValueError(f"Unsupported update_mode: {update_mode}")
        self.kappa = float(kappa)
        self.max_abs_adv = float(max_abs_adv)
        self.max_size = int(max_size) if max_size else None
        self.min_count = int(min_count)
        self.min_std = float(min_std)
        self.update_mode = update_mode
        self.beta = float(beta)
        self.epsilon = float(epsilon)

        # OrderedDict so eviction by recency is straightforward.
        self._table: "OrderedDict[Edge, Dict[str, float]]" = OrderedDict()

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._table)

    def __contains__(self, edge: Edge) -> bool:
        return tuple(edge) in self._table

    def get(self, edge: Edge) -> Optional[Dict[str, float]]:
        return self._table.get(tuple(edge), None)

    def get_utility(self, edge: Edge) -> float:
        """Return ``q(edge) * conf(edge)``, or 0.0 if unseen / below ``min_count``."""
        rec = self._table.get(tuple(edge), None)
        if rec is None:
            return 0.0
        if rec["count"] < self.min_count:
            return 0.0
        q = rec["q"]
        c = rec["conf"]
        if not (_is_finite(q) and _is_finite(c)):
            return 0.0
        return float(q) * float(c)

    def compute_step_utilities(
        self, trajectories: Sequence[Sequence[Edge]]
    ) -> List[List[float]]:
        """Return per-step utilities aligned with the trajectory step list."""
        return [[self.get_utility(e) for e in traj] for traj in trajectories]

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    def normalize_utilities(
        self, utilities: Sequence[Sequence[float]]
    ) -> List[List[float]]:
        """Standardize over the current rollout batch and clip to ``[-c, c]``.

        If the batch has zero variance below ``min_std`` we return zeros to
        avoid amplifying numerical noise.
        """
        flat = []
        for traj_u in utilities:
            for u in traj_u:
                if _is_finite(u):
                    flat.append(float(u))
        if not flat:
            return [[0.0 for _ in t] for t in utilities]

        arr = np.asarray(flat, dtype=np.float64)
        std = float(np.std(arr))
        if not math.isfinite(std) or std < self.min_std:
            return [[0.0 for _ in t] for t in utilities]

        mean = float(np.mean(arr))
        normed: List[List[float]] = []
        c = self.max_abs_adv
        for traj_u in utilities:
            row = []
            for u in traj_u:
                if not _is_finite(u):
                    row.append(0.0)
                    continue
                v = (float(u) - mean) / (std + self.epsilon)
                v = max(-c, min(c, v))
                row.append(v)
            normed.append(row)
        return normed

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(
        self,
        trajectories: Sequence[Sequence[Edge]],
        episode_advantages: Sequence[float],
        iteration: int,
    ) -> Dict[str, Any]:
        """Update the global memory with the current rollout batch.

        Args:
            trajectories: list of trajectories, each is a list of edges.
            episode_advantages: trajectory-level advantage A_i^E for each trajectory.
            iteration: current training step (used for ``last_seen``).

        Returns:
            A small metrics dict describing the update.
        """
        if len(trajectories) != len(episode_advantages):
            raise ValueError(
                f"Mismatched lengths: {len(trajectories)} trajectories vs "
                f"{len(episode_advantages)} advantages"
            )

        # Build per-edge contribution from trajectory-level presence.
        # A repeated edge in one trajectory contributes only once.
        delta_sum: Dict[Edge, float] = {}
        delta_cnt: Dict[Edge, int] = {}
        delta_avg_seen: Dict[Edge, List[float]] = {}

        for traj, adv in zip(trajectories, episode_advantages):
            if not traj:
                continue
            if not _is_finite(adv):
                continue
            adv_f = float(adv)
            unique_edges = set(tuple(e) for e in traj if e is not None)
            for e in unique_edges:
                delta_sum[e] = delta_sum.get(e, 0.0) + adv_f
                delta_cnt[e] = delta_cnt.get(e, 0) + 1
                delta_avg_seen.setdefault(e, []).append(adv_f)

        n_new_edges = 0
        for edge, ds in delta_sum.items():
            dc = delta_cnt[edge]
            rec = self._table.get(edge)
            if rec is None:
                rec = {
                    "sum_adv": 0.0,
                    "count": 0,
                    "q": 0.0,
                    "conf": 0.0,
                    "last_seen": int(iteration),
                }
                self._table[edge] = rec
                n_new_edges += 1

            new_count = rec["count"] + dc
            new_sum = rec["sum_adv"] + ds

            if self.update_mode == "cumulative":
                new_q = new_sum / max(new_count + self.epsilon, self.epsilon)
            else:  # ema
                # u_e^{(k)} = mean_{i in J_e^{(k)}} A_i^E
                u_batch = float(np.mean(delta_avg_seen[edge]))
                if rec["count"] == 0:
                    new_q = u_batch
                else:
                    new_q = (1.0 - self.beta) * rec["q"] + self.beta * u_batch

            new_conf = new_count / (new_count + self.kappa + self.epsilon)

            rec["sum_adv"] = float(new_sum)
            rec["count"] = int(new_count)
            rec["q"] = float(new_q)
            rec["conf"] = float(new_conf)
            rec["last_seen"] = int(iteration)

            # Keep recency ordering (move-to-end on touch).
            self._table.move_to_end(edge)

        # Optional max_size eviction (LRU by last_seen / insertion order).
        n_evicted = 0
        if self.max_size is not None and len(self._table) > self.max_size:
            while len(self._table) > self.max_size:
                self._table.popitem(last=False)
                n_evicted += 1

        return {
            "delta_unique_edges": len(delta_sum),
            "new_edges": n_new_edges,
            "evicted_edges": n_evicted,
            "total_edges": len(self._table),
        }

    # ------------------------------------------------------------------
    # Statistics / introspection
    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, float]:
        """Return aggregate statistics over the current memory."""
        if not self._table:
            return {
                "num_edges": 0,
                "mean_q": 0.0,
                "std_q": 0.0,
                "mean_conf": 0.0,
                "mean_count": 0.0,
                "max_count": 0,
            }
        qs = np.asarray([r["q"] for r in self._table.values()], dtype=np.float64)
        cs = np.asarray([r["conf"] for r in self._table.values()], dtype=np.float64)
        ns = np.asarray([r["count"] for r in self._table.values()], dtype=np.float64)
        return {
            "num_edges": int(len(self._table)),
            "mean_q": float(np.mean(qs)),
            "std_q": float(np.std(qs)),
            "mean_conf": float(np.mean(cs)),
            "mean_count": float(np.mean(ns)),
            "max_count": int(np.max(ns)),
        }

    def top_edges(self, k: int = 10, positive: bool = True) -> List[Tuple[Edge, Dict[str, float]]]:
        """Return top-``k`` edges by ``q`` (positive=True) or by -``q`` (positive=False).

        Only edges with ``count >= min_count`` are eligible.
        """
        eligible = [
            (e, r) for e, r in self._table.items() if r["count"] >= self.min_count
        ]
        if not eligible:
            return []
        eligible.sort(key=lambda item: item[1]["q"], reverse=positive)
        return eligible[:k]

    @staticmethod
    def format_top_edges(
        items: List[Tuple[Edge, Dict[str, float]]]
    ) -> List[str]:
        out = []
        for edge, rec in items:
            out.append(
                f"({edge[0]}, {edge[1]}, {edge[2]}): "
                f"q={rec['q']:.3f}, count={int(rec['count'])}, conf={rec['conf']:.3f}"
            )
        return out

    # ------------------------------------------------------------------
    # Serialization (for checkpointing)
    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "kappa": self.kappa,
            "max_abs_adv": self.max_abs_adv,
            "max_size": self.max_size,
            "min_count": self.min_count,
            "min_std": self.min_std,
            "update_mode": self.update_mode,
            "beta": self.beta,
            "epsilon": self.epsilon,
            # Save edges and records as a list of lists for cross-format safety.
            "table": [
                [list(edge), dict(rec)] for edge, rec in self._table.items()
            ],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.kappa = float(state.get("kappa", self.kappa))
        self.max_abs_adv = float(state.get("max_abs_adv", self.max_abs_adv))
        self.max_size = state.get("max_size", self.max_size)
        if self.max_size is not None:
            self.max_size = int(self.max_size)
        self.min_count = int(state.get("min_count", self.min_count))
        self.min_std = float(state.get("min_std", self.min_std))
        self.update_mode = state.get("update_mode", self.update_mode)
        self.beta = float(state.get("beta", self.beta))
        self.epsilon = float(state.get("epsilon", self.epsilon))

        self._table = OrderedDict()
        for edge_list, rec in state.get("table", []):
            edge = tuple(edge_list)
            rec_copy = {
                "sum_adv": float(rec.get("sum_adv", 0.0)),
                "count": int(rec.get("count", 0)),
                "q": float(rec.get("q", 0.0)),
                "conf": float(rec.get("conf", 0.0)),
                "last_seen": int(rec.get("last_seen", 0)),
            }
            self._table[edge] = rec_copy
