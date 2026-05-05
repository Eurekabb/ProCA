# Global Typed Transition Credit Assignment

A lightweight, memory-based step-level credit-assignment add-on for the
GRPO/DAPO trainers in `verl-agent`. The method preserves baseline behavior
exactly when disabled and never:

- trains an extra model (no PRM, no DPO),
- spends extra rollouts solely to score steps,
- runs an LLM judge.

Instead it accumulates **typed transition statistics** from *all* rollout
trajectories collected so far during training and uses them to apply a
small, bounded correction to the per-trajectory advantage at every agent
step.

## Formula

For trajectory `i` and agent environment step `t`,

```
A^final_{i,t} = A^E_i + alpha * G(A^E_i) * A^M_{i,t}
```

where

- `A^E_i` is the baseline GRPO/DAPO trajectory-level advantage (already
  computed by the framework; we pick it up from the broadcast scalar),
- `A^M_{i,t}` is a memory-derived step utility, normalised over the current
  rollout batch and clipped to `[-clip, clip]`,
- `G(A^E)` is an optional outcome gate: `none`, `positive`, or `sigmoid`,
- `alpha` is a small coefficient (default `0.05`).

## Memory data structure

For each typed edge `e = (v_pre, action_pattern, v_post)` we keep:

- `sum_adv` — cumulative sum of `A^E_i` across trajectories that contained `e`,
- `count`   — cumulative number of trajectories containing `e`,
- `q`       — contribution score = `sum_adv / count` (or EMA-smoothed),
- `conf`    — confidence = `count / (count + kappa)`,
- `last_seen` — latest training iteration that saw the edge.

Updates use **trajectory-level presence**: an edge that occurs multiple
times in a single trajectory contributes only once. This prevents loops
or repeated actions from dominating the statistics.

The utility used at scoring time is `U_{i,t} = q[e_{i,t}] * conf[e_{i,t}]`
(or `0` for unseen / below-`min_count` edges). Utilities are standardised
over the current rollout batch and clipped to obtain `A^M`.

## Configuration

All knobs live under `algorithm.memory_credit` in `ppo_trainer.yaml`:

```yaml
algorithm:
  memory_credit:
    enabled: false                # default: completely off (baseline behavior)
    env: "webshop"
    alpha: 0.05
    kappa: 10.0
    clip: 1.0
    warmup_iters: 20
    gate: "none"                   # none | positive | sigmoid
    score_timing: "after_update"   # after_update | before_update
    update_mode: "cumulative"      # cumulative | ema
    beta: 0.1                      # only used when update_mode=ema
    min_count: 1
    max_size: 50000
    min_std: 1.0e-6
    log_top_edges: 20
```

When `enabled=False`, the trainer code path is unchanged. When enabled and
`iteration < warmup_iters`, the memory is *updated* but advantages are
*not* modified.

## Stability safeguards

1. Disabled by default.
2. Warmup before applying memory advantage (default 20 iterations).
3. Small alpha default (`0.05`).
4. Memory advantage clipped to `[-1, 1]` (`clip`).
5. Default scoring uses global cumulative statistics (`after_update`).
6. Confidence based on global count.
7. Disabled mode is byte-for-byte equivalent to baseline.
8. NaN/Inf checks: if any are detected we keep the original advantages.
9. Empty memory or low-variance utilities → `A^M = 0`.
10. Trajectory-level edge presence prevents repeated edges from dominating.

## Run command (WebShop + GRPO)

```bash
bash examples/grpo_trainer/run_webshop_memcredit.sh
```

The script enables `algorithm.memory_credit.enabled=true` and leaves
all other GRPO settings identical to `run_webshop.sh`.

## Logged metrics

After each training step, when enabled, the trainer logs:

- `memory_credit/enabled`, `memory_credit/applied`
- `memory_credit/score_timing`, `memory_credit/update_mode`, `memory_credit/alpha`
- `memory_credit/num_edges`, `memory_credit/new_edges`, `memory_credit/evicted_edges`
- `memory_credit/mean_q`, `memory_credit/std_q`, `memory_credit/mean_conf`
- `memory_credit/mean_utility`, `memory_credit/std_utility`
- `memory_credit/mean_mem_adv`, `memory_credit/std_mem_adv`
- `memory_credit/unseen_edge_frac`
- `memory_credit/used_step_level_alignment`, `memory_credit/fallback_trajectory_level`
- `memory_credit/top_positive_edges`, `memory_credit/top_negative_edges`

Top edges are formatted like:

```
(home, search_with_constraints, search_results_relevant): q=0.823, count=34, conf=0.773
(item_page_unmatched, buy_now, terminal_failure): q=-0.641, count=21, conf=0.677
```

## Module layout

```
credit_assign/
    __init__.py
    typed_transition_memory.py   # the data structure
    webshop_abstraction.py       # v_t and k_t for WebShop
    edge_extraction.py           # convert trajectory -> edges
    integration.py               # apply_memory_credit_advantage(...)
    README.md                    # this file
```

## Tests

Unit tests live in `tests/credit_assign/`. They cover:

- WebShop state and action abstraction labels,
- edge extraction alignment with agent steps,
- trajectory-level (not step-level) presence in memory updates,
- global cumulative updates over multiple batches,
- EMA mode arithmetic,
- normalization with zero variance returning zeros,
- normalization clipping to `[-clip, clip]`,
- `state_dict` round-trip,
- top-edge filtering by `min_count`,
- `enabled=false` integration path is a no-op (baseline preserving),
- warmup preserves advantages but still updates memory.

Run them with:

```bash
python -m pytest tests/credit_assign/ -q
```

## Limitations / TODO

1. Only WebShop abstraction is implemented (`env=webshop`). Other envs
   currently produce empty edge lists and thus a no-op correction. To
   support a new env, add an abstraction module (state + action) and wire
   it through `extract_transition_edges`.
2. Step-token alignment uses **per-row** advantage assignment. In `verl-agent`
   each `DataProto` row already corresponds to one agent environment step,
   so the broadcast scalar advantage `advantages[i, :]` is naturally a
   per-step scalar. We modify that scalar (multiplied by `response_mask`)
   so the loss reduction over generated tokens is unchanged. No
   trajectory-level fallback was needed.
3. Memory updates run on the trainer's driver process. With the current
   FSDP/Ray pipeline this is the same process that computes advantages,
   so no cross-worker synchronization is required. If you switch to a
   topology where advantage computation runs on workers, broadcast the
   memory state explicitly.
4. The state abstraction is text-only and intentionally conservative:
   when in doubt it returns `unknown` rather than guessing. You can
   tighten labels later by parsing the WebShop `info["available_actions"]`
   structure more aggressively.
5. Action abstraction does not depend on the next-state observation.
   This makes it stable but slightly less informative than a fully
   context-aware abstraction.
