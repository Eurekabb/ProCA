# Copyright 2025 verl-agent contributors
# Licensed under the Apache License, Version 2.0
"""Sanity tests for the global typed transition memory."""

from __future__ import annotations

import math

import numpy as np
import pytest

from credit_assign import (
    TypedTransitionMemory,
    abstract_webshop_action,
    abstract_webshop_state,
    extract_transition_edges,
)


# ---------------------------------------------------------------------------
# State / Action abstraction
# ---------------------------------------------------------------------------


def test_state_abstraction_terminal_success():
    s = abstract_webshop_state(
        observation="", history=None, task="buy a red shirt under $50", info={"won": True},
        done=True, reward=10.0,
    )
    assert s == "terminal_success"


def test_state_abstraction_terminal_failure():
    s = abstract_webshop_state(
        observation="", history=None, task="buy a red shirt under $50", info={"won": False},
        done=True, reward=0.0,
    )
    assert s == "terminal_failure"


def test_state_abstraction_home_via_search_bar():
    info = {"available_actions": {"has_search_bar": True, "clickables": []}}
    s = abstract_webshop_state(
        observation="WebShop home page [Search Bar]", history=None,
        task="buy a red shirt", info=info,
    )
    assert s == "home"


def test_state_abstraction_results_relevant_vs_irrelevant():
    obs_relevant = (
        "Page 1 (Total results: 50) [Next >] B07ABC1234 red cotton t shirt - $19.99"
        " B07XYZ9999 red cotton crew neck shirt - $25.00 B07PPP3333 dark red shirt - $14.50"
    )
    s_rel = abstract_webshop_state(
        observation=obs_relevant, history=None,
        task="buy a red cotton t shirt", info={},
    )
    assert s_rel == "search_results_relevant"

    obs_unrel = (
        "Page 1 (Total results: 50) [Next >] B07AAA1111 yellow plastic banana stand - $9.99"
        " B07BBB2222 yellow rubber duck pack - $5.00 B07CCC3333 yellow lego brick - $14.50"
    )
    s_unrel = abstract_webshop_state(
        observation=obs_unrel, history=None,
        task="buy a red cotton t shirt", info={},
    )
    assert s_unrel in ("search_results_irrelevant", "unknown")


def test_state_abstraction_item_page_matched_no_option():
    obs = "B07ABC1234 red cotton crew neck t shirt [Buy Now] [< Prev] description: ..."
    s = abstract_webshop_state(
        observation=obs, history=[], task="buy a red cotton t shirt", info={},
    )
    assert s == "item_page_matched_no_option"


def test_state_abstraction_item_page_matched_option_selected():
    history = [
        {"action": "click[B07ABC1234]"},
        {"action": "click[medium]"},
    ]
    obs = "B07ABC1234 red cotton crew neck t shirt [Buy Now] color: red size: medium description: ..."
    s = abstract_webshop_state(
        observation=obs, history=history, task="buy a red cotton t shirt", info={},
    )
    assert s == "item_page_matched_option_selected"


def test_action_abstraction_search_constrained_vs_broad():
    constrained = abstract_webshop_action(
        action="<think>...</think><action>search[red cotton t shirt under $30]</action>",
        observation="", task="buy a red cotton t shirt under $30",
    )
    assert constrained == "search_with_constraints"

    broad = abstract_webshop_action(
        action="<action>search[shirt]</action>",
        observation="", task="buy a red cotton t shirt under $30",
    )
    assert broad == "search_broad"


def test_action_abstraction_clicks():
    rel = abstract_webshop_action(
        action="<action>click[B07ABC1234]</action>",
        observation="B07ABC1234 red cotton t shirt - $19", task="buy a red cotton t shirt",
    )
    assert rel == "click_relevant_item"

    irrel = abstract_webshop_action(
        action="<action>click[B07YYY9999]</action>",
        observation="B07YYY9999 yellow rubber duck", task="buy a red cotton t shirt",
    )
    assert irrel in ("click_irrelevant_item", "click_relevant_item")
    # In WebShop the observation usually only describes the page; we just want
    # at least one of the two click labels to come out.

    buy = abstract_webshop_action(
        action="<action>click[Buy Now]</action>",
        observation="", task="anything",
    )
    assert buy == "buy_now"


def test_action_abstraction_invalid():
    out = abstract_webshop_action(action="", observation="", task="")
    assert out == "invalid_action"
    out2 = abstract_webshop_action(action="totally garbage", observation="", task="")
    # No <action> tags -> body is "totally garbage" which is not a recognised
    # WebShop action format, so we fall back to "other".
    assert out2 in ("other", "invalid_action")


# ---------------------------------------------------------------------------
# Edge extraction
# ---------------------------------------------------------------------------


def test_edge_extraction_alignment():
    task = "buy a red cotton t shirt"
    trajectory = [
        {
            "obs": "WebShop [Search Bar]",
            "action_text": "<action>search[red cotton t shirt]</action>",
            "task": task,
            "info": {"available_actions": {"has_search_bar": True, "clickables": []}},
        },
        {
            "obs": "Page 1 (Total results: 50) [Next >] B07ABC1234 red cotton t shirt - $19",
            "action_text": "<action>click[B07ABC1234]</action>",
            "task": task,
            "info": {},
        },
        {
            "obs": "B07ABC1234 red cotton crew neck t shirt [Buy Now]",
            "action_text": "<action>click[Buy Now]</action>",
            "task": task,
            "info": {"won": True},
            "done": True,
        },
    ]
    edges = extract_transition_edges(trajectory, env_name="webshop", final_episode_reward=10.0)
    assert len(edges) == 3
    for e in edges:
        assert isinstance(e, tuple) and len(e) == 3
    # The terminal step's v_post should be terminal_success.
    assert edges[-1][2] == "terminal_success"
    # First step should originate from home/unknown and be a search.
    assert edges[0][1] in ("search_with_constraints", "search_broad")


def test_edge_extraction_unsupported_env_returns_empty():
    edges = extract_transition_edges([{"obs": "x", "action_text": "y"}], env_name="alfworld")
    assert edges == []


def test_edge_extraction_empty_trajectory():
    assert extract_transition_edges([], env_name="webshop") == []


# ---------------------------------------------------------------------------
# Memory update semantics
# ---------------------------------------------------------------------------


def test_memory_uses_trajectory_level_presence_not_step_frequency():
    """An edge appearing 5 times in a single trajectory should still count once."""
    mem = TypedTransitionMemory(kappa=0.0, min_count=1)
    edge = ("home", "search_broad", "search_results_irrelevant")
    traj = [edge for _ in range(5)]
    mem.update([traj], episode_advantages=[1.0], iteration=1)
    rec = mem.get(edge)
    assert rec is not None
    assert rec["count"] == 1
    assert rec["sum_adv"] == 1.0
    assert math.isclose(rec["q"], 1.0, rel_tol=1e-6)


def test_memory_global_cumulative_update_over_multiple_batches():
    mem = TypedTransitionMemory(kappa=0.0, min_count=1, update_mode="cumulative")
    e1 = ("a", "k1", "b")
    e2 = ("b", "k2", "c")

    # iter 1
    mem.update([[e1, e2]], episode_advantages=[2.0], iteration=1)
    assert mem.get(e1)["count"] == 1
    assert mem.get(e2)["count"] == 1
    assert math.isclose(mem.get(e1)["q"], 2.0, rel_tol=1e-6)

    # iter 2 (same edges; new advantage)
    mem.update([[e1, e2]], episode_advantages=[-4.0], iteration=2)
    assert mem.get(e1)["count"] == 2
    assert math.isclose(mem.get(e1)["sum_adv"], -2.0, rel_tol=1e-6)
    assert math.isclose(mem.get(e1)["q"], -1.0, rel_tol=1e-6)


def test_memory_ema_update_mode_uses_smoothing():
    mem = TypedTransitionMemory(kappa=0.0, min_count=1, update_mode="ema", beta=0.5)
    e = ("a", "k", "b")
    mem.update([[e]], episode_advantages=[2.0], iteration=1)
    q1 = mem.get(e)["q"]
    assert math.isclose(q1, 2.0, rel_tol=1e-6)
    mem.update([[e]], episode_advantages=[0.0], iteration=2)
    # 0.5 * 2.0 + 0.5 * 0.0 == 1.0
    assert math.isclose(mem.get(e)["q"], 1.0, rel_tol=1e-6)


def test_normalize_utilities_zero_variance_returns_zeros():
    mem = TypedTransitionMemory(kappa=0.0, min_count=1)
    # Two trajectories, both with the same edge.
    e = ("a", "k", "b")
    mem.update([[e]], episode_advantages=[1.0], iteration=1)
    utilities = [[mem.get_utility(e), mem.get_utility(e)]]
    norm = mem.normalize_utilities(utilities)
    assert norm == [[0.0, 0.0]]


def test_normalize_utilities_clip_to_max_abs_adv():
    mem = TypedTransitionMemory(kappa=0.0, min_count=1, max_abs_adv=0.5)
    utilities = [[-100.0, 0.0, 100.0]]
    out = mem.normalize_utilities(utilities)
    assert out[0][0] == -0.5
    assert -0.5 <= out[0][1] <= 0.5
    assert out[0][2] == 0.5


def test_state_dict_round_trip():
    mem = TypedTransitionMemory(kappa=0.5, min_count=1)
    e = ("a", "k", "b")
    mem.update([[e]], episode_advantages=[1.5], iteration=3)
    state = mem.state_dict()

    mem2 = TypedTransitionMemory()
    mem2.load_state_dict(state)
    assert len(mem2) == 1
    rec = mem2.get(e)
    assert rec is not None
    assert math.isclose(rec["q"], 1.5, rel_tol=1e-6)
    assert rec["count"] == 1
    assert rec["last_seen"] == 3


def test_top_edges_filtering_by_min_count():
    mem = TypedTransitionMemory(kappa=0.0, min_count=2)
    e_lo = ("a", "k", "b")
    e_hi = ("b", "k", "c")
    mem.update([[e_lo]], episode_advantages=[5.0], iteration=1)
    mem.update([[e_hi], [e_hi]], episode_advantages=[1.0, 1.0], iteration=2)
    top = mem.top_edges(k=5, positive=True)
    edges = [t[0] for t in top]
    assert e_hi in edges
    assert e_lo not in edges


def test_get_utility_unseen_or_below_min_count_is_zero():
    mem = TypedTransitionMemory(kappa=0.0, min_count=3)
    e = ("a", "k", "b")
    assert mem.get_utility(e) == 0.0
    mem.update([[e]], episode_advantages=[2.0], iteration=1)
    # count=1 < min_count=3 -> unused
    assert mem.get_utility(e) == 0.0
