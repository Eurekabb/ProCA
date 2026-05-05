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
"""Defensive WebShop state and action abstraction utilities.

These functions are intentionally lightweight and conservative. They are
used to construct typed transitions ``e = (v_pre, action_pattern, v_post)``
for memory-based credit assignment. They never raise on malformed input;
unrecognised situations fall back to ``unknown`` / ``other``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


# State labels.
STATE_HOME = "home"
STATE_RESULTS_RELEVANT = "search_results_relevant"
STATE_RESULTS_IRRELEVANT = "search_results_irrelevant"
STATE_ITEM_MATCHED_NO_OPT = "item_page_matched_no_option"
STATE_ITEM_MATCHED_OPT_SEL = "item_page_matched_option_selected"
STATE_ITEM_UNMATCHED = "item_page_unmatched"
STATE_TERM_SUCCESS = "terminal_success"
STATE_TERM_FAILURE = "terminal_failure"
STATE_UNKNOWN = "unknown"

# Action labels.
ACT_SEARCH_CONSTRAINED = "search_with_constraints"
ACT_SEARCH_BROAD = "search_broad"
ACT_CLICK_RELEVANT_ITEM = "click_relevant_item"
ACT_CLICK_IRRELEVANT_ITEM = "click_irrelevant_item"
ACT_SELECT_REQUIRED_OPTION = "select_required_option"
ACT_SELECT_WRONG_OPTION = "select_wrong_option"
ACT_BUY_NOW = "buy_now"
ACT_GO_BACK = "go_back"
ACT_INVALID = "invalid_action"
ACT_OTHER = "other"


_ITEM_ID_RE = re.compile(r"\bb[0-9a-z]{8,}\b", re.IGNORECASE)
_PRICE_RE = re.compile(r"\$\s*[0-9]+(?:\.[0-9]+)?")
_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z\-']{2,}")
_ACTION_BLOCK_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    try:
        return str(x)
    except Exception:
        return ""


def _content_tokens(text: str) -> List[str]:
    """Return alphabetic content tokens, lowercased, with simple stopwords removed."""
    if not text:
        return []
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    stop = {
        "the", "and", "for", "with", "your", "you", "are", "this", "that",
        "have", "has", "from", "into", "out", "any", "all", "but", "not",
        "task", "instruction", "buy", "find", "looking", "want", "need",
        "would", "like", "shop", "shopping", "make", "sure", "should",
        "below", "above", "page", "next", "prev", "back", "search",
    }
    return [t for t in tokens if t not in stop]


def _has_search_landing(obs: str) -> bool:
    """Detect WebShop home / search-bar page."""
    if not obs:
        return False
    needles = ("search bar", "[search bar]", "[button] search", "click[search]", "amazon")
    o = obs.lower()
    return any(n in o for n in needles)


def _has_results_listing(obs: str) -> bool:
    """Detect a search results listing page."""
    if not obs:
        return False
    o = obs.lower()
    if "page 1 (total results" in o or "page 1 (total" in o:
        return True
    # `[Next >]` is a strong listing-page indicator; `[< Prev]` alone is not,
    # because item pages also surface a prev-button.
    if "[next >]" in o:
        return True
    # Multiple BXXXXXXX tokens => results listing.
    if len(_ITEM_ID_RE.findall(obs)) >= 3:
        return True
    return False


def _has_item_page_marker(obs: str) -> bool:
    """Detect that we are on an item-detail page (Buy Now is the canonical signal)."""
    if not obs:
        return False
    o = obs.lower()
    if "[buy now]" in o or "buy now" in o:
        return True
    return False


def _option_was_selected(history: Optional[List[Dict[str, Any]]]) -> bool:
    """Heuristic: did the agent click a non-'buy now' option after the latest item click?"""
    if not history:
        return False
    seen_item_click = False
    for record in reversed(history):
        action = _safe_str(record.get("action", "")).lower().strip()
        if not action:
            continue
        if action.startswith("click[") and action != "click[buy now]":
            inside = action[len("click["):-1] if action.endswith("]") else action[len("click["):]
            if _ITEM_ID_RE.search(inside):
                seen_item_click = True
                break
            if seen_item_click:
                # Generic option click after item click counts as option selection.
                return True
            # Treat e.g. click[red], click[medium] as option select even before item click hit.
            if not _ITEM_ID_RE.search(inside) and len(inside) <= 30:
                return True
    return False


def _task_relevance_score(task: str, obs: str) -> float:
    """Fraction of task content tokens that appear in observation text.

    Returns 0.0 on insufficient signal.
    """
    if not task or not obs:
        return 0.0
    task_tokens = set(_content_tokens(task))
    if len(task_tokens) < 2:
        return 0.0
    obs_low = obs.lower()
    hits = sum(1 for tok in task_tokens if tok in obs_low)
    return hits / max(1, len(task_tokens))


def _task_constraints(task: str) -> Dict[str, Any]:
    """Extract simple optional constraints from task text (price ceiling, mentioned options)."""
    constraints: Dict[str, Any] = {}
    if not task:
        return constraints
    m = re.search(r"price[^$]*?\$\s*([0-9]+(?:\.[0-9]+)?)", task.lower())
    if not m:
        m = re.search(r"under\s*\$\s*([0-9]+(?:\.[0-9]+)?)", task.lower())
    if not m:
        m = re.search(r"lower\s*than\s*\$\s*([0-9]+(?:\.[0-9]+)?)", task.lower())
    if m:
        try:
            constraints["max_price"] = float(m.group(1))
        except Exception:
            pass
    return constraints


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def abstract_webshop_state(
    observation: str,
    history: Optional[List[Dict[str, Any]]] = None,
    task: Optional[str] = None,
    info: Optional[Dict[str, Any]] = None,
    done: bool = False,
    reward: Optional[float] = None,
) -> str:
    """Map a WebShop observation into a small set of coarse decision-state labels.

    The function is defensive: malformed input returns ``unknown``.

    Args:
        observation: text observation (e.g. the per-step ``anchor_obs``).
        history: optional list of dicts with at least ``{"action": str}`` entries.
        task: optional task description.
        info: optional info dict (may contain ``won``, ``task_score``, ``available_actions``).
        done: whether the trajectory has terminated.
        reward: optional reward signal (used to disambiguate terminals).
    """
    obs = _safe_str(observation)
    info = info or {}

    # Terminal handling first.
    won = bool(info.get("won", False))
    task_score = info.get("task_score", None)
    if done:
        if won:
            return STATE_TERM_SUCCESS
        if reward is not None and reward and reward > 0:
            return STATE_TERM_SUCCESS
        if isinstance(task_score, (int, float)) and task_score >= 0.999:
            return STATE_TERM_SUCCESS
        return STATE_TERM_FAILURE

    # Page-type detection. Item pages take priority because their "Buy Now"
    # marker is the most specific signal in WebShop.
    avail = info.get("available_actions") or {}
    has_search_bar = bool(avail.get("has_search_bar", False)) if isinstance(avail, dict) else False
    is_item_page = _has_item_page_marker(obs)
    is_results = _has_results_listing(obs) and not is_item_page

    if not obs and not is_item_page and not is_results:
        return STATE_UNKNOWN

    if not is_item_page and not is_results and (has_search_bar or _has_search_landing(obs)):
        return STATE_HOME

    relevance = _task_relevance_score(task or "", obs)

    if is_item_page:
        matched = relevance >= 0.25
        if not matched:
            if relevance > 0:
                return STATE_ITEM_UNMATCHED
            return STATE_UNKNOWN
        if _option_was_selected(history):
            return STATE_ITEM_MATCHED_OPT_SEL
        return STATE_ITEM_MATCHED_NO_OPT

    if is_results:
        # Insufficient signal => avoid overconfident labels.
        if relevance >= 0.25:
            return STATE_RESULTS_RELEVANT
        if relevance > 0:
            return STATE_RESULTS_IRRELEVANT
        return STATE_UNKNOWN

    # Fall-through: cannot confidently classify.
    return STATE_UNKNOWN


def _extract_action_text(action: str) -> str:
    """Return the inner action body. Accepts raw responses with ``<action>...</action>``
    tags as well as already-projected actions like ``search[query]``.
    """
    text = _safe_str(action).strip()
    if not text:
        return ""
    m = _ACTION_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip().lower()
    # If it's already a projected action, just lower it.
    return text.strip().lower()


def _is_buy_now_action(body: str) -> bool:
    if "buy now" in body:
        return True
    if body.startswith("click[buy now]"):
        return True
    return False


def _is_back_action(body: str) -> bool:
    return body.startswith("click[< prev]") or body == "click[back]" or body.startswith("click[prev")


def _is_search_action(body: str) -> bool:
    return body.startswith("search[")


def _search_query(body: str) -> str:
    if not body.startswith("search["):
        return ""
    inside = body[len("search["):]
    if inside.endswith("]"):
        inside = inside[:-1]
    return inside.strip()


def _click_target(body: str) -> str:
    if not body.startswith("click["):
        return ""
    inside = body[len("click["):]
    if inside.endswith("]"):
        inside = inside[:-1]
    return inside.strip()


def _is_item_id(text: str) -> bool:
    return bool(_ITEM_ID_RE.search(text))


def abstract_webshop_action(
    action: str,
    observation: Optional[str] = None,
    task: Optional[str] = None,
    info: Optional[Dict[str, Any]] = None,
) -> str:
    """Map a WebShop action string into a small set of semantic labels."""
    body = _extract_action_text(action)
    if not body:
        return ACT_INVALID

    info = info or {}
    is_valid = info.get("is_action_valid", None)
    if is_valid is False:
        return ACT_INVALID

    if _is_back_action(body):
        return ACT_GO_BACK

    if _is_search_action(body):
        query = _search_query(body)
        if not query:
            return ACT_INVALID
        # Constraint-aware search: query mentions task content tokens or contains
        # numbers / brand-like words / price ceilings -> "with constraints".
        task_tokens = set(_content_tokens(task or ""))
        q_tokens = set(_content_tokens(query))
        overlap = len(task_tokens & q_tokens) if task_tokens else 0
        has_specifics = bool(re.search(r"\d", query))
        constraints = _task_constraints(task or "")
        mentions_price = bool(constraints.get("max_price")) and "$" in query
        if mentions_price or has_specifics or overlap >= 2:
            return ACT_SEARCH_CONSTRAINED
        return ACT_SEARCH_BROAD

    if body.startswith("click["):
        target = _click_target(body)
        if _is_buy_now_action(body):
            return ACT_BUY_NOW

        # Item click.
        if _is_item_id(target):
            # Compare against task tokens to assess relevance.
            relevance = _task_relevance_score(task or "", observation or "")
            target_relevance = _task_relevance_score(task or "", target)
            score = max(relevance, target_relevance)
            if score >= 0.25:
                return ACT_CLICK_RELEVANT_ITEM
            return ACT_CLICK_IRRELEVANT_ITEM

        # Option selection (e.g. click[red], click[medium]).
        if target:
            t = target.lower()
            task_low = (task or "").lower()
            # Required option: token appears in task description.
            if t and t in task_low:
                return ACT_SELECT_REQUIRED_OPTION
            # Conservative fallback: treat short non-ID clicks on item pages as wrong option.
            if len(t) <= 40:
                return ACT_SELECT_WRONG_OPTION

    return ACT_OTHER
