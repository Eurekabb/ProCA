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

Public entry points:

    TypedTransitionMemory       -- the memory data structure.
    extract_transition_edges    -- convert a trajectory into typed edges.
    abstract_webshop_state      -- WebShop state abstraction (v).
    abstract_webshop_action     -- WebShop action abstraction (k).
    apply_memory_credit_advantage -- end-to-end glue used by the trainer.
"""

from .typed_transition_memory import TypedTransitionMemory
from .edge_extraction import extract_transition_edges
from .webshop_abstraction import (
    abstract_webshop_action,
    abstract_webshop_state,
)
from .integration import (
    apply_memory_credit_advantage,
    assign_memory_advantages_inplace,
)

__all__ = [
    "TypedTransitionMemory",
    "extract_transition_edges",
    "abstract_webshop_state",
    "abstract_webshop_action",
    "apply_memory_credit_advantage",
    "assign_memory_advantages_inplace",
]
