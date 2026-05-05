# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from typing import List


_ACTION_BLOCK_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_ACTION_RE = re.compile(r"^(search|click)\[.*\]$")


def webshop_projection(actions: List[str]):
    """
    A function to process the actions.
    actions: the list of actions to be processed, it is a list of strings.
    Expected format:
        <think>some reasoning...</think><action>up/down/left/right/still</action>
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string

        # Attempt to extract the substring within <action>...</action>
        try:
            action_blocks = _ACTION_BLOCK_RE.findall(original_str)
            if not action_blocks:
                # If we can't find a valid <action>...</action> block, mark as invalid
                actions[i] = actions[i][-20:]  # 0 is invalid action for Sokoban
                continue

            # Extract the last action block. Qwen3 may emit earlier draft actions in its reasoning.
            extracted_action = action_blocks[-1].strip().lower()
            actions[i] = extracted_action
            valids[i] = int(_ACTION_RE.match(extracted_action) is not None)

        except:
            # randomly choose an action from the action list if illegal
            actions[i] = actions[i][-20:]

        # check if contains any Chinese characters
        if re.search(r'[\u4e00-\u9fff]', actions[i]):
            valids[i] = 0

    return actions, valids