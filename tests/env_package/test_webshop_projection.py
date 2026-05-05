import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

spec = spec_from_file_location(
    "webshop_projection_module",
    REPO_ROOT / "agent_system/environments/env_package/webshop/projection.py",
)
webshop_projection_module = module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(webshop_projection_module)
webshop_projection = webshop_projection_module.webshop_projection


def test_webshop_projection_accepts_thinking_tag():
    actions, valids = webshop_projection(
        [
            (
                "<thinking>I should search for the requested product.</thinking>\n"
                "<action>search[cotton shirt]</action>"
            )
        ]
    )

    assert actions == ["search[cotton shirt]"]
    assert valids == [1]


def test_webshop_projection_uses_last_action_block():
    actions, valids = webshop_projection(
        [
            (
                "<think>First draft.</think><action>click[next >]</action>\n"
                "<think>Final choice.</think><action>click[back to search]</action>"
            )
        ]
    )

    assert actions == ["click[back to search]"]
    assert valids == [1]


def test_webshop_projection_rejects_non_webshop_action():
    actions, valids = webshop_projection(["<thinking>Bad action.</thinking><action>dance</action>"])

    assert actions == ["dance"]
    assert valids == [0]
