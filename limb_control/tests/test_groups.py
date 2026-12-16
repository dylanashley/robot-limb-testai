from limb_control.config import LIMBS_DIR, load_yaml
from limb_control.groups import GroupMixer


def test_existing_commands_file_mixing():
    commands = load_yaml(LIMBS_DIR / "v4_limb1" / "commands.yml")
    mixer = GroupMixer(commands)
    mixer.set("limb", "top", "all", 0.5)
    out = mixer.mix()
    assert {k: v for k, v in out.items() if v} == {
        "top_up": 0.5, "top_left": 0.5, "top_right": 0.5, "top_down": 0.5,
    }
    mixer.set("limb", "up", "all", 0.3)
    out = mixer.mix()
    assert out["top_up"] == 0.8
    assert out["bottom_up"] == 0.3
    mixer.set("limb", "top", "stop", 0)
    assert mixer.mix()["top_up"] == 0.3


def test_clamped_and_minus_list_matches_brain():
    commands = {"g": {"s": {"bend": {"+": ["a"], "-": ["b"]}, "push": {"+": ["a"]}}}}
    mixer = GroupMixer(commands)
    mixer.set("g", "s", "bend", 0.6)
    out = mixer.mix()
    # brain's group_drive gives full value to both lists (it never counts '-')
    assert out == {"a": 0.6, "b": -0.6}
    mixer.set("g", "s", "push", 0.9)
    assert mixer.mix()["a"] == 1.0  # clamped


def test_entries_in_file_order():
    commands = load_yaml(LIMBS_DIR / "v4_limb1" / "commands.yml")
    entries = GroupMixer(commands).entries()
    assert entries[0] == ("limb", "top", "all")
    assert ("limb", "right", "all") in entries
