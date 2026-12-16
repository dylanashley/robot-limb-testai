"""Motor groups from the brain commands file.

Mixing is a copy of BrainInterface.group_drive (SoftRoboticsBrain/src/brain/
brain_interface.py) so the GUI moves the motors exactly like the brain CLI does,
but returns the per-motor speeds instead of sending them, so they can go
through the safety supervisor.

Note on brain's behaviour that is reproduced on purpose: group_drive never
counts the '-' list (it assigns its length to num_plus), so a command with
motors under both '+' and '-' gives every motor the full value instead of half.
None of the current commands use both lists. Set BRAIN_COMPATIBLE = False to get
the half-split described in brain's comments instead.
"""

from __future__ import annotations

import copy

BRAIN_COMPATIBLE = True


class GroupMixer:
    def __init__(self, commands: dict) -> None:
        self.commands = copy.deepcopy(commands or {})
        self.state: dict[str, dict[str, dict[str, float]]] = {
            g: {s: {c: 0.0 for c in cmds} for s, cmds in subs.items()} for g, subs in self.commands.items()
        }

    def entries(self) -> list[tuple[str, str, str]]:
        """All (group, subgroup, command) triples in file order."""
        return [(g, s, c) for g, subs in self.commands.items() for s, cmds in subs.items() for c in cmds]

    def set(self, group: str, subgroup: str, command: str, value: float) -> None:
        if command == "stop":
            self.stop(group, subgroup)
            return
        self.state[group][subgroup][command] = max(-1.0, min(1.0, float(value)))

    def stop(self, group: str, subgroup: str) -> None:
        for c in self.state[group][subgroup]:
            self.state[group][subgroup][c] = 0.0

    def stop_all(self) -> None:
        for g, subs in self.state.items():
            for s in subs:
                self.stop(g, s)

    def motors_in(self, group: str, subgroup: str, command: str) -> dict[str, float]:
        """label -> +1 / -1 for one command."""
        spec = self.commands[group][subgroup][command] or {}
        out = {lbl: 1.0 for lbl in (spec.get("+") or [])}
        out.update({lbl: -1.0 for lbl in (spec.get("-") or [])})
        return out

    def mix(self) -> dict[str, float]:
        """Per-motor speeds from all current group commands (only motors that
        appear in some group; others are absent)."""
        out: dict[str, float] = {}
        for g, subs in self.state.items():
            for s, cmds in subs.items():
                for c, value in cmds.items():
                    spec = self.commands[g][s][c] or {}
                    plus = spec.get("+") or []
                    minus = spec.get("-") or []
                    if BRAIN_COMPATIBLE:
                        split = False  # brain's group_drive never counts the '-' list
                    else:
                        split = len(plus) > 0 and len(minus) > 0
                    for lbl in plus:
                        out[lbl] = max(-1.0, min(1.0, out.get(lbl, 0.0) + (value / 2.0 if split else value)))
                    for lbl in minus:
                        out[lbl] = max(-1.0, min(1.0, out.get(lbl, 0.0) + (-value / 2.0 if split else -value)))
        return out
