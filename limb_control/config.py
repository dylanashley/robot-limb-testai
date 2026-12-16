"""Loading and saving of the app's configuration files.

Layout (all relative to this package folder):
    brain.yml                 brain connection settings (shared by all limbs)
    limb.yml                  motion / safety settings
    limbs/<name>/labels.yml   MAC -> label for one limb (labels <segment>_<guide>)
    limbs/<name>/commands.yml motor groups, same format as the brain CLI commands_file
    limbs/<name>/calibration.json  saved gap constants for that limb
    limbs/<name>/poses.yml    saved poses (name -> {motor label: position}) for that limb
"""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

APP_DIR = Path(__file__).resolve().parent
LIMBS_DIR = APP_DIR / "limbs"
BRAIN_CONFIG_PATH = APP_DIR / "brain.yml"
LIMB_CONFIG_PATH = APP_DIR / "limb.yml"

SEGMENTS = ("bottom", "top")
GUIDES = ("up", "down", "left", "right")
GUIDE_PAIRS = (("up", "down"), ("left", "right"))


def role_of(label: str) -> tuple[str, str] | None:
    """Returns (segment, guide) for labels like 'top_up', else None."""
    parts = label.strip().lower().split("_")
    if len(parts) == 2 and parts[0] in SEGMENTS and parts[1] in GUIDES:
        return parts[0], parts[1]
    return None


def motor_label(segment: str, guide: str) -> str:
    return f"{segment}_{guide}"


ALL_MOTORS = tuple(motor_label(s, g) for s in SEGMENTS for g in GUIDES)


def load_yaml(path: Path) -> dict:
    with open(path, "r") as stream:
        data = yaml.safe_load(stream)
    return data if data is not None else {}


def parse_yaml_text(text: str) -> dict:
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("top level must be a mapping")
    return data


def validate_file_text(path: Path, text: str) -> None:
    """Raises ValueError if text is not valid for the file at path."""
    if path.suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(str(e)) from e
        if not isinstance(data, dict):
            raise ValueError("top level must be an object")
        return
    try:
        data = parse_yaml_text(text)
    except yaml.YAMLError as e:
        raise ValueError(str(e)) from e
    if path.name == "labels.yml":
        for mac, label in data.items():
            if not isinstance(label, str) or " " in label:
                raise ValueError(f"label for {mac} must be a string without spaces")
    elif path.name == "commands.yml":
        validate_commands(data)
    elif path.name == "poses.yml":
        for name, pose in data.items():
            if not isinstance(pose, dict):
                raise ValueError(f"pose '{name}' must map motor labels to positions")
            for k, v in pose.items():
                if role_of(str(k)) is None:
                    raise ValueError(f"pose '{name}': '{k}' is not a motor label")
                if not isinstance(v, (int, float)):
                    raise ValueError(f"pose '{name}': position of {k} must be a number")


def validate_commands(commands: dict) -> None:
    for group, subgroups in commands.items():
        if not isinstance(subgroups, dict):
            raise ValueError(f"group '{group}' must map subgroups")
        for subgroup, cmds in subgroups.items():
            if not isinstance(cmds, dict):
                raise ValueError(f"'{group}/{subgroup}' must map commands")
            for name, spec in cmds.items():
                if name == "stop":
                    raise ValueError("'stop' is reserved and cannot be a command name")
                if not isinstance(spec, dict):
                    raise ValueError(f"'{group}/{subgroup}/{name}' must have '+' / '-' lists")
                for sign in ("+", "-"):
                    if spec.get(sign) is not None and not isinstance(spec[sign], list):
                        raise ValueError(f"'{group}/{subgroup}/{name}/{sign}' must be a list")


def list_limbs() -> list[str]:
    if not LIMBS_DIR.exists():
        return []
    return sorted(p.name for p in LIMBS_DIR.iterdir() if (p / "labels.yml").exists())


def create_limb(new_name: str, copy_from: str | None) -> Path:
    if not new_name or "/" in new_name or new_name.startswith("."):
        raise ValueError("invalid limb name")
    target = LIMBS_DIR / new_name
    if target.exists():
        raise ValueError(f"limb '{new_name}' already exists")
    if copy_from:
        shutil.copytree(LIMBS_DIR / copy_from, target)
        (target / "calibration.json").write_text(json.dumps({"gap": {}}, indent=2) + "\n")
        (target / "poses.yml").unlink(missing_ok=True)  # positions belong to the other limb's calibration
    else:
        target.mkdir(parents=True)
        (target / "labels.yml").write_text(
            "# MAC -> label. Motor labels must be <bottom|top>_<up|down|left|right>\n"
        )
        (target / "commands.yml").write_text("# Motor groups (same format as the brain CLI commands file)\n")
        (target / "calibration.json").write_text(json.dumps({"gap": {}}, indent=2) + "\n")
    return target


@dataclass
class LimbFiles:
    name: str

    @property
    def folder(self) -> Path:
        return LIMBS_DIR / self.name

    @property
    def labels(self) -> Path:
        return self.folder / "labels.yml"

    @property
    def commands(self) -> Path:
        return self.folder / "commands.yml"

    @property
    def calibration(self) -> Path:
        return self.folder / "calibration.json"

    @property
    def poses(self) -> Path:
        return self.folder / "poses.yml"


def load_poses(path: Path) -> dict[str, dict[str, float]]:
    """Saved poses: name -> {motor label: based position}."""
    if not path.exists():
        return {}
    data = load_yaml(path)
    out = {}
    for name, pose in data.items():
        if isinstance(pose, dict):
            out[str(name)] = {str(k): float(v) for k, v in pose.items() if role_of(str(k)) is not None}
    return out


def save_poses(path: Path, poses: dict[str, dict[str, float]]) -> None:
    body = {name: {k: round(float(v), 4) for k, v in pose.items()} for name, pose in poses.items()}
    text = "# Saved poses for this limb: name -> based motor positions (encoder units, + toward the tip)\n"
    if body:
        text += yaml.safe_dump(body, sort_keys=False)
    path.write_text(text)


@dataclass
class Calibration:
    gap: dict[str, float] = field(default_factory=dict)  # guide -> C_g

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text() or "{}")
        gap = {g: float(v) for g, v in (data.get("gap") or {}).items() if g in GUIDES and v is not None}
        return cls(gap=gap)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"gap": self.gap}, indent=2) + "\n")


@dataclass
class LimbSetup:
    """Everything loaded for one limb."""

    name: str
    files: LimbFiles
    labels: dict[str, str]          # MAC (upper case) -> label
    commands: dict
    calibration: Calibration
    settings: dict                  # limb.yml
    brain: dict                     # brain.yml

    @property
    def motors(self) -> list[str]:
        """Motor labels present in this limb's labels file, in canonical order."""
        present = set(self.labels.values())
        return [m for m in ALL_MOTORS if m in present]

    @property
    def unknown_labels(self) -> list[str]:
        return [lbl for lbl in self.labels.values() if role_of(lbl) is None]

    def brain_config(self) -> dict:
        """Config dict for BrainInterface.initialize."""
        cfg = copy.deepcopy(self.brain)
        cfg.pop("labels_file", None)
        cfg.pop("commands_file", None)
        cfg["labels_dict"] = dict(self.labels)
        cfg["command_group_dict"] = copy.deepcopy(self.commands)
        cfg["display"] = False          # the GUI shows the cameras, not OpenCV windows
        cfg["log_confirmation"] = False
        cfg["log_to_stream"] = False
        if "log_directory" in cfg:
            cfg["log_directory"] = str((APP_DIR / cfg["log_directory"]).resolve())
        return cfg


DEFAULT_SETTINGS = {
    "speed": {"max": 1.0, "default": 0.3, "min": 0.3},
    "limits": {
        "margin": 0.2,
        "slowdown_zone": 1.0,
        "min_speed_fraction": 0.15,
        "bend_radius_mm": 150.0,
        "bend_slack": 1.0,
        "bend_stop": False,
        "coordinated_scaling": True,
    },
    "safety": {
        "loop_hz": 50,
        "resend_s": 0.2,
        "deadman_s": 0.5,
        "require_encoder": True,
        "stale_timeout_s": 0.5,
        "current_trip_enabled": True,
        "current_trip_rise_a": 1.0,
        "direction_check": True,
        "direction_min_move": 0.05,
    },
    "sensors": {
        "warmup_s": 1.0,
        "encoder_max_abs": 1e6,
        "encoder_jump": 5.0,
        "encoder_confirm": 5,
        "encoder_confirm_tol": 0.5,
        "current_max_abs": 1000.0,
        "current_median": 5,
        "current_stuck_samples": 40,
    },
    "position": {
        "tolerance": 0.08,
        "slow_zone": 0.5,
        "min_frac": 0.2,
        "stall_s": 2.0,
    },
    "gamepad": {
        "enabled": True,
        "device": "/dev/input/js0",
        "deadzone": 0.15,
        "hold_s": 1.0,
        "speed_step": 10,
        "invert": {"left_x": False, "left_y": False, "right_x": False, "right_y": False},
    },
    "geometry": {
        "guide_spacing_mm": 60.0,
        "segment_mm": 60.0,
        "plate_radius_mm": 43.0,
        "base_plate_mm": 25.0,
        "tip_plate_mm": 33.0,
        "mm_per_unit": 1.0,
        "bottom_stop_mm": 0.0,
        "top_stop_mm": 0.0,
    },
    "rates_ms": {"camera": 200, "current": 50, "temp": 0, "encoder": 20, "switch": 0},
    "invert": {},
    "unsigned_encoders": [],
}


def merge_defaults(data: dict, defaults: dict) -> dict:
    out = copy.deepcopy(defaults)
    for k, v in (data or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_defaults(v, out[k])
        else:
            out[k] = v
    return out


def load_settings() -> dict:
    data = load_yaml(LIMB_CONFIG_PATH) if LIMB_CONFIG_PATH.exists() else {}
    return merge_defaults(data, DEFAULT_SETTINGS)


def load_limb(name: str) -> LimbSetup:
    files = LimbFiles(name)
    if not files.labels.exists():
        raise FileNotFoundError(f"no labels file for limb '{name}' at {files.labels}")
    labels = {str(k).upper(): str(v) for k, v in load_yaml(files.labels).items()}
    commands = load_yaml(files.commands) if files.commands.exists() else {}
    validate_commands(commands)
    brain = load_yaml(BRAIN_CONFIG_PATH)
    return LimbSetup(
        name=name,
        files=files,
        labels=labels,
        commands=commands,
        calibration=Calibration.load(files.calibration),
        settings=load_settings(),
        brain=brain,
    )
