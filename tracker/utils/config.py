"""Layered YAML configuration with dotted access."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, extra: dict) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _read(path: Path) -> dict:
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def _write(path: Path, data: dict) -> None:
    """Replace atomically, so a crash while saving cannot leave half a config file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
    os.replace(tmp, path)


class Config:
    """`cfg["control.pan.kp"]` reads and writes; unknown keys raise KeyError."""

    def __init__(self, data: dict, directory: Path | None = None) -> None:
        self.data = data
        self.dir = directory
        self._changed: dict[str, Any] = {}

    @classmethod
    def load(cls, path: str | Path | None = None, mode: str | None = None,
             overrides: list[str] = (), use_local: bool = True) -> "Config":
        path = Path(path) if path else ROOT / "config" / "config.yaml"
        if not path.exists():
            raise FileNotFoundError(path)
        data = _read(path)
        mode = mode or data["mode"]
        modes = data.pop("modes", {})
        if mode not in modes:
            raise ValueError(f"unknown mode '{mode}', choose one of {sorted(modes)}")
        _merge(data, modes[mode])
        data["mode"] = mode
        if use_local:
            _merge(data, _read(path.parent / "local.yaml").get(mode, {}))
        data["hsv"] = _read(path.parent / "hsv_presets.yaml")
        cfg = cls(data, path.parent)
        for item in overrides:
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"--set needs key=value, got '{item}'")
            cfg[key]  # reject typos instead of silently adding a key nobody reads
            cfg[key] = yaml.safe_load(value)
        return cfg

    def __getitem__(self, key: str) -> Any:
        node = self.data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"unknown config key '{key}'")
            node = node[part]
        return node

    def __setitem__(self, key: str, value: Any) -> None:
        *parents, leaf = key.split(".")
        node = self.data
        for part in parents:
            node = node[part]
        node[leaf] = value

    def set_live(self, key: str, value: Any) -> None:
        """Change at runtime and remember it for `save()`."""
        self[key] = value
        self._changed[key] = value

    def save(self) -> Path:
        """Write runtime changes to local.yaml (per mode) and the HSV presets."""
        if self.dir is None:
            raise RuntimeError("this config was not loaded from a file")
        path = self.dir / "local.yaml"
        local = _read(path)
        section = local.setdefault(self["mode"], {})
        for key, value in self._changed.items():
            node = section
            *parents, leaf = key.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        _write(path, local)
        _write(self.dir / "hsv_presets.yaml", self["hsv"])
        return path

    def reload_hsv(self) -> None:
        if self.dir is None:
            raise RuntimeError("this config was not loaded from a file")
        self["hsv"] = _read(self.dir / "hsv_presets.yaml")

    @staticmethod
    def resolve(path: str | Path) -> Path:
        """Relative paths are relative to the project, not the shell's current folder."""
        path = Path(path)
        return path if path.is_absolute() else ROOT / path
