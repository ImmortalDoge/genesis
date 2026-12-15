"""ExtensionRegistry with forkserver-safe declarative loading, dependency checks, and snapshot reconciliation."""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import TYPE_CHECKING, Any

from genesis.extensions.base import ExtensionRuntime, ExtensionState, SimulationExtension

if TYPE_CHECKING:
    from genesis.config import SimConfig
    from genesis.core.state import WorldState


class ExtensionRegistry:
    """Global registry mapping extension names -> SimulationExtension instances (ADR-0003 §3.1)."""

    def __init__(self) -> None:
        self._by_name: dict[str, SimulationExtension] = {}
        self._by_id: dict[int, str] = {}
        self._entry_points_loaded: bool = False

    def register(self, ext: SimulationExtension, *, replace: bool = False) -> None:
        if not ext.name or "__" in ext.name:
            raise ValueError(f"Invalid extension name: {ext.name!r} (non-empty and no '__').")
        if int(ext.ext_id) < 1:
            raise ValueError(f"Extension {ext.name!r} ext_id must be >= 1, got {ext.ext_id!r}.")
        if ext.name in self._by_name and not replace:
            existing = self._by_name[ext.name]
            if type(existing) is type(ext) and existing.ext_id == ext.ext_id:
                return
            raise ValueError(f"Duplicate extension registration for name {ext.name!r}.")
        owner = self._by_id.get(int(ext.ext_id))
        if owner is not None and owner != ext.name:
            raise ValueError(
                f"Duplicate extension ext_id={ext.ext_id}: already owned by {owner!r}, cannot assign to {ext.name!r}."
            )
        if replace and ext.name in self._by_name:
            old_id = int(self._by_name[ext.name].ext_id)
            self._by_id.pop(old_id, None)
        self._by_name[ext.name] = ext
        self._by_id[int(ext.ext_id)] = ext.name

    def unregister(self, name: str) -> None:
        ext = self._by_name.pop(name, None)
        if ext is not None:
            self._by_id.pop(int(ext.ext_id), None)

    def _ensure_entry_points_loaded(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        try:
            eps = importlib.metadata.entry_points(group="genesis.extensions")
        except Exception:
            return
        for ep in eps:
            try:
                obj = ep.load()
                inst = obj() if isinstance(obj, type) else obj
                if isinstance(inst, SimulationExtension):
                    self.register(inst)
            except Exception as exc:
                raise RuntimeError(f"Failed loading genesis.extensions entry point {ep.name!r}: {exc}") from exc

    def load_from_spec(self, class_path: str) -> SimulationExtension:
        """Idempotently load and register a user extension from `module.path:ClassName` (forkserver-safe)."""
        if ":" not in class_path:
            raise ValueError(f"Invalid extension class path {class_path!r}; expected 'module.path:ClassName'.")
        mod_name, attr_name = class_path.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, attr_name)
        inst = cls() if isinstance(cls, type) else cls
        if not isinstance(inst, SimulationExtension):
            raise TypeError(f"{class_path!r} did not resolve to a SimulationExtension instance.")
        self.register(inst)
        return inst

    def get(self, name: str, *, class_path: str | None = None) -> SimulationExtension:
        if name in self._by_name:
            return self._by_name[name]
        if class_path:
            inst = self.load_from_spec(class_path)
            if inst.name != name:
                raise ValueError(
                    f"Extension class {class_path!r} registered name {inst.name!r}, expected {name!r}."
                )
            return inst
        self._ensure_entry_points_loaded()
        if name in self._by_name:
            return self._by_name[name]
        raise ValueError(f"Unknown extension: {name!r}. Registered: {sorted(self._by_name.keys())}")

    def list_names(self) -> list[str]:
        self._ensure_entry_points_loaded()
        return sorted(self._by_name.keys())

    def resolve_active_entries(
        self,
        sim_cfg: SimConfig,
        *,
        validate_cross: bool = True,
    ) -> list[tuple[SimulationExtension, Any]]:
        """Parse and validate all configured extensions, returning enabled entries in (priority, name) order."""
        raw_exts = sim_cfg.extensions
        if not raw_exts:
            return []
        if not isinstance(raw_exts, dict):
            raise ValueError(f"SimConfig.extensions must be a mapping, got {type(raw_exts).__name__}.")

        active: list[tuple[SimulationExtension, Any]] = []
        active_names: set[str] = set()

        for name, raw_cfg in raw_exts.items():
            if not isinstance(raw_cfg, dict):
                raise ValueError(f"extensions.{name} must be a mapping, got {type(raw_cfg).__name__}.")
            class_path = raw_cfg.get("class_path")
            if class_path is not None and not isinstance(class_path, str):
                raise ValueError(f"extensions.{name}.class_path must be a string.")
            ext = self.get(name, class_path=class_path)
            raw_enabled = raw_cfg.get("enabled", False)
            if not isinstance(raw_enabled, bool):
                raise ValueError(
                    f"extensions.{name}.enabled must be a bool, got {type(raw_enabled).__name__}: {raw_enabled!r}."
                )
            enabled = raw_enabled
            # Always parse config even if disabled so typos are caught early
            cfg_body = {k: v for k, v in raw_cfg.items() if k not in ("enabled", "class_path")}
            parsed = ext.parse_config(cfg_body)
            if enabled:
                active.append((ext, parsed))
                active_names.add(ext.name)

        # Check depends_on & conflicts_with across active extensions
        for ext, _ in active:
            for dep in ext.depends_on:
                if dep not in active_names:
                    raise ValueError(
                        f"Extension {ext.name!r} requires extension {dep!r}, which is not enabled."
                    )
            for conf in ext.conflicts_with:
                if conf in active_names:
                    raise ValueError(
                        f"Extension {ext.name!r} conflicts with enabled extension {conf!r}."
                    )

        if validate_cross:
            for ext, parsed in active:
                ext.validate_config(sim_cfg, parsed)

        active.sort(key=lambda pair: (int(pair[0].priority), str(pair[0].name)))
        return active


REGISTRY = ExtensionRegistry()


class NoOpExtension(SimulationExtension):
    """Built-in minimal no-op extension for C1-ext / C2-ext overhead & plumbing benchmarks."""

    name = "noop"
    ext_id = 999
    priority = 500
    version = "1.0.0"
    state_schema_version = "1.0"

    def parse_config(self, raw: dict[str, Any]) -> dict[str, Any]:
        if raw:
            raise ValueError(f"Unknown configuration key(s) in extensions.noop: {sorted(raw.keys())}")
        return {}


REGISTRY.register(NoOpExtension())

# Declaratively register built-in Epoch 1 extensions (forkserver-safe on import)
def _register_builtin_extensions() -> None:
    from genesis.extensions.genetics_ext import GeneticsExtExtension
    from genesis.extensions.virology import VirologyExtension

    REGISTRY.register(GeneticsExtExtension())
    REGISTRY.register(VirologyExtension())


_register_builtin_extensions()


def build_extension_runtime(
    state: WorldState,
    *,
    debug_validate: bool = False,
) -> ExtensionRuntime | None:
    """Create ExtensionRuntime for active extensions in state.config (or None when none are active)."""
    entries = REGISTRY.resolve_active_entries(state.config, validate_cross=True)
    if not entries:
        return None
    return ExtensionRuntime(
        entries=entries,
        height=state.height,
        width=state.width,
        cap=state.cap,
        debug_validate=debug_validate,
        bound_config=state.config,
    )


def initialize_extensions_for_new_state(
    state: WorldState,
    *,
    debug_validate: bool = False,
) -> ExtensionRuntime | None:
    """Allocate ExtensionState and invoke on_init for all enabled extensions on a tick-0 WorldState."""
    runtime = build_extension_runtime(state, debug_validate=debug_validate)
    if runtime is None:
        state._ext_runtime = None
        return None
    for ext, ext_cfg in runtime.entries:
        ext_state = ext.create_state(state, ext_cfg)
        ext.on_init(state, ext_state, ext_cfg)
        state.extensions[ext.name] = ext_state
    state._ext_runtime = runtime
    return runtime


def reconcile_extensions(
    state: WorldState,
    *,
    allow_detach: bool = False,
    debug_validate: bool = False,
) -> ExtensionRuntime | None:
    """Reconcile loaded snapshot state.extensions with state.config during A/B branching (ADR-0003 §3.6)."""
    from genesis.storage import IncompatibleSnapshotError

    entries = REGISTRY.resolve_active_entries(state.config, validate_cross=True)
    desired_names = {ext.name for ext, _ in entries}
    existing_names = set(state.extensions.keys())

    # Guard against silent detachment of extensions present in the loaded snapshot
    to_detach = existing_names - desired_names
    if to_detach:
        if not allow_detach:
            raise IncompatibleSnapshotError(
                f"Cannot silently disable snapshot extension(s) {sorted(to_detach)} without allow_detach=True."
            )
        for name in to_detach:
            state.extensions.pop(name, None)

    if not entries:
        state._ext_runtime = None
        return None

    runtime = ExtensionRuntime(
        entries=entries,
        height=state.height,
        width=state.width,
        cap=state.cap,
        debug_validate=debug_validate,
        bound_config=state.config,
    )
    for ext, ext_cfg in runtime.entries:
        if ext.name in state.extensions:
            ext_state: ExtensionState = state.extensions[ext.name]
            if int(ext_state.ext_id) != int(ext.ext_id):
                raise IncompatibleSnapshotError(
                    f"Extension {ext.name!r} ext_id mismatch: snapshot={ext_state.ext_id}, runtime={ext.ext_id}."
                )
            if ext_state.state_schema_version != ext.state_schema_version:
                raise IncompatibleSnapshotError(
                    f"Extension {ext.name!r} state_schema_version mismatch: "
                    f"snapshot={ext_state.state_schema_version!r}, runtime={ext.state_schema_version!r}."
                )
            ext.restore_scratch(state, ext_state, ext_cfg)
        else:
            ext_state = ext.create_state(state, ext_cfg)
            ext.on_branch_attach(state, ext_state, ext_cfg)
            state.extensions[ext.name] = ext_state

    state._ext_runtime = runtime
    return runtime
