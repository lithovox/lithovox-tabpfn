"""Standalone data models, flow preparation, and bundle loaders for lithovox-app exports.

Reads `case.json` and `rust_kriging.zip` produced by `lithovox-app`'s `export_tabpfn` example,
reproduces `lithovox-app`'s pre-kriging reference-line steps and grid geometry in pure Python +
NumPy, and reconstructs precomputed Rust `Model2d` grids with SHA-256 verification.
"""

import bisect
import hashlib
import json
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

CASE_SCHEMA_VERSION = 1
BUNDLE_SCHEMA_VERSION = 1
BUNDLE_FILENAME = "rust_kriging.zip"

MAX_VOXELS = 20_000_000
TARGET_VOXELS = 4_000_000
MAX_HALF_WINDOW = 15
MAX_LAYER_SHIFT = 50.0
DUPLICATE_CHAINAGE = 1e-3

END_TOLERANCE = 1e-6
AT_END_TOLERANCE = 0.01
Z_TOLERANCE = 0.1
SEARCH_STEP = 0.1
NEIGHBOUR_GAP = 0.1
MAX_SNAP_DX = 100.0

CONFIDENT = 250
SET = 255


def confidence_byte(confidence: Any) -> np.ndarray:
    """Convert confidence values in `[0, 1]` to `0..250` bytes (half away from zero)."""
    return np.floor(np.clip(confidence, 0.0, 1.0) * CONFIDENT + 0.5).astype(np.uint8)


@dataclass(frozen=True)
class ProfileLayer:
    top: float
    bottom: float
    soil: str


@dataclass(frozen=True)
class SoilProfile:
    chainage: float
    weight: float
    layers: tuple[ProfileLayer, ...]


@dataclass(frozen=True)
class Parameters:
    range: float = 100.0
    sill: float = 1.0
    nugget: float = 0.1
    anisotropy: float = 10.0


@dataclass(frozen=True)
class Settings:
    dx: float = 1.0
    dz: float = 0.1
    half_window: int = 4
    manual: Parameters | None = None
    follow_layers: bool = False
    max_layer_shift: float = 3.0


@dataclass(frozen=True)
class Geometry:
    dx: float
    dz: float
    z_min: float
    nx: int
    nz: int
    profiles: tuple[SoilProfile, ...]
    top: float
    bottom: float


@dataclass
class Model2d:
    dx: float
    dz: float
    z_min: float
    nx: int
    nz: int
    parameters: Parameters
    fitted: bool
    half_window: int
    max_layer_shift: float | None
    soils: list[str]
    cells: np.ndarray
    agreement: np.ndarray = field(default=None)  # type: ignore[assignment]
    support: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cells.shape != (self.nx, self.nz):
            raise ValueError(f"Expected ({self.nx}, {self.nz}) cells, got {self.cells.shape}")
        if self.agreement is None:
            self.agreement = np.full(self.cells.shape, SET, dtype=np.uint8)
        if self.support is None:
            self.support = np.full(self.cells.shape, SET, dtype=np.uint8)
        if self.agreement.shape != self.cells.shape or self.support.shape != self.cells.shape:
            raise ValueError("Model2d confidence arrays do not match cell grid shape")


@dataclass(frozen=True)
class BenchmarkLayer:
    top: float
    bottom: float
    soil: str


@dataclass(frozen=True)
class BenchmarkProfile:
    id: str
    chainage: float
    weight: float
    layers: tuple[BenchmarkLayer, ...]


@dataclass(frozen=True)
class BenchmarkGrid:
    dx: float
    dz: float
    z_min: float
    nx: int
    nz: int


@dataclass(frozen=True)
class FlowExtrapolate:
    on: bool = False
    dx: float = 10.0


@dataclass(frozen=True)
class FlowCopyToLimits:
    on: bool = False
    left: bool = True
    right: bool = True


@dataclass(frozen=True)
class FlowSnap:
    on: bool = False
    direction: Literal["x", "z"] = "x"
    max_dx: float = 3.0


@dataclass(frozen=True)
class FlowRemoveTopLayer:
    on: bool = False
    soil: str | None = None


@dataclass(frozen=True)
class FlowKriging:
    method: str = "indicator"
    dx: float = 1.0
    dz: float = 0.1
    half_window: int = 4
    manual: Parameters | None = None
    follow_layers: bool = False
    max_layer_shift: float = 3.0

    def settings(self) -> Settings:
        return Settings(
            dx=self.dx,
            dz=self.dz,
            half_window=self.half_window,
            manual=self.manual,
            follow_layers=self.follow_layers,
            max_layer_shift=self.max_layer_shift,
        )


@dataclass(frozen=True)
class FlowApplySurface:
    on: bool = False
    fill: Literal["below", "sideways", "soil"] = "below"
    fill_soil: str | None = None


@dataclass(frozen=True)
class FlowFixedTopLayer:
    on: bool = False
    thickness: float = 0.5
    soil: str | None = None


@dataclass(frozen=True)
class FlowTopLayer:
    on: bool = False


@dataclass(frozen=True)
class FlowCutOff:
    on: bool = False
    start: float = 0.0
    end: float = 0.0


@dataclass(frozen=True)
class LineFlow:
    extrapolate: FlowExtrapolate = FlowExtrapolate()
    copy_to_limits: FlowCopyToLimits = FlowCopyToLimits()
    snap: FlowSnap = FlowSnap()
    remove_top_layer: FlowRemoveTopLayer = FlowRemoveTopLayer()
    kriging: FlowKriging = FlowKriging()
    apply_surface: FlowApplySurface = FlowApplySurface()
    fixed_top_layer: FlowFixedTopLayer = FlowFixedTopLayer()
    top_layer: FlowTopLayer = FlowTopLayer()
    cut_off: FlowCutOff = FlowCutOff()


@dataclass(frozen=True)
class BenchmarkCase:
    schema_version: int
    project_id: str | None
    line_id: int
    length: float
    grid: BenchmarkGrid
    soils: tuple[str, ...]
    profiles: tuple[BenchmarkProfile, ...]
    ground: tuple[tuple[float, float | None], ...]
    flow: LineFlow
    dataset_hash: str
    raw_payload: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class EvaluationFold:
    index: int
    held_out: tuple[str, ...]
    context: tuple[str, ...]
    kind: Literal["interior", "end", "block"]


@dataclass(frozen=True)
class Prepared:
    context: list[SoilProfile]
    profiles: list[SoilProfile]
    grid: Geometry


@dataclass(frozen=True)
class RustBundle:
    path: Path
    manifest: dict[str, Any]
    soil_colors: dict[str, tuple[int, int, int]]
    full_models: dict[str, tuple[Model2d | Exception, float]]
    folds: dict[int, dict[str, tuple[Model2d | Exception, float]]]
    fold_errors: dict[int, str]


def _check_keys(data: dict[str, Any], allowed: set[str], label: str) -> None:
    extra = set(data) - allowed
    if extra:
        raise ValueError(f"Unexpected fields in {label}: {sorted(extra)}")


def _finite_float(value: Any, label: str) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    return out


def _parse_flow(raw: dict[str, Any]) -> LineFlow:
    _check_keys(
        raw,
        {
            "extrapolate",
            "copy_to_limits",
            "snap",
            "remove_top_layer",
            "kriging",
            "apply_surface",
            "fixed_top_layer",
            "top_layer",
            "cut_off",
        },
        "flow",
    )
    ext = raw.get("extrapolate", {})
    ctl = raw.get("copy_to_limits", {})
    snp = raw.get("snap", {})
    rtl = raw.get("remove_top_layer", {})
    krg = raw.get("kriging", {})
    aps = raw.get("apply_surface", {})
    ftl = raw.get("fixed_top_layer", {})
    tpl = raw.get("top_layer", {})
    cut = raw.get("cut_off", {})

    manual_raw = krg.get("manual")
    manual = None
    if manual_raw is not None:
        _check_keys(manual_raw, {"range", "sill", "nugget", "anisotropy"}, "flow.kriging.manual")
        manual = Parameters(
            range=_finite_float(manual_raw["range"], "manual.range"),
            sill=_finite_float(manual_raw["sill"], "manual.sill"),
            nugget=_finite_float(manual_raw["nugget"], "manual.nugget"),
            anisotropy=_finite_float(manual_raw["anisotropy"], "manual.anisotropy"),
        )
    direction = str(snp.get("direction", "x"))
    if direction not in ("x", "z"):
        raise ValueError(f"Unsupported snap direction {direction!r}")
    fill = str(aps.get("fill", "below"))
    if fill not in ("below", "sideways", "soil"):
        raise ValueError(f"Unsupported apply_surface fill {fill!r}")

    return LineFlow(
        extrapolate=FlowExtrapolate(
            on=bool(ext.get("on", False)),
            dx=_finite_float(ext.get("dx", 10.0), "extrapolate.dx"),
        ),
        copy_to_limits=FlowCopyToLimits(
            on=bool(ctl.get("on", False)),
            left=bool(ctl.get("left", True)),
            right=bool(ctl.get("right", True)),
        ),
        snap=FlowSnap(
            on=bool(snp.get("on", False)),
            direction=direction,  # type: ignore[arg-type]
            max_dx=_finite_float(snp.get("max_dx", 3.0), "snap.max_dx"),
        ),
        remove_top_layer=FlowRemoveTopLayer(
            on=bool(rtl.get("on", False)),
            soil=None if rtl.get("soil") is None else str(rtl["soil"]),
        ),
        kriging=FlowKriging(
            method=str(krg.get("method", "indicator")),
            dx=_finite_float(krg.get("dx", 1.0), "kriging.dx"),
            dz=_finite_float(krg.get("dz", 0.1), "kriging.dz"),
            half_window=int(krg.get("half_window", 4)),
            manual=manual,
            follow_layers=bool(krg.get("follow_layers", False)),
            max_layer_shift=_finite_float(
                krg.get("max_layer_shift", 3.0), "kriging.max_layer_shift"
            ),
        ),
        apply_surface=FlowApplySurface(
            on=bool(aps.get("on", False)),
            fill=fill,  # type: ignore[arg-type]
            fill_soil=None if aps.get("fill_soil") is None else str(aps["fill_soil"]),
        ),
        fixed_top_layer=FlowFixedTopLayer(
            on=bool(ftl.get("on", False)),
            thickness=_finite_float(ftl.get("thickness", 0.5), "fixed_top_layer.thickness"),
            soil=None if ftl.get("soil") is None else str(ftl["soil"]),
        ),
        top_layer=FlowTopLayer(on=bool(tpl.get("on", False))),
        cut_off=FlowCutOff(
            on=bool(cut.get("on", False)),
            start=_finite_float(cut.get("start", 0.0), "cut_off.start"),
            end=_finite_float(cut.get("end", 0.0), "cut_off.end"),
        ),
    )


def parse_case_dict(raw: dict[str, Any]) -> BenchmarkCase:
    """Validate and parse a `BenchmarkCase` JSON dictionary."""
    _check_keys(
        raw,
        {
            "schema_version",
            "project_id",
            "line_id",
            "length",
            "grid",
            "soils",
            "profiles",
            "ground",
            "flow",
            "dataset_hash",
        },
        "case.json",
    )
    version = int(raw.get("schema_version", CASE_SCHEMA_VERSION))
    if version != CASE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported case.json schema_version {version!r}")
    length = _finite_float(raw["length"], "length")
    if length <= 0:
        raise ValueError("Line length must be positive")

    grid_raw = raw["grid"]
    _check_keys(grid_raw, {"dx", "dz", "z_min", "nx", "nz"}, "case.grid")
    grid = BenchmarkGrid(
        dx=_finite_float(grid_raw["dx"], "grid.dx"),
        dz=_finite_float(grid_raw["dz"], "grid.dz"),
        z_min=_finite_float(grid_raw["z_min"], "grid.z_min"),
        nx=int(grid_raw["nx"]),
        nz=int(grid_raw["nz"]),
    )
    if grid.dx <= 0 or grid.dz <= 0 or grid.nx <= 0 or grid.nz <= 0:
        raise ValueError("Grid dimensions and steps must be positive")

    soils = tuple(str(s) for s in raw["soils"])
    if not soils or list(soils) != sorted(set(soils)):
        raise ValueError("case.soils must be non-empty, unique, and sorted")

    profiles: list[BenchmarkProfile] = []
    seen_ids: set[str] = set()
    for p_raw in raw["profiles"]:
        _check_keys(p_raw, {"id", "chainage", "weight", "layers"}, "profile")
        pid = str(p_raw["id"])
        if not pid or pid in seen_ids:
            raise ValueError(f"Invalid or duplicate profile id {pid!r}")
        seen_ids.add(pid)
        chainage = _finite_float(p_raw["chainage"], f"profile[{pid}].chainage")
        weight = _finite_float(p_raw.get("weight", 1.0), f"profile[{pid}].weight")
        if weight <= 0:
            raise ValueError("Profile weight must be positive")
        layers: list[BenchmarkLayer] = []
        for l_raw in p_raw["layers"]:
            _check_keys(l_raw, {"top", "bottom", "soil"}, "layer")
            top = _finite_float(l_raw["top"], "layer.top")
            bottom = _finite_float(l_raw["bottom"], "layer.bottom")
            if top <= bottom:
                raise ValueError("Layer top must lie above bottom")
            soil = str(l_raw["soil"])
            if not soil:
                raise ValueError("Layer soil must not be empty")
            layers.append(BenchmarkLayer(top=top, bottom=bottom, soil=soil))
        if not layers:
            raise ValueError(f"Profile {pid!r} has no layers")
        profiles.append(
            BenchmarkProfile(id=pid, chainage=chainage, weight=weight, layers=tuple(layers))
        )
    if not profiles:
        raise ValueError("case.profiles must not be empty")

    ground: list[tuple[float, float | None]] = []
    for pair in raw.get("ground", []):
        if len(pair) != 2:
            raise ValueError("ground entries must be [chainage, level | null]")
        gx = _finite_float(pair[0], "ground.chainage")
        gz = None if pair[1] is None else _finite_float(pair[1], "ground.level")
        ground.append((gx, gz))

    flow = _parse_flow(raw.get("flow", {}))
    return BenchmarkCase(
        schema_version=version,
        project_id=None if raw.get("project_id") is None else str(raw["project_id"]),
        line_id=int(raw.get("line_id", 0)),
        length=length,
        grid=grid,
        soils=soils,
        profiles=tuple(profiles),
        ground=tuple(ground),
        flow=flow,
        dataset_hash=str(raw.get("dataset_hash", "")),
        raw_payload=raw,
    )


def load_case(path: Path) -> BenchmarkCase:
    """Read and validate `case.json`."""
    return parse_case_dict(json.loads(path.read_text()))


def fingerprint(case: BenchmarkCase) -> str:
    """Canonical SHA-256 dataset hash matching `lithovox-app`'s `benchmark_export::fingerprint`."""
    payload = dict(case.raw_payload)
    payload.pop("dataset_hash", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def to_soil_profile(profile: BenchmarkProfile) -> SoilProfile:
    layers = sorted(profile.layers, key=lambda layer: -layer.top)
    return SoilProfile(
        chainage=profile.chainage,
        weight=profile.weight,
        layers=tuple(ProfileLayer(layer.top, layer.bottom, layer.soil) for layer in layers),
    )


def foldability(case: BenchmarkCase) -> str | None:
    if len(case.profiles) < 3:
        return "At least three soil profiles are needed to hold one out and keep two as context"
    return None


def make_folds(case: BenchmarkCase, block_size: int = 1) -> list[EvaluationFold]:
    if block_size < 1:
        raise ValueError("The block size must be at least one")
    if foldability(case) is not None:
        return []
    ordered = sorted(case.profiles, key=lambda p: p.chainage)
    ids = [p.id for p in ordered]
    folds: list[EvaluationFold] = []
    if block_size == 1:
        for index, pid in enumerate(ids):
            context = tuple(other for other in ids if other != pid)
            kind: Literal["interior", "end"] = (
                "end" if index in (0, len(ids) - 1) else "interior"
            )
            folds.append(
                EvaluationFold(
                    index=len(folds), held_out=(pid,), context=context, kind=kind
                )
            )
        return folds
    for start in range(0, len(ids), block_size):
        held_out = tuple(ids[start : start + block_size])
        context = tuple(ids[:start] + ids[start + block_size :])
        if len(context) < 2:
            continue
        folds.append(
            EvaluationFold(
                index=len(folds), held_out=held_out, context=context, kind="block"
            )
        )
    return folds


def fold_profiles(
    case: BenchmarkCase, fold: EvaluationFold
) -> tuple[list[SoilProfile], list[SoilProfile]]:
    by_id = {p.id: p for p in case.profiles}
    try:
        context = [to_soil_profile(by_id[pid]) for pid in fold.context]
        held_out = [to_soil_profile(by_id[pid]) for pid in fold.held_out]
    except KeyError as error:
        raise ValueError(f"Fold names a profile not in case.json: {error}") from error
    return context, held_out


# --- Pre-kriging flow steps & geometry matching lithovox-app (`flow.rs`, `grid2d.rs`) ---


def ground_at(ground: tuple[tuple[float, float | None], ...], along: float) -> float | None:
    if not ground:
        return None
    xs = [pt[0] for pt in ground]
    i = bisect.bisect_right(xs, along)
    if i == 0:
        return None
    a0, z0 = ground[i - 1]
    if i == len(ground):
        return z0 if along - a0 < 1e-9 else None
    a1, z1 = ground[i]
    f = (along - a0) / (a1 - a0)
    if f <= 0.0:
        return z0
    if z0 is None or z1 is None:
        return None
    return z0 + f * (z1 - z0)


def _sorted_layers(profile: SoilProfile) -> SoilProfile:
    return SoilProfile(
        chainage=profile.chainage,
        weight=profile.weight,
        layers=tuple(sorted(profile.layers, key=lambda layer: -layer.top)),
    )


def _by_chainage(profiles: list[SoilProfile]) -> list[SoilProfile]:
    return sorted(profiles, key=lambda p: p.chainage)


def _outermost(profiles: list[SoilProfile]) -> tuple[SoilProfile, SoilProfile]:
    ordered = _by_chainage(profiles)
    return ordered[0], ordered[-1]


def _extrapolate(profiles: list[SoilProfile], length: float, dx: float) -> list[SoilProfile]:
    if not profiles:
        return profiles
    left, right = _outermost(profiles)
    copies: list[SoilProfile] = []
    k = 1
    while left.chainage - k * dx >= -END_TOLERANCE:
        copies.append(
            SoilProfile(max(left.chainage - k * dx, 0.0), left.weight, left.layers)
        )
        k += 1
    k = 1
    while right.chainage + k * dx <= length + END_TOLERANCE:
        copies.append(
            SoilProfile(min(right.chainage + k * dx, length), right.weight, right.layers)
        )
        k += 1
    return _by_chainage(profiles + copies) if copies else profiles


def _copy_to_limits(
    profiles: list[SoilProfile], length: float, settings: FlowCopyToLimits
) -> list[SoilProfile]:
    if not profiles:
        return profiles
    left, right = _outermost(profiles)
    copies: list[SoilProfile] = []
    if settings.left and not any(p.chainage <= AT_END_TOLERANCE for p in profiles):
        copies.append(SoilProfile(0.0, left.weight, left.layers))
    if settings.right and not any(p.chainage >= length - AT_END_TOLERANCE for p in profiles):
        copies.append(SoilProfile(length, right.weight, right.layers))
    return _by_chainage(profiles + copies) if copies else profiles


def _snap_to_ground(profile: SoilProfile, level: float) -> SoilProfile | None:
    snapped = _sorted_layers(profile)
    layers = list(snapped.layers)
    if level >= layers[0].top:
        layers[0] = ProfileLayer(level, layers[0].bottom, layers[0].soil)
        return SoilProfile(snapped.chainage, snapped.weight, tuple(layers))
    kept = [layer for layer in layers if layer.bottom < level]
    if not kept:
        return None
    kept[0] = ProfileLayer(min(kept[0].top, level), kept[0].bottom, kept[0].soil)
    return SoilProfile(snapped.chainage, snapped.weight, tuple(kept))


def _snap_along(
    ground: tuple[tuple[float, float | None], ...],
    along: float,
    top: float,
    lo: float,
    hi: float,
) -> float:
    steps = math.ceil(max(along - lo, hi - along) / SEARCH_STEP)
    if steps < 0:
        return along
    closest: tuple[float, float] | None = None
    for k in range(steps + 1):
        candidates = [along] if k == 0 else [along - k * SEARCH_STEP, along + k * SEARCH_STEP]
        for candidate in candidates:
            if candidate < lo or candidate > hi:
                continue
            z = ground_at(ground, candidate)
            if z is None:
                continue
            miss = abs(z - top)
            if miss <= Z_TOLERANCE:
                return candidate
            if closest is None or miss < closest[1]:
                closest = (candidate, miss)
    return closest[0] if closest is not None else along


def _snap(
    profiles: list[SoilProfile],
    length: float,
    settings: FlowSnap,
    ground: tuple[tuple[float, float | None], ...],
) -> list[SoilProfile]:
    if not profiles or not ground:
        return profiles
    if settings.direction == "z":
        out: list[SoilProfile] = []
        for p in profiles:
            level = ground_at(ground, p.chainage)
            snapped = _snap_to_ground(p, level) if level is not None else p
            if snapped is not None:
                out.append(snapped)
        return out
    max_dx = min(max(settings.max_dx, 0.0), MAX_SNAP_DX)
    ordered = _by_chainage(profiles)
    snapped_x: list[SoilProfile] = []
    for i, profile in enumerate(ordered):
        prev_c = snapped_x[-1].chainage + NEIGHBOUR_GAP if snapped_x else 0.0
        next_c = ordered[i + 1].chainage - NEIGHBOUR_GAP if i + 1 < len(ordered) else length
        lo = max(profile.chainage - max_dx, prev_c)
        hi = min(profile.chainage + max_dx, next_c)
        moved = _sorted_layers(profile)
        new_chainage = (
            _snap_along(ground, profile.chainage, moved.layers[0].top, lo, hi)
            if lo <= hi
            else moved.chainage
        )
        snapped_x.append(SoilProfile(new_chainage, moved.weight, moved.layers))
    return snapped_x


def _remove_top_layer(profiles: list[SoilProfile], soil: str) -> list[SoilProfile]:
    out: list[SoilProfile] = []
    for p in profiles:
        ordered = _sorted_layers(p)
        if not ordered.layers or ordered.layers[0].soil != soil:
            out.append(p)
        elif len(ordered.layers) > 1:
            out.append(SoilProfile(ordered.chainage, ordered.weight, ordered.layers[1:]))
    return out


def prepare_flow(
    flow: LineFlow,
    profiles: list[SoilProfile],
    length: float,
    ground: tuple[tuple[float, float | None], ...],
) -> list[SoilProfile]:
    """Run the reference-line steps before Kriging (`flow.rs::prepare`)."""
    if flow.extrapolate.on and flow.copy_to_limits.on:
        raise ValueError("Extrapolate and Copy to limits can't both be on")
    if flow.fixed_top_layer.on and flow.top_layer.on:
        raise ValueError("Add fixed top layer and Add top layer can't both be on")
    if flow.cut_off.on and flow.cut_off.end <= flow.cut_off.start:
        raise ValueError("Cut off: End must be after Start")
    data = [p for p in profiles if p.layers]
    if flow.extrapolate.on:
        data = _extrapolate(data, length, max(flow.extrapolate.dx, 1.0))
    if flow.copy_to_limits.on:
        data = _copy_to_limits(data, length, flow.copy_to_limits)
    if flow.snap.on:
        data = _snap(data, length, flow.snap, ground)
    if flow.remove_top_layer.on and flow.remove_top_layer.soil is not None:
        data = _remove_top_layer(data, flow.remove_top_layer.soil)
    return data


def suggest_dx(
    profiles: list[SoilProfile], length: float, dx: float, dz: float, max_voxels: int
) -> float:
    layers = [layer for p in profiles for layer in p.layers]
    if not layers:
        return dx
    top = max(layer.top for layer in layers)
    bottom = min(layer.bottom for layer in layers)
    nz = max(math.ceil((top - bottom) / dz), 1)
    return max(length * nz / max_voxels, dx)


def geometry(profiles: list[SoilProfile], length: float, settings: Settings) -> Geometry:
    """Compute the exact voxel grid `lithovox-app` builds for `profiles`."""
    dz, half_window = settings.dz, settings.half_window
    if not 0 <= half_window <= MAX_HALF_WINDOW:
        raise ValueError(f"half_window must be 0..{MAX_HALF_WINDOW}")
    if not (settings.dx > 0 and dz > 0):
        raise ValueError("Grid dx and dz must be positive")
    if not 0.0 <= settings.max_layer_shift <= MAX_LAYER_SHIFT:
        raise ValueError(f"max_layer_shift must be 0..{MAX_LAYER_SHIFT:g} m")
    dx = suggest_dx(profiles, length, settings.dx, dz, TARGET_VOXELS)

    kept: list[SoilProfile] = []
    for profile in sorted((p for p in profiles if p.layers), key=lambda p: p.chainage):
        if kept and profile.chainage - kept[-1].chainage < DUPLICATE_CHAINAGE:
            if profile.weight > kept[-1].weight:
                kept[-1] = profile
            continue
        kept.append(profile)
    if not kept:
        raise ValueError("Fold has no usable soil profiles after pre-kriging steps")

    nx = max(math.ceil(length / dx - 1e-9), 1)
    layers = [layer for p in kept for layer in p.layers]
    top = max(layer.top for layer in layers)
    bottom = min(layer.bottom for layer in layers)
    if top <= bottom:
        raise ValueError("Soil profiles have zero total thickness")
    z_min = math.floor(bottom / dz + 1e-9) * dz
    nz = max(math.ceil((top - z_min) / dz - 1e-9), 1)
    if nx * nz > MAX_VOXELS:
        raise ValueError(f"Grid exceeds {MAX_VOXELS} voxels ({nx} x {nz})")
    return Geometry(dx, dz, z_min, nx, nz, tuple(kept), top, bottom)


def prepare(case: BenchmarkCase, context: list[SoilProfile]) -> Prepared:
    profiles = prepare_flow(case.flow, context, case.length, case.ground)
    settings = case.flow.kriging.settings()
    return Prepared(
        context=context,
        profiles=profiles,
        grid=geometry(profiles, case.length, settings),
    )


def truth_codes(
    case: BenchmarkCase, grid: Geometry, held_out: list[SoilProfile]
) -> np.ndarray:
    """Held-out profiles' soils on `grid` as indices in `case.soils`; `-1` elsewhere."""
    index = {soil: i for i, soil in enumerate(case.soils)}
    truth = np.full((grid.nx, grid.nz), -1, dtype=np.int8)
    for profile in held_out:
        column = int(math.floor(profile.chainage / grid.dx))
        if not 0 <= column < grid.nx:
            continue
        for layer in profile.layers:
            if layer.soil not in index:
                continue
            first = max(math.ceil((layer.bottom - grid.z_min) / grid.dz - 0.5), 0)
            last = math.floor((layer.top - grid.z_min) / grid.dz - 0.5)
            if last < first or last < 0 or first >= grid.nz:
                continue
            truth[column, first : min(last + 1, grid.nz)] = index[layer.soil]
    return truth


def predicted_codes(case: BenchmarkCase, model: Model2d) -> np.ndarray:
    """Map `model.cells` (`model.soils` indices) onto `case.soils` indices (`-1` empty/unknown)."""
    index = {soil: i for i, soil in enumerate(case.soils)}
    converted = np.full(model.cells.shape, -1, dtype=np.int8)
    for model_index, soil in enumerate(model.soils):
        case_index = index.get(soil)
        if case_index is not None:
            converted[model.cells == model_index] = case_index
    return converted


# --- `rust_kriging.zip` archive loader ---


def discover_bundle(case_path: Path) -> Path | None:
    candidate = case_path.parent / BUNDLE_FILENAME
    return candidate if candidate.is_file() else None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_verified(archive: zipfile.ZipFile, name: str, hashes: dict[str, str]) -> bytes:
    expected = hashes.get(name)
    if expected is None:
        raise ValueError(f"Bundle manifest is missing SHA-256 for {name}")
    try:
        raw = archive.read(name)
    except KeyError as error:
        raise ValueError(f"Bundle archive is missing entry {name}") from error
    actual = _sha256_bytes(raw)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}")
    return raw


def _parse_outcome(
    archive: zipfile.ZipFile, outcome: dict[str, Any], hashes: dict[str, str]
) -> tuple[Model2d | Exception, float]:
    if "error" in outcome and "cells_entry" not in outcome:
        return RuntimeError(str(outcome["error"])), 0.0
    nx = int(outcome["nx"])
    nz = int(outcome["nz"])
    expected_len = nx * nz
    cells_raw = _read_verified(archive, outcome["cells_entry"], hashes)
    agreement_raw = _read_verified(archive, outcome["agreement_entry"], hashes)
    support_raw = _read_verified(archive, outcome["support_entry"], hashes)
    if (
        len(cells_raw) != expected_len
        or len(agreement_raw) != expected_len
        or len(support_raw) != expected_len
    ):
        raise ValueError(
            f"Model entry byte length does not match {nx}x{nz} grid ({expected_len} voxels)"
        )
    cells = np.frombuffer(cells_raw, dtype=np.int8).reshape((nx, nz)).copy()
    agreement = np.frombuffer(agreement_raw, dtype=np.uint8).reshape((nx, nz)).copy()
    support = np.frombuffer(support_raw, dtype=np.uint8).reshape((nx, nz)).copy()
    params = outcome["parameters"]
    model = Model2d(
        dx=float(outcome["dx"]),
        dz=float(outcome["dz"]),
        z_min=float(outcome["z_min"]),
        nx=nx,
        nz=nz,
        parameters=Parameters(
            range=float(params["range"]),
            sill=float(params["sill"]),
            nugget=float(params["nugget"]),
            anisotropy=float(params["anisotropy"]),
        ),
        fitted=bool(outcome["fitted"]),
        half_window=int(outcome["half_window"]),
        max_layer_shift=(
            None
            if outcome.get("max_layer_shift") is None
            else float(outcome["max_layer_shift"])
        ),
        soils=[str(soil) for soil in outcome["soils"]],
        cells=cells,
        agreement=agreement,
        support=support,
    )
    return model, float(outcome.get("seconds", 0.0))


def load_rust_bundle(
    path: Path, case: BenchmarkCase, *, block_size: int | None = None
) -> RustBundle:
    """Load and hash-verify `rust_kriging.zip` against `case`."""
    with zipfile.ZipFile(path, "r") as archive:
        try:
            manifest = json.loads(archive.read("manifest.json"))
        except KeyError as error:
            raise ValueError(f"{path} has no manifest.json") from error

        version = manifest.get("schema_version")
        if version != BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported rust bundle schema_version {version!r} "
                f"(expected {BUNDLE_SCHEMA_VERSION})"
            )
        if manifest.get("dataset_hash") != case.dataset_hash:
            raise ValueError(
                "Rust bundle dataset_hash does not match case.json "
                f"({manifest.get('dataset_hash')} != {case.dataset_hash})"
            )
        if block_size is not None and int(manifest.get("block_size", 1)) != block_size:
            raise ValueError(
                f"Rust bundle was exported with block_size={manifest.get('block_size')}, "
                f"cannot score with block_size={block_size}"
            )

        hashes = {str(k): str(v) for k, v in manifest.get("files_sha256", {}).items()}
        soil_colors = {
            str(soil): (int(rgb[0]), int(rgb[1]), int(rgb[2]))
            for soil, rgb in manifest.get("soil_colors", {}).items()
        }
        full_models = {
            str(name): _parse_outcome(archive, outcome, hashes)
            for name, outcome in manifest.get("full_models", {}).items()
        }
        folds: dict[int, dict[str, tuple[Model2d | Exception, float]]] = {}
        fold_errors: dict[int, str] = {}
        for fold_entry in manifest.get("folds", []):
            idx = int(fold_entry["index"])
            if fold_entry.get("error"):
                fold_errors[idx] = str(fold_entry["error"])
                continue
            folds[idx] = {
                str(name): _parse_outcome(archive, outcome, hashes)
                for name, outcome in fold_entry.get("methods", {}).items()
            }

    return RustBundle(
        path=path,
        manifest=manifest,
        soil_colors=soil_colors,
        full_models=full_models,
        folds=folds,
        fold_errors=fold_errors,
    )
