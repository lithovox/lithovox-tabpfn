"""Categorical TabPFN predictor: `(chainage, level)` to soil class probabilities per voxel."""

import importlib.metadata
import time
from dataclasses import dataclass

import numpy as np

from .bundle import (
    SET,
    BenchmarkCase,
    Geometry,
    Model2d,
    Parameters,
    Prepared,
    SoilProfile,
    confidence_byte,
)


@dataclass(frozen=True)
class TabPFNOptions:
    device: str = "auto"
    estimators: int = 8
    max_context: int = 6000
    window_profiles: int = 6
    window_columns: int = 512
    seed: int = 0
    support_range: float | None = None
    block_size: int = 1


@dataclass(frozen=True)
class TabPFNResult:
    model: Model2d
    # One row per truth voxel, in `truth[truth >= 0]` row-major order.
    proba: np.ndarray
    seconds: float
    context_rows: int
    windows: int
    device: str
    cuda_max_memory_mb: float | None = None


def versions() -> dict[str, str | bool | None]:
    """Installed package versions and GPU details, without importing heavy TabPFN modules."""
    found: dict[str, str | bool | None] = {}
    for name in ("tabpfn", "torch", "numpy", "scikit-learn", "pillow"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        found["cuda_available"] = cuda_ok
        found["torch_cuda_version"] = getattr(torch.version, "cuda", None)
        if cuda_ok:
            found["cuda_device_name"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            found["cuda_capability"] = f"{major}.{minor}"
        else:
            found["cuda_device_name"] = None
            found["cuda_capability"] = None
    except ImportError:
        found["cuda_available"] = False
        found["torch_cuda_version"] = None
        found["cuda_device_name"] = None
        found["cuda_capability"] = None
    return found


def check_device(device: str) -> str:
    """Resolve `device` and fail upfront if `--device cuda` was requested without CUDA."""
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        try:
            import torch
        except ImportError as error:
            raise RuntimeError(
                "CUDA requested (--device cuda), but PyTorch is not installed."
            ) from error
        if not torch.cuda.is_available():
            cuda_ver = getattr(torch.version, "cuda", None)
            hint = (
                "PyTorch was installed without CUDA support (CPU-only wheel). "
                "Install a CUDA wheel, e.g. `uv pip install --reinstall torch "
                "--index-url https://download.pytorch.org/whl/cu128`."
                if cuda_ver is None
                else "Check NVIDIA drivers (`nvidia-smi`) on this machine."
            )
            raise RuntimeError(
                f"CUDA requested (--device cuda), but torch.cuda.is_available() is False. {hint}"
            )
        return "cuda"
    if device == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    raise ValueError(f"Unsupported device {device!r}")


def _soil_at(profile: SoilProfile, level: float) -> str | None:
    for layer in profile.layers:
        if layer.bottom <= level <= layer.top:
            return layer.soil
    return None


def _context_rows(
    case: BenchmarkCase, profiles: list[SoilProfile], grid: Geometry, max_context: int
) -> list[tuple[float, float, int]]:
    if max_context < 2:
        raise ValueError("The context cap must be at least two rows")
    index = {soil: i for i, soil in enumerate(case.soils)}
    points: list[tuple[float, float, int]] = []
    for profile in profiles:
        for row in range(grid.nz):
            level = grid.z_min + (row + 0.5) * grid.dz
            soil = _soil_at(profile, level)
            if soil is not None:
                points.append((profile.chainage, level, index[soil]))
    points.sort(key=lambda point: (point[0], point[1]))
    if not points:
        raise ValueError("The fold's context profiles have no soil to sample")
    if len(points) > max_context:
        chosen = np.linspace(0, len(points) - 1, max_context).round().astype(int)
        points = [points[i] for i in chosen]
    return points


def _constant_proba(codes: np.ndarray, soils: int) -> np.ndarray:
    proba = np.zeros((len(codes), soils), dtype=float)
    proba[np.arange(len(codes)), codes] = 1.0
    return proba


def _classifier(options: TabPFNOptions, device: str):
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(
        n_estimators=options.estimators,
        device=device,
        random_state=options.seed,
        ignore_pretraining_limits=True,
    )


def predict(
    case: BenchmarkCase, prepared: Prepared, truth: np.ndarray, options: TabPFNOptions
) -> TabPFNResult:
    """Predict the target voxels (`truth >= 0`) from `prepared.profiles`."""
    device = check_device(options.device)
    torch_mod = None
    if device == "cuda":
        import torch as torch_mod

        torch_mod.cuda.reset_peak_memory_stats()
        torch_mod.cuda.synchronize()
    started = time.perf_counter()
    if options.window_columns < 1:
        raise ValueError("The window must be at least one column")
    if options.window_profiles < 1:
        raise ValueError("A window needs at least one context profile")
    grid = prepared.grid
    soils = len(case.soils)
    truth_flat = truth.ravel()
    truth_indices = np.flatnonzero(truth_flat >= 0)
    if len(truth_indices) == 0:
        raise ValueError("The fold has no target voxels")
    proba = np.zeros((len(truth_indices), soils), dtype=float)
    cells = np.full((grid.nx, grid.nz), -1, dtype=np.int8)
    agreement = np.full((grid.nx, grid.nz), SET, dtype=np.uint8)
    support = np.full((grid.nx, grid.nz), SET, dtype=np.uint8)
    context_rows = 0
    windows = 0
    classifier = None
    for start in range(0, grid.nx, options.window_columns):
        stop = min(start + options.window_columns, grid.nx)
        window_truth = truth[start:stop]
        if not np.any(window_truth >= 0):
            continue
        centre = (start + stop) * 0.5 * grid.dx
        selected = sorted(
            prepared.profiles, key=lambda profile: abs(profile.chainage - centre)
        )[: options.window_profiles]
        selected.sort(key=lambda profile: profile.chainage)
        points = _context_rows(case, selected, grid, options.max_context)
        context_rows += len(points)
        X_context = np.array([[x, z] for x, z, _ in points], dtype=np.float32)
        y_context = np.array([code for _, _, code in points], dtype=int)

        chainage_columns, level_rows = np.nonzero(window_truth >= 0)
        global_columns = chainage_columns + start
        flat = global_columns * grid.nz + level_rows
        positions = np.searchsorted(truth_indices, flat)
        if not np.array_equal(truth_indices[positions], flat):
            raise RuntimeError("A target voxel lies outside the fold's grid")
        X_query = np.column_stack(
            (
                (global_columns + 0.5) * grid.dx,
                grid.z_min + (level_rows + 0.5) * grid.dz,
            )
        ).astype(np.float32)

        unique = np.unique(y_context)
        if len(unique) == 1:
            window_proba = _constant_proba(np.full(len(level_rows), int(unique[0])), soils)
        else:
            if classifier is None:
                classifier = _classifier(options, device)
            classifier.fit(X_context, y_context)
            classes = np.asarray(classifier.classes_, dtype=int)
            window_proba = np.zeros((len(level_rows), soils), dtype=float)
            window_proba[:, classes] = classifier.predict_proba(X_query)
        codes = window_proba.argmax(axis=1).astype(int)
        proba[positions] = window_proba
        cells[global_columns, level_rows] = codes
        if window_proba.shape[1] > 1:
            highest = np.sort(window_proba, axis=1)[:, -2:]
            gap = highest[:, 1] - highest[:, 0]
        else:
            gap = np.ones(len(level_rows))
        agreement[global_columns, level_rows] = confidence_byte(gap)
        chainages = np.array([profile.chainage for profile in selected], dtype=float)
        nearest = np.min(np.abs(X_query[:, 0:1] - chainages[None, :]), axis=1)
        span = options.support_range or max(float(np.ptp(chainages)), 1.0)
        support[global_columns, level_rows] = confidence_byte(
            np.clip(1.0 - nearest / span, 0.0, 1.0)
        )
        windows += 1

    if np.any(proba.sum(axis=1) <= 0.0):
        raise RuntimeError("Some target voxels were not predicted")
    cuda_mem_mb = None
    if torch_mod is not None:
        torch_mod.cuda.synchronize()
        cuda_mem_mb = round(torch_mod.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    elapsed = time.perf_counter() - started
    settings = case.flow.kriging.settings()
    built = Model2d(
        dx=grid.dx,
        dz=grid.dz,
        z_min=grid.z_min,
        nx=grid.nx,
        nz=grid.nz,
        parameters=settings.manual or Parameters(),
        fitted=settings.manual is None,
        half_window=settings.half_window,
        max_layer_shift=None,
        soils=list(case.soils),
        cells=cells,
        agreement=agreement,
        support=support,
    )
    return TabPFNResult(
        model=built,
        proba=proba,
        seconds=elapsed,
        context_rows=context_rows,
        windows=windows,
        device=device,
        cuda_max_memory_mb=cuda_mem_mb,
    )
