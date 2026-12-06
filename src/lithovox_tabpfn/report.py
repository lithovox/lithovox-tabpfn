"""Leave-one-profile-out and block fold evaluation comparing TabPFN with lithovox-app."""

from dataclasses import asdict
from datetime import UTC, datetime

import numpy as np

from . import bundle, metrics, model
from .bundle import BenchmarkCase, Model2d, RustBundle, fold_profiles, foldability, make_folds
from .model import TabPFNOptions

UPSTREAM_REPO = "https://github.com/tigtie09/tabpfn-for-subsurface-schematisation"
UPSTREAM_COMMIT = "244ebe3ecd55b2a5010a20770c38d741f9ad276e"

BASELINES = ("rust_kriging", "rust_kriging_follow_layers")
REPORT_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "kappa",
    "log_loss",
    "brier",
    "ece",
    "boundary_error",
)
PAIRED_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "kappa",
    "boundary_error",
)


def _boundary_errors(truth: np.ndarray, predicted: np.ndarray, dz: float) -> list[float | None]:
    errors: list[float | None] = []
    for column in range(truth.shape[0]):
        if np.any(truth[column] >= 0):
            errors.append(metrics.boundary_error(truth[column], predicted[column], dz))
    return errors


def _same_grid(prepared: bundle.Prepared, candidate: Model2d) -> bool:
    grid = prepared.grid
    return (grid.dx, grid.dz, grid.z_min, grid.nx, grid.nz) == (
        candidate.dx,
        candidate.dz,
        candidate.z_min,
        candidate.nx,
        candidate.nz,
    )


def _fold_result(
    case: BenchmarkCase, fold, truth: np.ndarray, answers: dict, prepared: bundle.Prepared
) -> dict:
    mask = truth >= 0
    y_true = truth[mask]
    methods: dict[str, dict] = {}
    for name, (answer, seconds) in answers.items():
        if isinstance(answer, Exception):
            methods[name] = {"error": f"{type(answer).__name__}: {answer}"}
            continue
        if name == "tabpfn":
            predicted = bundle.predicted_codes(case, answer.model)
            proba = answer.proba
            dz = answer.model.dz
        else:
            predicted = bundle.predicted_codes(case, answer)
            proba = None
            dz = answer.dz
        y_pred = predicted[mask]
        scored = metrics.score(
            y_true,
            y_pred,
            len(case.soils),
            proba=proba,
            boundary_errors=_boundary_errors(truth, predicted, dz),
        )
        scored["seconds"] = seconds
        if name == "tabpfn":
            scored.update(
                {
                    "context_rows": answer.context_rows,
                    "windows": answer.windows,
                    "device": answer.device,
                    "cuda_max_memory_mb": answer.cuda_max_memory_mb,
                }
            )
        methods[name] = scored
    grid = prepared.grid
    return {
        "index": fold.index,
        "kind": fold.kind,
        "held_out": list(fold.held_out),
        "context": list(fold.context),
        "n": int(mask.sum()),
        "grid": {
            "dx": grid.dx,
            "dz": grid.dz,
            "z_min": grid.z_min,
            "nx": grid.nx,
            "nz": grid.nz,
        },
        "methods": methods,
    }


def _aggregate(folds: list[dict], method: str) -> dict:
    result: dict[str, dict] = {}
    for metric in REPORT_METRICS:
        values = [
            fold["methods"].get(method, {}).get(metric)
            for fold in folds
            if "error" not in fold["methods"].get(method, {})
        ]
        result[metric] = metrics.mean_std(values)
    seconds = [
        fold["methods"].get(method, {}).get("seconds")
        for fold in folds
        if "error" not in fold["methods"].get(method, {})
    ]
    result["seconds"] = metrics.mean_std(seconds)
    if method == "tabpfn":
        mem = [
            fold["methods"].get(method, {}).get("cuda_max_memory_mb")
            for fold in folds
            if "error" not in fold["methods"].get(method, {})
        ]
        if any(v is not None for v in mem):
            result["cuda_max_memory_mb"] = metrics.mean_std(mem)
    return result


def _paired(folds: list[dict], method: str, other: str, metric: str) -> dict:
    deltas = [
        fold["methods"][method][metric] - fold["methods"][other][metric]
        for fold in folds
        if metric in fold["methods"].get(method, {})
        and metric in fold["methods"].get(other, {})
        and fold["methods"][method][metric] is not None
        and fold["methods"][other][metric] is not None
    ]
    summary = metrics.mean_std(deltas)
    summary["ci95"] = metrics.bootstrap_interval(deltas)
    summary["better"] = "lower" if metric == "boundary_error" else "higher"
    return summary


def _summary(folds: list[dict]) -> dict:
    all_methods = ("tabpfn", *BASELINES)
    methods = {method: _aggregate(folds, method) for method in all_methods}
    paired = {
        f"tabpfn_minus_{other}": {
            metric: _paired(folds, "tabpfn", other, metric) for metric in PAIRED_METRICS
        }
        for other in BASELINES
    }
    return {"methods": methods, "paired": paired}


def _rust_fold_answer(
    rust_bundle: RustBundle, fold_index: int, name: str, prepared: bundle.Prepared
) -> tuple[Model2d | Exception, float]:
    if fold_index in rust_bundle.fold_errors:
        return RuntimeError(rust_bundle.fold_errors[fold_index]), 0.0
    fold_methods = rust_bundle.folds.get(fold_index)
    if fold_methods is None or name not in fold_methods:
        return KeyError(f"Fold {fold_index} is missing {name} in rust_kriging.zip"), 0.0
    answer, seconds = fold_methods[name]
    if isinstance(answer, Model2d) and not _same_grid(prepared, answer):
        return RuntimeError(f"{name} grid in rust_kriging.zip differs from fold context grid"), 0.0
    return answer, seconds


def run(
    case: BenchmarkCase,
    rust_bundle: RustBundle,
    options: TabPFNOptions,
    *,
    limit: int = 0,
) -> dict:
    """Compare TabPFN against `lithovox-app`'s precomputed Rust 2D kriging folds."""
    model.check_device(options.device)

    settings = asdict(options)
    settings["limit"] = limit
    settings["pre_kriging"] = "applied"
    settings["post_kriging"] = "excluded"
    manifest = rust_bundle.manifest
    out = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_hash": case.dataset_hash,
        "project_id": case.project_id,
        "line_id": case.line_id,
        "upstream": {"repo": UPSTREAM_REPO, "commit": UPSTREAM_COMMIT},
        "provenance": {**model.versions(), "model_name": "TabPFN classifier"},
        "rust_bundle": {
            "app_version": manifest.get("app_version"),
            "project_name": manifest.get("project_name"),
            "line_id": manifest.get("line_id"),
            "line_name": manifest.get("line_name"),
            "main_line": manifest.get("main_line"),
            "vertical_datum": manifest.get("vertical_datum"),
        },
        "settings": settings,
        "not_evaluable": foldability(case),
        "folds": [],
        "summary": {"methods": {}, "paired": {}},
    }
    if out["not_evaluable"] is not None:
        return out
    folds = make_folds(case, block_size=options.block_size)
    if limit > 0:
        folds = folds[:limit]
    if not folds:
        out["not_evaluable"] = "No fold could be made from the case"
        return out
    for fold in folds:
        context, held_out = fold_profiles(case, fold)
        try:
            prepared = bundle.prepare(case, context)
        except Exception as error:
            out["folds"].append(
                {
                    "index": fold.index,
                    "kind": fold.kind,
                    "held_out": list(fold.held_out),
                    "context": list(fold.context),
                    "error": f"{type(error).__name__}: {error}",
                    "methods": {},
                }
            )
            continue
        truth = bundle.truth_codes(case, prepared.grid, held_out)
        if not np.any(truth >= 0):
            out["folds"].append(
                {
                    "index": fold.index,
                    "kind": fold.kind,
                    "held_out": list(fold.held_out),
                    "context": list(fold.context),
                    "not_evaluable": "The held-out profile has no voxels on the context grid",
                    "methods": {},
                }
            )
            continue
        answers: dict[str, tuple] = {}
        for name in BASELINES:
            answers[name] = _rust_fold_answer(rust_bundle, fold.index, name, prepared)
        try:
            predicted_tabpfn = model.predict(case, prepared, truth, options)
            if not _same_grid(prepared, predicted_tabpfn.model):
                raise RuntimeError("TabPFN changed the fold's grid")
            answers["tabpfn"] = (predicted_tabpfn, predicted_tabpfn.seconds)
        except Exception as error:
            answers["tabpfn"] = (error, 0.0)
        out["folds"].append(_fold_result(case, fold, truth, answers, prepared))
    out["summary"] = _summary(out["folds"])
    return out
