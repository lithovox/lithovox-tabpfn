"""Standalone unit and integration tests for lithovox-tabpfn."""

import hashlib
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lithovox_tabpfn import bundle, cli, metrics, model, report, sections
from lithovox_tabpfn.bundle import (
    BenchmarkCase,
    Model2d,
    Parameters,
    ProfileLayer,
    SoilProfile,
    fingerprint,
    fold_profiles,
    make_folds,
    parse_case_dict,
)
from lithovox_tabpfn.model import TabPFNOptions

ROOT = Path(__file__).resolve().parents[1]


def _case_dict(chainages: tuple[float, ...] = (20.0, 50.0, 80.0)) -> dict:
    profiles = [
        {
            "id": f"CPT{idx + 1}",
            "chainage": ch,
            "weight": 1.0,
            "layers": [
                {"top": 0.0, "bottom": -1.0, "soil": "Clay"},
                {"top": -1.0, "bottom": -5.0, "soil": "Sand"},
            ],
        }
        for idx, ch in enumerate(chainages)
    ]
    payload = {
        "schema_version": 1,
        "project_id": None,
        "line_id": 10,
        "length": 100.0,
        "grid": {"dx": 1.0, "dz": 0.1, "z_min": -5.0, "nx": 100, "nz": 50},
        "soils": ["Clay", "Sand"],
        "profiles": profiles,
        "ground": [[0.0, 0.2], [100.0, 0.2]],
        "flow": {
            "extrapolate": {"on": False, "dx": 10.0},
            "copy_to_limits": {"on": False, "left": True, "right": True},
            "snap": {"on": False, "direction": "x", "max_dx": 3.0},
            "remove_top_layer": {"on": False, "soil": None},
            "kriging": {
                "method": "indicator",
                "dx": 1.0,
                "dz": 0.1,
                "half_window": 4,
                "manual": None,
                "follow_layers": False,
                "max_layer_shift": 3.0,
            },
            "apply_surface": {"on": False, "fill": "below", "fill_soil": None},
            "fixed_top_layer": {"on": False, "thickness": 0.5, "soil": None},
            "top_layer": {"on": False},
            "cut_off": {"on": False, "start": 0.0, "end": 0.0},
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["dataset_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def _three_profiles_case() -> BenchmarkCase:
    return parse_case_dict(_case_dict())


def _synthetic_grid_model(grid: bundle.Geometry, soils: list[str]) -> Model2d:
    cells = np.zeros((grid.nx, grid.nz), dtype=np.int8)
    levels = grid.z_min + (np.arange(grid.nz) + 0.5) * grid.dz
    if len(soils) > 1:
        cells[:, levels <= -1.0] = 1
    return Model2d(
        dx=grid.dx,
        dz=grid.dz,
        z_min=grid.z_min,
        nx=grid.nx,
        nz=grid.nz,
        parameters=Parameters(),
        fitted=True,
        half_window=4,
        max_layer_shift=None,
        soils=soils,
        cells=cells,
        agreement=np.full((grid.nx, grid.nz), 200, dtype=np.uint8),
        support=np.full((grid.nx, grid.nz), 180, dtype=np.uint8),
    )


def _write_rust_bundle(path: Path, case: BenchmarkCase, *, tamper: bool = False) -> None:
    entries: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    soils = list(case.soils)

    def put_model(prefix: str, m: Model2d) -> dict:
        cells_name = f"{prefix}/cells.i8"
        ag_name = f"{prefix}/agreement.u8"
        sup_name = f"{prefix}/support.u8"
        for name, raw in (
            (cells_name, m.cells.astype(np.int8).tobytes()),
            (ag_name, m.agreement.astype(np.uint8).tobytes()),
            (sup_name, m.support.astype(np.uint8).tobytes()),
        ):
            hashes[name] = hashlib.sha256(raw).hexdigest()
            entries[name] = raw
        p = m.parameters
        return {
            "dx": m.dx,
            "dz": m.dz,
            "z_min": m.z_min,
            "nx": m.nx,
            "nz": m.nz,
            "parameters": {
                "range": p.range,
                "sill": p.sill,
                "nugget": p.nugget,
                "anisotropy": p.anisotropy,
            },
            "fitted": m.fitted,
            "half_window": m.half_window,
            "max_layer_shift": m.max_layer_shift,
            "soils": list(m.soils),
            "seconds": 0.004,
            "cells_entry": cells_name,
            "agreement_entry": ag_name,
            "support_entry": sup_name,
        }

    all_profiles = [bundle.to_soil_profile(p) for p in case.profiles]
    full_prep = bundle.prepare(case, all_profiles)
    full_model = _synthetic_grid_model(full_prep.grid, soils)
    full_models = {
        "rust_kriging": put_model("full/rust_kriging", full_model),
        "rust_kriging_follow_layers": put_model(
            "full/rust_kriging_follow_layers", full_model
        ),
    }

    fold_records = []
    for fold in make_folds(case, block_size=1):
        context, _ = fold_profiles(case, fold)
        prep = bundle.prepare(case, context)
        fold_model = _synthetic_grid_model(prep.grid, soils)
        fold_records.append(
            {
                "index": fold.index,
                "kind": fold.kind,
                "held_out": list(fold.held_out),
                "context": list(fold.context),
                "error": None,
                "methods": {
                    "rust_kriging": put_model(
                        f"folds/{fold.index:04d}/rust_kriging", fold_model
                    ),
                    "rust_kriging_follow_layers": put_model(
                        f"folds/{fold.index:04d}/rust_kriging_follow_layers", fold_model
                    ),
                },
            }
        )

    if tamper and entries:
        first_key = next(iter(entries))
        entries[first_key] = bytes([entries[first_key][0] ^ 0xFF]) + entries[first_key][1:]

    manifest = {
        "schema_version": 1,
        "dataset_hash": case.dataset_hash,
        "app_version": "0.4.3",
        "project_name": "synthetic",
        "line_id": case.line_id,
        "line_name": f"Line {case.line_id}",
        "main_line": True,
        "vertical_datum": "NAP",
        "block_size": 1,
        "not_evaluable": bundle.foldability(case),
        "soil_colors": {"Clay": [78, 143, 58], "Sand": [242, 199, 68]},
        "profile_sources": [],
        "full_models": full_models,
        "folds": fold_records,
        "files_sha256": hashes,
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        for name, raw in entries.items():
            zf.writestr(name, raw)


class FakeClassifier:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        proba = np.zeros((len(X), len(self.classes_)))
        above = X[:, 1] > -1.0
        proba[above, 0] = 1.0
        proba[~above, -1] = 1.0
        return proba


def test_standalone_repo_has_zero_lithovox_api_references():
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "lithovox-api" not in pyproject
    assert "lithovox_api" not in pyproject
    assert "httpx" not in pyproject
    for py_file in (ROOT / "src").rglob("*.py"):
        content = py_file.read_text()
        assert "lithovox_api" not in content, f"{py_file} imports lithovox_api"


def test_metrics_and_probabilities():
    truth = np.array([0, 1, 1, 0])
    perfect = metrics.score(truth, truth, 2, proba=np.eye(2)[truth])
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0
    assert perfect["kappa"] == 1.0
    assert perfect["log_loss"] == pytest.approx(0.0, abs=1e-9)

    missed = metrics.score(np.array([0, 1]), np.array([0, -1]), 2)
    assert missed["accuracy"] == 0.5
    assert missed["empty_predictions"] == 1
    err = metrics.boundary_error(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1]), 0.1)
    assert err == pytest.approx(0.1)


def test_case_validation_and_pre_kriging_flow():
    case = _three_profiles_case()
    assert fingerprint(case) == case.dataset_hash

    bad = _case_dict()
    bad["unexpected"] = 1
    with pytest.raises(ValueError, match="Unexpected fields"):
        parse_case_dict(bad)

    flow_dict = _case_dict()
    flow_dict["flow"]["copy_to_limits"]["on"] = True
    flow_dict["flow"]["snap"]["on"] = True
    flow_dict["flow"]["snap"]["direction"] = "z"
    flow_case = parse_case_dict(flow_dict)
    profiles = [
        SoilProfile(20.0, 1.0, (ProfileLayer(0.0, -1.0, "Clay"), ProfileLayer(-1.0, -5.0, "Sand")))
    ]
    prepared_profiles = bundle.prepare_flow(
        flow_case.flow, profiles, flow_case.length, flow_case.ground
    )
    assert len(prepared_profiles) == 3
    assert prepared_profiles[0].chainage == 0.0
    assert prepared_profiles[-1].chainage == 100.0
    assert prepared_profiles[0].layers[0].top == pytest.approx(0.2)


def test_bundle_verification_and_report(tmp_path, monkeypatch):
    case = _three_profiles_case()
    zip_path = tmp_path / "rust_kriging.zip"
    _write_rust_bundle(zip_path, case)
    loaded = bundle.load_rust_bundle(zip_path, case, block_size=1)

    with pytest.raises(ValueError, match="block_size"):
        bundle.load_rust_bundle(zip_path, case, block_size=2)

    tampered = tmp_path / "tampered.zip"
    _write_rust_bundle(tampered, case, tamper=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bundle.load_rust_bundle(tampered, case, block_size=1)

    monkeypatch.setattr(model, "_classifier", lambda options, device: FakeClassifier())
    res = report.run(case, loaded, TabPFNOptions(device="cpu", window_columns=50))
    assert res["not_evaluable"] is None
    assert len(res["folds"]) == 3
    assert res["summary"]["methods"]["tabpfn"]["accuracy"]["mean"] == 1.0
    assert res["summary"]["methods"]["rust_kriging"]["accuracy"]["mean"] == 1.0
    assert "tabpfn_minus_rust_kriging" in res["summary"]["paired"]


def test_cuda_preflight_fails_fast(tmp_path, monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        version=types.SimpleNamespace(cuda=None),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        model.check_device("cuda")

    case_dict = _case_dict()
    case = parse_case_dict(case_dict)
    (tmp_path / "case.json").write_text(json.dumps(case_dict))
    _write_rust_bundle(tmp_path / "rust_kriging.zip", case)
    monkeypatch.setenv("TABPFN_NONCOMMERCIAL_ACK", "1")
    code = cli.main([str(tmp_path), "--device", "cuda", "-o", str(tmp_path / "out.json")])
    assert code == 1
    assert not (tmp_path / "out.json").exists()


def test_cli_single_and_multiline_batch_with_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "_classifier", lambda options, device: FakeClassifier())
    monkeypatch.setenv("TABPFN_NONCOMMERCIAL_ACK", "1")

    export_root = tmp_path / "exports"
    for line_id, chainages in ((1, (15.0, 45.0, 85.0)), (3, (30.0,))):
        line_dir = export_root / f"line_{line_id}"
        line_dir.mkdir(parents=True)
        raw = _case_dict(chainages)
        raw["line_id"] = line_id
        canonical = json.dumps(
            {k: v for k, v in raw.items() if k != "dataset_hash"},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        raw["dataset_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
        case = parse_case_dict(raw)
        (line_dir / "case.json").write_text(json.dumps(raw))
        _write_rust_bundle(line_dir / "rust_kriging.zip", case)

    # Single-line run
    single_out = tmp_path / "single" / "evaluation.json"
    args = [str(export_root / "line_1"), "--device", "cpu", "--sections", "-o", str(single_out)]
    assert cli.main(args) == 0
    assert single_out.is_file()
    png = single_out.parent / "sections.png"
    assert png.is_file()
    with Image.open(png) as img:
        assert img.width >= 720
        assert img.height >= 500
    assert (single_out.parent / "sections.npz").is_file()
    sec_info = sections.save_full_sections(
        bundle.load_case(export_root / "line_1" / "case.json"),
        bundle.load_rust_bundle(
            export_root / "line_1" / "rust_kriging.zip",
            bundle.load_case(export_root / "line_1" / "case.json"),
        ),
        TabPFNOptions(device="cpu"),
        tmp_path / "direct_sec",
    )
    assert sec_info["agreement_vs_rust_kriging"] == pytest.approx(1.0)

    # Multi-line batch run (--all-lines directory)
    batch_out = tmp_path / "batch_outputs"
    assert cli.main([str(export_root), "--device", "cpu", "--sections", "-o", str(batch_out)]) == 0
    summary = json.loads((batch_out / "summary.json").read_text())
    assert len(summary["lines"]) == 2
    assert summary["lines"][0]["line_id"] == 1
    assert summary["lines"][0]["not_evaluable"] is None
    assert summary["lines"][1]["line_id"] == 3
    assert summary["lines"][1]["not_evaluable"] is not None
