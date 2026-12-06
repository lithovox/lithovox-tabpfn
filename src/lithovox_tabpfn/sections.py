"""Full-line 2D cross-section comparison between lithovox-app Rust kriging and TabPFN."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import bundle, model
from .bundle import BenchmarkCase, Model2d, RustBundle, to_soil_profile
from .model import TabPFNOptions

FALLBACK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0x4E, 0x8F, 0x3A),
    (0xF2, 0xC7, 0x44),
    (0x8B, 0x5A, 0x2B),
    (0x9B, 0xC2, 0x7A),
    (0xE6, 0xD6, 0x8A),
    (0x5E, 0x9E, 0x6E),
    (0xE3, 0x9B, 0x2D),
    (0x7A, 0x8F, 0x3A),
    (0xC0, 0x39, 0x2B),
    (0x5B, 0x84, 0xB1),
)
BG_RGB = (248, 249, 251)
EMPTY_RGB = (232, 235, 240)
BORDER_RGB = (196, 202, 212)
TEXT_RGB = (30, 35, 45)
AGREE_RGB = (102, 194, 98)
DIFFER_RGB = (198, 57, 43)


def _palette_for(
    soils: tuple[str, ...], rust_bundle: RustBundle
) -> dict[str, tuple[int, int, int]]:
    colors: dict[str, tuple[int, int, int]] = {}
    for idx, soil in enumerate(soils):
        colors[soil] = rust_bundle.soil_colors.get(
            soil, FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)]
        )
    return colors


def _codes_to_rgb(
    codes: np.ndarray, soils: tuple[str, ...], colors: dict[str, tuple[int, int, int]]
) -> np.ndarray:
    nx, nz = codes.shape
    canvas = np.empty((nx, nz, 3), dtype=np.uint8)
    canvas[:] = EMPTY_RGB
    for idx, soil in enumerate(soils):
        canvas[codes == idx] = colors[soil]
    return np.swapaxes(canvas, 0, 1)[::-1, :, :]


def _profiles_canvas(
    case: BenchmarkCase,
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    z_min: float,
    colors: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    codes = np.full((nx, nz), -1, dtype=np.int8)
    index = {soil: idx for idx, soil in enumerate(case.soils)}
    half_width = max(1, min(4, nx // 150))
    for profile in case.profiles:
        col = int(math.floor(profile.chainage / dx))
        if not 0 <= col < nx:
            continue
        c0 = max(0, col - half_width)
        c1 = min(nx, col + half_width + 1)
        for layer in profile.layers:
            soil_idx = index.get(layer.soil)
            if soil_idx is None:
                continue
            first = max(math.ceil((layer.bottom - z_min) / dz - 0.5), 0)
            last = math.floor((layer.top - z_min) / dz - 0.5)
            if last < first or last < 0 or first >= nz:
                continue
            codes[c0:c1, first : min(last + 1, nz)] = soil_idx
    return _codes_to_rgb(codes, case.soils, colors)


def _diff_canvas(primary: np.ndarray, tabpfn_codes: np.ndarray) -> tuple[np.ndarray, float]:
    nx, nz = primary.shape
    canvas = np.empty((nx, nz, 3), dtype=np.uint8)
    canvas[:] = EMPTY_RGB
    both = (primary >= 0) & (tabpfn_codes >= 0)
    same = both & (primary == tabpfn_codes)
    diff = ((primary >= 0) | (tabpfn_codes >= 0)) & ~same
    canvas[same] = AGREE_RGB
    canvas[diff] = DIFFER_RGB
    agreement_fraction = float(same.sum() / both.sum()) if np.any(both) else 0.0
    return np.swapaxes(canvas, 0, 1)[::-1, :, :], agreement_fraction


def _require_full_models(rust_bundle: RustBundle) -> tuple[Model2d, Model2d]:
    plain_pair = rust_bundle.full_models.get("rust_kriging")
    follow_pair = rust_bundle.full_models.get("rust_kriging_follow_layers")
    if plain_pair is None or follow_pair is None:
        raise ValueError("rust_kriging.zip has no full_models entries")
    if isinstance(plain_pair[0], Exception):
        raise RuntimeError(f"Full rust_kriging failed during export: {plain_pair[0]}")
    if isinstance(follow_pair[0], Exception):
        raise RuntimeError(
            f"Full rust_kriging_follow_layers failed during export: {follow_pair[0]}"
        )
    return plain_pair[0], follow_pair[0]


def save_full_sections(
    case: BenchmarkCase,
    rust_bundle: RustBundle,
    options: TabPFNOptions,
    output_dir: Path,
) -> dict:
    """Predict full-line TabPFN on the kriging footprint and save `sections.npz` + `.png`."""
    all_profiles = [to_soil_profile(profile) for profile in case.profiles]
    prepared = bundle.prepare(case, all_profiles)
    plain_model, follow_model = _require_full_models(rust_bundle)

    wanted = np.where(plain_model.cells >= 0, 0, -1).astype(np.int8)
    if not np.any(wanted >= 0):
        raise ValueError("Full-line kriging footprint has no non-empty voxels")
    tabpfn_result = model.predict(case, prepared, wanted, options)

    plain_codes = bundle.predicted_codes(case, plain_model)
    follow_codes = bundle.predicted_codes(case, follow_model)
    tabpfn_codes = bundle.predicted_codes(case, tabpfn_result.model)

    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "sections.npz"
    np.savez_compressed(
        npz_path,
        dx=plain_model.dx,
        dz=plain_model.dz,
        z_min=plain_model.z_min,
        nx=plain_model.nx,
        nz=plain_model.nz,
        soils=np.asarray(case.soils, dtype=str),
        rust_kriging_cells=plain_codes,
        rust_kriging_agreement=plain_model.agreement,
        rust_kriging_support=plain_model.support,
        rust_kriging_follow_cells=follow_codes,
        rust_kriging_follow_agreement=follow_model.agreement,
        rust_kriging_follow_support=follow_model.support,
        tabpfn_cells=tabpfn_codes,
        tabpfn_agreement=tabpfn_result.model.agreement,
        tabpfn_support=tabpfn_result.model.support,
    )

    colors = _palette_for(case.soils, rust_bundle)
    diff_img, agreement_plain = _diff_canvas(plain_codes, tabpfn_codes)
    _, agreement_follow = _diff_canvas(follow_codes, tabpfn_codes)
    line_name = rust_bundle.manifest.get("line_name") or f"line {case.line_id}"

    panels = [
        (
            f"{line_name} — observed ({len(case.profiles)} profiles, L={case.length:.1f} m)",
            _profiles_canvas(
                case,
                plain_model.nx,
                plain_model.nz,
                plain_model.dx,
                plain_model.dz,
                plain_model.z_min,
                colors,
            ),
        ),
        (
            "lithovox-app Rust 2D kriging (follow_layers=False)",
            _codes_to_rgb(plain_codes, case.soils, colors),
        ),
        (
            "lithovox-app Rust 2D kriging (follow_layers=True)",
            _codes_to_rgb(follow_codes, case.soils, colors),
        ),
        (
            f"TabPFNClassifier ({tabpfn_result.device}, {tabpfn_result.seconds:.2f}s)",
            _codes_to_rgb(tabpfn_codes, case.soils, colors),
        ),
        (
            f"Voxel agreement vs Rust kriging (plain: {agreement_plain * 100:.1f}%, "
            f"follow: {agreement_follow * 100:.1f}%)",
            diff_img,
        ),
    ]

    png_path = output_dir / "sections.png"
    _render_panels_png(
        png_path,
        panels,
        case.soils,
        colors,
        z_min=plain_model.z_min,
        z_max=plain_model.z_min + plain_model.nz * plain_model.dz,
        length=case.length,
    )
    return {
        "npz": str(npz_path),
        "png": str(png_path),
        "nx": plain_model.nx,
        "nz": plain_model.nz,
        "tabpfn_seconds": tabpfn_result.seconds,
        "agreement_vs_rust_kriging": agreement_plain,
        "agreement_vs_rust_kriging_follow_layers": agreement_follow,
    }


def _render_panels_png(
    path: Path,
    panels: list[tuple[str, np.ndarray]],
    soils: tuple[str, ...],
    colors: dict[str, tuple[int, int, int]],
    *,
    z_min: float,
    z_max: float,
    length: float,
) -> None:
    raw_h, raw_w, _ = panels[0][1].shape
    plot_w = min(max(raw_w * 2, 720), 1400)
    plot_h = min(max(raw_h * 2, 130), 220)
    margin_left = 72
    margin_right = 24
    header_h = 24
    gap_y = 18
    legend_rows = max(1, math.ceil((len(soils) + 2) / 3))
    legend_h = 28 + legend_rows * 22

    total_w = margin_left + plot_w + margin_right
    total_h = 20 + len(panels) * (header_h + plot_h + gap_y) + legend_h
    image = Image.new("RGB", (total_w, total_h), BG_RGB)
    draw = ImageDraw.Draw(image)

    y = 14
    for title, rgb_array in panels:
        draw.text((margin_left, y), title, fill=TEXT_RGB)
        y += header_h
        panel_img = Image.fromarray(rgb_array, mode="RGB").resize(
            (plot_w, plot_h), resample=Image.Resampling.NEAREST
        )
        image.paste(panel_img, (margin_left, y))
        draw.rectangle(
            [margin_left - 1, y - 1, margin_left + plot_w, y + plot_h],
            outline=BORDER_RGB,
            width=1,
        )
        draw.text((8, y), f"{z_max:+.1f}m", fill=TEXT_RGB)
        draw.text((8, y + plot_h - 12), f"{z_min:+.1f}m", fill=TEXT_RGB)
        y += plot_h + 2
        draw.text((margin_left, y), "0 m", fill=TEXT_RGB)
        end_label = f"{length:.0f} m"
        draw.text((margin_left + plot_w - len(end_label) * 6, y), end_label, fill=TEXT_RGB)
        y += gap_y - 2

    legend_items: list[tuple[str, tuple[int, int, int]]] = [
        (soil, colors[soil]) for soil in soils
    ] + [
        ("Agree (diff panel)", AGREE_RGB),
        ("Differ (diff panel)", DIFFER_RGB),
    ]
    col_w = plot_w // 3
    for idx, (label, rgb) in enumerate(legend_items):
        row = idx // 3
        col = idx % 3
        lx = margin_left + col * col_w
        ly = y + 8 + row * 22
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=rgb, outline=BORDER_RGB)
        clipped = label if len(label) <= 36 else f"{label[:33]}..."
        draw.text((lx + 20, ly + 1), clipped, fill=TEXT_RGB)

    image.save(path, format="PNG")
