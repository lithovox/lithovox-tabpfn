# lithovox-tabpfn

Standalone comparison tool evaluating **`TabPFNClassifier`** against **`lithovox-app`'s Rust 2D
indicator kriging** (`follow_layers=False` and `follow_layers=True`) on exported `.gpkg` project
lines.

This repository is completely standalone: it depends only on `numpy`, `pillow`, `scikit-learn`,
`torch`, and `tabpfn`. No Rust toolchain or `.gpkg` files are needed on the CUDA machine once
bundles have been exported from `lithovox-app`.

Read [`upstream/UPSTREAM.md`](upstream/UPSTREAM.md) first: TabPFN-3 weights and outputs are
governed by Prior Labs' **Non-Commercial License v1.0**. Every run requires
`TABPFN_NONCOMMERCIAL_ACK=1`.

---

## 1. Export bundles from `lithovox-app` (no GPU needed)

From `../lithovox-app`, list or export lines from any saved `.gpkg` project:

```sh
# List reference lines and profile counts
cargo run --release --manifest-path lithovox-app/Cargo.toml \
  -p lithovox-project --example export_tabpfn -- \
  path/to/project.gpkg --list-lines

# Export a single line (by id, name, or 'main')
cargo run --release --manifest-path lithovox-app/Cargo.toml \
  -p lithovox-project --example export_tabpfn -- \
  path/to/project.gpkg --line main --output exports/my-line

# Or export all lines with soil profiles into exports/my-project/line_<id>/
cargo run --release --manifest-path lithovox-app/Cargo.toml \
  -p lithovox-project --example export_tabpfn -- \
  path/to/project.gpkg --all-lines --output exports/my-project
```

Each exported line folder contains `case.json` and `rust_kriging.zip` (typically 100–750 KB),
holding the profiles, ground, flow settings, soil RGB palette, and precomputed Rust `Model2d`
arrays across all folds and the full line.

---

## 2. Set up on the CUDA laptop

Copy this `lithovox-tabpfn` folder and your `exports/` directory onto the CUDA laptop, then run:

```sh
cd lithovox-tabpfn
uv sync
```

- **Linux x86_64 (NVIDIA GPU)**: PyPI's `torch>=2.11.0` wheel includes CUDA; verify with:
  ```sh
  uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```
- **Windows x86_64 (NVIDIA GPU)**: PyPI's default `torch` wheel is CPU-only; install a CUDA build
  into `.venv`:
  ```sh
  uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu128
  ```

When `--device cuda` is requested, `lithovox-tabpfn` checks `torch.cuda.is_available()` upfront
and exits immediately with setup guidance if CUDA is unavailable.

---

## 3. Run the comparison

```sh
export TABPFN_NONCOMMERCIAL_ACK=1

# Single exported line: leave-one-profile-out CV + full 2D cross-section PNG/NPZ
uv run lithovox-tabpfn exports/my-line \
  --device cuda \
  --sections \
  --output outputs/my-line/evaluation.json

# Or evaluate an entire --all-lines project export in one command
uv run lithovox-tabpfn exports/my-project \
  --device cuda \
  --sections \
  --output outputs/my-project
```

### Generated outputs

- `evaluation.json`:
  - Per-fold and aggregated voxel `accuracy`, `balanced_accuracy`, `macro_f1`, `kappa`, `log_loss`,
    `brier`, `ece`, `boundary_error` (m), per-class precision/recall/F1, and confusion matrices for
    `tabpfn`, `rust_kriging` (`follow_layers=False`), and `rust_kriging_follow_layers`
    (`follow_layers=True`).
  - Paired differences and 95% bootstrap confidence intervals (`tabpfn_minus_rust_kriging`,
    `tabpfn_minus_rust_kriging_follow_layers`).
  - Hardware & software provenance (`cuda_device_name`, `cuda_capability`, `torch_cuda_version`,
    `cuda_max_memory_mb`, `app_version`, `dataset_hash`).
- `sections.png` & `sections.npz` (with `--sections`):
  - Multi-panel 2D cross-section plot and raw `(nx, nz)` arrays comparing observed profiles,
    `lithovox-app` Rust 2D kriging (`follow_layers=False` and `True`), `TabPFNClassifier`, and a
    voxel agreement map rendered in LithoVox's soil colours.
- `summary.json` (in multi-line batch mode): combined summary across all exported lines.

---

## Options

| Option | Meaning |
| --- | --- |
| `<bundle>` / `--case <path>` | Line bundle folder, `case.json`, or `--all-lines` parent directory |
| `--device auto\|cpu\|cuda` | Execution device (`cuda` fails fast if CUDA is missing) |
| `--sections` | Write `sections.png` and `sections.npz` beside `evaluation.json` |
| `--output <path>` / `-o` | Output JSON file (single line) or directory (multi-line) |
| `--estimators 8` | Number of TabPFN ensemble estimators |
| `--max-context 6000` | Maximum context points sampled per window |
| `--window-profiles 6` | Nearest context profiles per window (matches upstream's 6-CPT setup) |
| `--window-columns 512` | Columns predicted per window along the line |
| `--block-size 1` | `1`: leave-one-profile-out; `>= 2`: adjacent-profile spatial blocks |
| `--seed 0` | Deterministic random seed |
| `--limit <N>` | Run only the first `N` folds for a quick smoke check |

## Development checks

```sh
uv run pytest -v
uv run ruff check src tests
```
