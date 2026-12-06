"""Standalone CLI comparing lithovox-app 2D kriging bundles against TabPFN."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import bundle, model, report, sections
from .model import TabPFNOptions


def _resolve_targets(
    target: Path, explicit_zip: Path | None
) -> list[tuple[Path, Path]]:
    """Resolve `target` to one or more `(case_json, rust_kriging_zip)` pairs."""
    if target.is_file():
        zip_path = explicit_zip or bundle.discover_bundle(target)
        if zip_path is None:
            raise ValueError(
                f"No {bundle.BUNDLE_FILENAME} found beside {target}; "
                "export from lithovox-app without --case-only or pass --rust-bundle"
            )
        return [(target, zip_path)]

    if not target.is_dir():
        raise ValueError(f"Input path does not exist: {target}")

    direct_case = target / "case.json"
    if direct_case.is_file():
        zip_path = explicit_zip or bundle.discover_bundle(direct_case)
        if zip_path is None:
            raise ValueError(
                f"No {bundle.BUNDLE_FILENAME} found in {target}; "
                "export from lithovox-app without --case-only or pass --rust-bundle"
            )
        return [(direct_case, zip_path)]

    if explicit_zip is not None:
        raise ValueError("--rust-bundle can only be used with a single line bundle")

    children = sorted(
        (p for p in target.iterdir() if p.is_dir() and (p / "case.json").is_file()),
        key=lambda p: (
            int(p.name.removeprefix("line_"))
            if p.name.startswith("line_") and p.name.removeprefix("line_").isdigit()
            else 10**9,
            p.name,
        ),
    )
    if not children:
        raise ValueError(
            f"No case.json or line_*/case.json bundles found inside {target}"
        )
    pairs: list[tuple[Path, Path]] = []
    for child in children:
        case_path = child / "case.json"
        zip_path = bundle.discover_bundle(case_path)
        if zip_path is None:
            raise ValueError(f"Missing {bundle.BUNDLE_FILENAME} inside {child}")
        pairs.append((case_path, zip_path))
    return pairs


def _print_summary(label: str, result: dict) -> None:
    if result.get("not_evaluable"):
        print(f"[{label}] not evaluable: {result['not_evaluable']}")
        return
    print(f"[{label}] dataset {result['dataset_hash'][:16]}  folds {len(result['folds'])}")
    for method, values in result["summary"]["methods"].items():
        macro = values.get("macro_f1", {})
        acc = values.get("accuracy", {})
        print(
            f"  {method}: macro F1 {macro.get('mean')} "
            f"(std {macro.get('std')}), accuracy {acc.get('mean')} "
            f"(folds {macro.get('folds')})"
        )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lithovox-tabpfn",
        description=(
            "Standalone non-commercial comparison of lithovox-app 2D indicator kriging "
            "against TabPFNClassifier."
        ),
    )
    p.add_argument(
        "bundle",
        nargs="?",
        type=Path,
        help="Exported bundle directory (single line or --all-lines folder) or case.json",
    )
    p.add_argument(
        "--case",
        type=Path,
        default=None,
        help="Alias for specifying a bundle directory or case.json path",
    )
    p.add_argument(
        "--rust-bundle",
        type=Path,
        default=None,
        help="Explicit path to rust_kriging.zip (auto-detected beside case.json)",
    )
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=(
            "Output JSON file (single line; default outputs/evaluation.json) or "
            "output directory (multi-line; default outputs/)"
        ),
    )
    p.add_argument(
        "--sections",
        action="store_true",
        help="Also predict the full 2D line and save sections.png + sections.npz",
    )
    p.add_argument(
        "--save-sections",
        type=Path,
        default=None,
        help="Custom directory for sections.png + sections.npz (single-line mode)",
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--estimators", type=int, default=8)
    p.add_argument("--max-context", type=int, default=6000)
    p.add_argument("--window-profiles", type=int, default=6)
    p.add_argument("--window-columns", type=int, default=512)
    p.add_argument("--block-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--support-range",
        type=float,
        default=None,
        help="Metres over which TabPFN support confidence decays to zero",
    )
    p.add_argument("--limit", type=int, default=0, help="Run only the first N folds")
    return p


def _run_one(
    case_path: Path,
    zip_path: Path,
    options: TabPFNOptions,
    *,
    limit: int,
    out_json: Path,
    sections_dir: Path | None,
) -> dict:
    case = bundle.load_case(case_path)
    loaded_bundle = bundle.load_rust_bundle(
        zip_path, case, block_size=options.block_size
    )
    label = f"line_{case.line_id}"
    result = report.run(case, loaded_bundle, options, limit=limit)
    if sections_dir is not None:
        result["full_sections"] = sections.save_full_sections(
            case, loaded_bundle, options, sections_dir
        )
        print(f"[{label}] wrote sections {result['full_sections']['png']}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    _print_summary(label, result)
    print(f"[{label}] wrote {out_json}")
    return result


def main(argv: list[str] | None = None) -> int:
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.bundle is not None and args.case is not None:
        argument_parser.error("Provide either positional <bundle> or --case, not both")
    target = args.bundle or args.case
    if target is None:
        argument_parser.error("Provide an exported bundle directory or --case path")

    if os.environ.get("TABPFN_NONCOMMERCIAL_ACK") != "1":
        argument_parser.error(
            "TabPFN-3 weights and outputs are non-commercial. Read upstream/UPSTREAM.md and "
            "set TABPFN_NONCOMMERCIAL_ACK=1 for a non-commercial evaluation."
        )
    try:
        resolved_device = model.check_device(args.device)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    try:
        pairs = _resolve_targets(target, args.rust_bundle)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    options = TabPFNOptions(
        device=resolved_device,
        estimators=args.estimators,
        max_context=args.max_context,
        window_profiles=args.window_profiles,
        window_columns=args.window_columns,
        seed=args.seed,
        support_range=args.support_range,
        block_size=args.block_size,
    )

    if len(pairs) == 1:
        case_path, zip_path = pairs[0]
        if args.output is None:
            out_json = Path("outputs/evaluation.json")
        elif args.output.suffix == ".json":
            out_json = args.output
        else:
            out_json = args.output / "evaluation.json"

        sec_dir = args.save_sections
        if sec_dir is None and args.sections:
            sec_dir = out_json.parent
        try:
            _run_one(
                case_path,
                zip_path,
                options,
                limit=args.limit,
                out_json=out_json,
                sections_dir=sec_dir,
            )
        except Exception as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0

    if args.save_sections is not None:
        argument_parser.error("--save-sections is for a single line; use --sections for multi-line")
    out_root = args.output or Path("outputs")
    batch_summary: list[dict] = []
    for case_path, zip_path in pairs:
        line_dir_name = case_path.parent.name
        line_out_dir = out_root / line_dir_name
        out_json = line_out_dir / "evaluation.json"
        sec_dir = line_out_dir if args.sections else None
        try:
            res = _run_one(
                case_path,
                zip_path,
                options,
                limit=args.limit,
                out_json=out_json,
                sections_dir=sec_dir,
            )
        except Exception as error:
            print(f"error ({line_dir_name}): {error}", file=sys.stderr)
            return 1
        batch_summary.append(
            {
                "folder": line_dir_name,
                "line_id": res["line_id"],
                "line_name": res["rust_bundle"].get("line_name"),
                "not_evaluable": res["not_evaluable"],
                "folds": len(res["folds"]),
                "summary": res["summary"],
            }
        )

    summary_path = out_root / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"lines": batch_summary}, indent=2) + "\n")
    print(f"wrote batch summary {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
