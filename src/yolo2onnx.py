#!/usr/bin/env python3
"""yolo2onnx - convert Ultralytics YOLO (.pt) weights to ONNX.

A tiny, friendly command-line wrapper around Ultralytics' ONNX export. Point it
at a .pt file (or a folder of them) and it writes a .onnx next to each one, plus a
small JSON sidecar listing the class names, input size and task.

Works with detection and segmentation models across the YOLOv8 / YOLO11 / YOLO26
families.

Examples:
    python yolo2onnx.py yolo11n.pt
    python yolo2onnx.py models/ --recursive --output-dir onnx/
    python yolo2onnx.py best.pt --imgsz 640 --opset 12 --half
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# ── Branding for the terminal: hot pink accents, white text ─────────────────
_HOT_PINK = "\033[38;2;255;105;180m"
_WHITE = "\033[38;2;255;255;255m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def _color_enabled() -> bool:
    """Colour only for a real terminal, and honour the NO_COLOR convention."""
    if os.environ.get("NO_COLOR"):
        return False
    if not sys.stdout.isatty():
        return False
    if sys.platform == "win32":
        # Enable ANSI/VT processing on the Windows console, preserving other mode
        # flags (no-op if already enabled).
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                return False
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # VT processing
        except Exception:  # noqa: BLE001 - colour is cosmetic
            return False
    return True


_USE_COLOR = _color_enabled()


def _paint(text: str, code: str) -> str:
    return f"{code}{text}{_RESET}" if _USE_COLOR else text


def pink(text: str) -> str:
    return _paint(text, _HOT_PINK)


def white(text: str) -> str:
    return _paint(text, _WHITE)


def dim(text: str) -> str:
    return _paint(text, _DIM)


def find_pt_files(inputs: list[str], recursive: bool) -> list[Path]:
    """Collect .pt files from the given files/folders (deduped, ordered)."""
    found: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted(p.rglob("*.pt") if recursive else p.glob("*.pt")))
        elif p.is_file() and p.suffix.lower() == ".pt":
            found.append(p)
        else:
            print(f"  ! skipping (not a .pt file or folder): {raw}")

    seen: set[Path] = set()
    unique: list[Path] = []
    for f in found:
        resolved = f.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(f)
    return unique


def convert_one(pt: Path, args: argparse.Namespace):
    """Export one .pt to ONNX. Returns (onnx_path, sidecar_path_or_None, output_shapes)."""
    from ultralytics import YOLO

    model = YOLO(str(pt))
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        half=args.half,
        dynamic=args.dynamic,
        verbose=False,
    )
    onnx_path = Path(exported)

    # Relocate to --output-dir if requested.
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / onnx_path.name
        if dest.resolve() != onnx_path.resolve():
            # shutil.move (not Path.replace) so it works across drives on Windows.
            if dest.exists():
                dest.unlink()
            shutil.move(str(onnx_path), str(dest))
            onnx_path = dest

    # Metadata sidecar (class names + input size + task), so downstream tools can
    # map class IDs to names without guessing.
    sidecar_path: Path | None = None
    if not args.no_sidecar:
        names = getattr(model, "names", None) or {}
        if isinstance(names, dict):
            names_out: object = {int(k): str(v) for k, v in names.items()}
        else:
            names_out = [str(n) for n in names]
        meta = {
            "names": names_out,
            "input_size": [int(args.imgsz), int(args.imgsz)],
            "task": str(getattr(model, "task", "detect") or "detect"),
        }
        sidecar_path = onnx_path.with_suffix(".json")
        sidecar_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Optional sanity check: load the ONNX and read its output shapes.
    output_shapes: object = None
    if not args.no_validate:
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            output_shapes = [tuple(o.shape) for o in session.get_outputs()]
        except Exception as exc:  # noqa: BLE001 - validation is best-effort
            output_shapes = f"(load check skipped: {exc})"

    return onnx_path, sidecar_path, output_shapes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolo2onnx",
        description="Convert Ultralytics YOLO (.pt) weights to ONNX.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  yolo2onnx yolo11n.pt\n"
            "  yolo2onnx models/ --recursive --output-dir onnx/\n"
            "  yolo2onnx best.pt --imgsz 640 --opset 12 --half\n"
        ),
    )
    parser.add_argument("inputs", nargs="+", help="One or more .pt files or folders.")
    parser.add_argument(
        "-o", "--output-dir", default=None,
        help="Write .onnx files here (default: next to each .pt).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input size (default: 640).")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset (default: 12).")
    parser.add_argument("--half", action="store_true", help="Export in FP16.")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic input shape.")
    parser.add_argument("--recursive", action="store_true", help="Recurse into folders.")
    parser.add_argument("--no-sidecar", action="store_true", help="Skip the .json sidecar.")
    parser.add_argument("--no-validate", action="store_true", help="Skip the ONNX load check.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print(pink("  YOLO -> ONNX  ") + dim("by BitcrushedHeart"))
    print()

    pts = find_pt_files(args.inputs, args.recursive)
    if not pts:
        print(white("No .pt files found."))
        return 1

    print(white("Found ") + pink(str(len(pts))) + white(" model(s) to convert.\n"))
    converted = failed = 0
    for pt in pts:
        print(pink("-> ") + white(pt.name))
        try:
            onnx_path, sidecar_path, output_shapes = convert_one(pt, args)
            converted += 1
            print(pink("   onnx:    ") + white(str(onnx_path)))
            if sidecar_path is not None:
                print(pink("   sidecar: ") + white(sidecar_path.name))
            if output_shapes is not None:
                print(pink("   outputs: ") + white(str(output_shapes)))
        except Exception as exc:  # noqa: BLE001 - isolate failures per model
            failed += 1
            print(pink("   FAILED:  ") + white(f"{type(exc).__name__}: {exc}"))
        print()

    summary = (
        white("Done: ") + pink(str(converted)) + white(" converted")
        + (white(", ") + pink(str(failed)) + white(" failed") if failed else white(", 0 failed"))
        + white(".")
    )
    print(summary)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
