# YOLO → ONNX

A tiny command-line tool to convert Ultralytics **YOLO** models (`.pt`) into
**ONNX**, so they can be loaded by any ONNX-based runtime instead of PyTorch.

Works with **detection** and **segmentation** models across the
**YOLOv8 / YOLO11 / YOLO26** families.

## Quick start

**Windows** — double-click `convert.bat`, or from a terminal:

```
convert.bat path\to\model.pt
```

**macOS / Linux:**

```
chmod +x convert.sh        # first time only
./convert.sh path/to/model.pt
```

The first run creates a local virtual environment and installs the
dependencies. This can take a few minutes and a few GB of disk, because it
pulls in PyTorch. After that, conversions are quick.

## Usage

```
convert  <model.pt | folder> [more...] [options]
```

| Option              | Description                                          |
| ------------------- | ---------------------------------------------------- |
| `-o, --output-dir`  | Write `.onnx` files here (default: next to each `.pt`) |
| `--imgsz N`         | Input size (default: `640`)                          |
| `--opset N`         | ONNX opset (default: `12`)                           |
| `--half`            | Export in FP16                                       |
| `--dynamic`         | Dynamic input shape                                  |
| `--recursive`       | Recurse into folders                                 |
| `--no-sidecar`      | Don't write the `.json` metadata file                |
| `--no-validate`     | Skip the ONNX load check                             |

Each `model.onnx` is written next to a small `model.json` sidecar containing the
**class names**, **input size** and **task** — handy for any tool that needs to
map class IDs back to names.

## Examples

```
convert.bat yolo11n.pt
convert.bat models\ --recursive --output-dir onnx\
./convert.sh best.pt --imgsz 640 --half
```

## Requirements

Python 3.9+. Everything else (Ultralytics, ONNX, ONNX Runtime) is installed
automatically on first run by the launcher scripts. To run the script directly
instead: `pip install -r requirements.txt && python src/yolo2onnx.py --help`.

## Licence

MIT — see [`LICENSE`](LICENSE).

This tool builds on [Ultralytics](https://github.com/ultralytics/ultralytics),
which is licensed under **AGPL-3.0**; installing and running it is your
responsibility. Converted models keep whatever licence their source weights had.

— by [BitcrushedHeart](https://github.com/BitcrushedHeart)
