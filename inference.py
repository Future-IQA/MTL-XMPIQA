"""Single-image inference for MTL-XMPIQA."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from model import DISTORTION_TYPES, GRID_ORDER, SEVERITY_LEVELS, load_model
from postprocess import decode_distortions, export_maps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights" / "fold0.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    parser.add_argument("--map-dir", type=Path, help="Export raw maps, heatmaps, and overlays here.")
    args = parser.parse_args()
    model = load_model(args.weights, args.device)
    # RGB input, bilinear resize, values in [0, 1].
    with Image.open(args.image) as image:
        original = image.convert("RGB")
        resized = original.resize((512, 512), Image.Resampling.BILINEAR)
        pixels = np.array(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0).to(args.device)
    with torch.inference_mode():
        outputs = {key: value[0].cpu() for key, value in model(tensor).items()}
    thresholds = model.presence_thresholds.cpu()
    distortions, sentences = decode_distortions(outputs, thresholds)
    quality = "good" if outputs["mos"].item() >= 0.5 else "poor"
    report = (
        f"MOS: {outputs['mos'].item() * 100.0:.1f}\n"
        f"The image is {quality} in quality.\n"
        + "\n".join(sentences)
    )
    result = {
        "mos": outputs["mos"].item(),
        "mos_0_100": outputs["mos"].item() * 100.0,
        "quality": quality,
        "distortions": distortions,
        "quality_report": report,
        "decoding": {
            "decoder": "threshold", "presence_source": "main_model",
            "position_threshold": 0.5,
            "readability": {
                "group_by": "distortion type and cell severity",
                "merge": "MMP-2K top, bottom, left, right regions; other cells listed individually",
                "entire_image_if_merged_regions_gt": 4,
                "scope": "readable text only; selected cells and raw probabilities are preserved",
            },
        },
        "distortion_types": DISTORTION_TYPES,
        "grid_order": GRID_ORDER,
        "severity_levels": SEVERITY_LEVELS,
        "presence_thresholds": thresholds.tolist(),
        "presence_probabilities": outputs["presence"].tolist(),
        "position_probabilities": outputs["position"].tolist(),
        "severity_probabilities": outputs["severity"].tolist(),
        "degradation_map": outputs["degradation_map"][0].tolist(),
        "degradation_map_full": outputs["degradation_map_full"][0].tolist(),
    }
    if args.map_dir:
        result["map_paths"] = export_maps(original, outputs, args.map_dir)
        result["map_display"] = {"normalization": "per-image min-max, display only", "overlay_opacity": 0.40}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        report_path = args.output.with_suffix(".txt")
        if report_path == args.output:
            report_path = args.output.with_name(args.output.stem + ".report.txt")
        report_path.write_text(report + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
