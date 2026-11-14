"""Readable distortion reports and degradation-map exports."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from torch.nn import functional as F

from model import DISTORTION_TYPES, GRID_ORDER, SEVERITY_LEVELS


def merge_regions(indices):
    """Cover selected cells using the MMP-2K position vocabulary.

    Use the smallest exact cover (overlapping lines are allowed). Never introduce
    an unselected cell to complete a row or column. Call separately per severity.
    """
    cells = set(indices)
    if cells == set(range(9)):
        return ["entire image"]
    lines = [
        ("top", {0, 1, 2}), ("bottom", {6, 7, 8}),
        ("left", {0, 3, 6}), ("right", {2, 5, 8}),
    ]
    available = [(name, cover) for name, cover in lines if cover <= cells]
    best = None
    for mask in range(1 << len(available)):
        selected = [line for index, line in enumerate(available) if mask & (1 << index)]
        covered = set().union(*(line[1] for line in selected))
        singles = sorted(cells - covered)
        labels = [line[0] for line in selected] + [GRID_ORDER[index] for index in singles]
        score = (len(labels), len(singles), mask)
        if best is None or score < best[0]:
            best = score, labels
    return best[1]


def join_locations(labels):
    if len(labels) < 2:
        return "".join(labels)
    if len(labels) == 2:
        return " and ".join(labels)
    return ", ".join(labels[:-1]) + ", and " + labels[-1]


def describe_location(indices):
    return join_locations(merge_regions(indices))


def decode_distortions(outputs, thresholds):
    """Decode one image. Keep the selected cells even when text says 'entire image'."""
    distortions, sentences = [], []
    for index, name in enumerate(DISTORTION_TYPES):
        presence = float(outputs["presence"][index])
        if presence <= float(thresholds[index]):
            continue
        position = np.asarray(outputs["position"][index], dtype=np.float64)
        indices = np.flatnonzero(position > 0.5).tolist()
        cells = []
        for cell in indices:
            severity = np.asarray(outputs["severity"][index, cell])
            level = int(severity.argmax())
            entry = {
                "cell_index": cell, "location": GRID_ORDER[cell],
                "position_probability": float(position[cell]),
                "severity": SEVERITY_LEVELS[level], "severity_confidence": float(severity[level]),
            }
            cells.append(entry)
        descriptions = []
        readable_regions = []
        if cells:
            for level in dict.fromkeys(cell["severity"] for cell in cells):
                group = [cell["cell_index"] for cell in cells if cell["severity"] == level]
                regions = merge_regions(group)
                whole_summary = len(regions) > 4
                location = "entire image" if whole_summary else join_locations(regions)
                preposition = "across" if location == "entire image" else "in"
                descriptions.append(f"There is {level} {name} {preposition} the {location}.")
                readable_regions.append({
                    "severity": level, "selected_cell_indices": group,
                    "merged_regions": regions, "location": location,
                    "entire_image_heuristic": whole_summary,
                    "rule": "merged_region_count_gt4" if whole_summary else "exact_regions",
                })
        else:
            descriptions.append(f"{name.capitalize()} detected; location and severity unavailable.")
        whole_summary = any(region["entire_image_heuristic"] for region in readable_regions)
        distortions.append({
            "type": name, "presence_probability": presence,
            "presence_threshold": float(thresholds[index]), "cells": cells,
            "position": "entire image" if whole_summary else describe_location(indices),
            "raw_position": describe_location(indices),
            "entire_image_heuristic": whole_summary,
            "readable_regions": readable_regions,
            "readable": descriptions,
        })
        sentences.extend(descriptions)
    if not sentences:
        sentences = ["No distortion predicted above threshold."]
    return distortions, sentences


def normalize_display(values):
    values = np.asarray(values, dtype=np.float32)
    return (values - values.min()) / (values.max() - values.min() + 1e-6)


def colorize(values):
    return 255 * np.stack([
        np.minimum(1, 2 * values), 1 - np.abs(2 * values - 1),
        np.minimum(1, 2 * (1 - values)),
    ], axis=-1)


def export_maps(image, outputs, directory):
    """Export the independent map head; normalization affects display files only.

    Bilinear full response; nearest-neighbor 3x3 cells; blue-to-red colors;
    overlays at 40% opacity. Raw arrays retain the original prediction values.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    width, height = image.size
    full = outputs["degradation_map_full"].detach().cpu().float()
    grid = outputs["degradation_map"][0].detach().cpu().float().numpy()
    raw = F.interpolate(full.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy()
    paths = {}
    for name, values in (("degradation_map", full[0].numpy()), ("degradation_map_3x3", grid)):
        path = directory / f"{name}.npy"
        np.save(path, values)
        paths[name] = str(path)
    raw_path = directory / "map_raw.png"
    Image.fromarray((np.clip(raw, 0, 1) * 255).astype(np.uint8)).save(raw_path)
    paths["map_raw"] = str(raw_path)
    grid_display = np.asarray(Image.fromarray(normalize_display(grid)).resize((width, height), Image.Resampling.NEAREST))
    for name, field in (("map", normalize_display(raw)), ("map_3x3", grid_display)):
        heat = colorize(field)
        heat_path = directory / f"{name}_heatmap.png"
        Image.fromarray(np.uint8(np.clip(heat, 0, 255))).save(heat_path)
        paths[f"{name}_heatmap"] = str(heat_path)
        alpha = np.full_like(field, 0.40)
        overlay = Image.fromarray(np.uint8(np.clip(base * (1 - alpha[..., None]) + heat * alpha[..., None], 0, 255)))
        if name == "map_3x3":
            draw = ImageDraw.Draw(overlay)
            thickness = max(2, round(min(width, height) / 300))
            for step in (1, 2):
                x, y = round(width * step / 3), round(height * step / 3)
                for points in (((x, 0), (x, height)), ((0, y), (width, y))):
                    draw.line(points, fill="white", width=thickness + 2)
                    draw.line(points, fill=(25, 25, 25), width=thickness)
        overlay_path = directory / f"{name}_overlay.png"
        overlay.save(overlay_path)
        paths[f"{name}_overlay"] = str(overlay_path)
    return paths
