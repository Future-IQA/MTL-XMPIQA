"""MTL-XMPIQA: quality, distortion attributes, and degradation maps."""

from pathlib import Path
from typing import Dict, Union

import torch
from torch import nn
from torch.nn import functional as F
from pyiqa.archs.topiq_arch import CFANet


DISTORTION_TYPES = (
    "underexposure", "overexposure", "out of focus", "motion blur",
    "noise and artifact",
)
SEVERITY_LEVELS = ("mild", "medium", "strong")
GRID_ORDER = (
    "top left", "center top", "top right", "center left", "center", "center right",
    "bottom left", "center bottom", "bottom right",
)


class MTLXMPIQA(nn.Module):
    """TOPIQ/ResNet-50 with presence, location, cell severity, and map heads.

    Input: RGB float tensor [B, 3, 512, 512] in [0, 1]. TOPIQ performs
    normalization internally.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = CFANet(
            model_name="cfanet_nr_koniq_res50",
            pretrained=False,
            backbone_pretrain=False,
            use_ref=False,
        )
        self.last_conv = [
            layer for layer in self.model.semantic_model.modules()
            if isinstance(layer, nn.Conv2d)
        ][-1]
        self._acts = None
        self.last_conv.register_forward_hook(self._capture_features)
        channels = self.last_conv.out_channels
        self.present_head = nn.Linear(channels, 5)
        self.position_heads = nn.ModuleList([nn.Linear(channels, 1) for _ in range(5)])
        self.severity_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(channels, 128), nn.ReLU(inplace=True), nn.Linear(128, 3))
            for _ in range(5)
        ])
        self.map_head = nn.Conv2d(channels, 1, kernel_size=1)
        self.map_log_var = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("presence_thresholds", torch.full((5,), 0.5))

    def _capture_features(self, _module, _inputs, output) -> None:
        self._acts = output

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return MOS [B], presence [B,5], position [B,5,9], severity
        [B,5,9,3], degradation_map [B,1,3,3], and its full-resolution response.
        MOS uses the normalized [0,1] evaluation scale; larger means better.
        The grid order is row-major. Severity probabilities are conditional on
        the corresponding distortion occupying that cell.
        """
        self._acts = None
        mos = self.model(images).view(-1).clamp(0.0, 1.0)
        if self._acts is None:
            raise RuntimeError("The backbone feature hook did not run.")
        features = self._acts
        global_features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        cells = F.adaptive_avg_pool2d(features, (3, 3)).flatten(2).permute(0, 2, 1)
        presence = torch.sigmoid(self.present_head(global_features))
        position = torch.sigmoid(torch.stack([
            head(cells).squeeze(-1) for head in self.position_heads
        ], dim=1))
        severity = torch.softmax(torch.stack([
            head(cells) for head in self.severity_heads
        ], dim=1), dim=-1)
        response = torch.sigmoid(self.map_head(features))
        return {
            "mos": mos,
            "presence": presence,
            "position": position,
            "severity": severity,
            "degradation_map": F.adaptive_avg_pool2d(response, (3, 3)),
            "degradation_map_full": response,
        }


def load_model(
    checkpoint: Union[str, Path], device: Union[str, torch.device] = "cpu",
) -> MTLXMPIQA:
    """Load model parameters and fold-specific presence thresholds."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    with checkpoint.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError("This is a Git LFS pointer. Run 'git lfs pull' to download weights.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MTLXMPIQA()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
