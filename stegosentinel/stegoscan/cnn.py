"""Small steganalysis CNN (comparison model, optional - needs PyTorch).

Architecture (inspired by Xu-Net / Yedroudj-Net, scaled down for CPU)::

    input 1xHxW (pixels - 128)
      -> fixed high-pass filter bank (KV, EDGE3x3, 1st/2nd-order)  [not trained]
      -> TLU (clip to [-3, 3])                     # keeps the stego noise, drops content
      -> 4 x [conv3x3 -> BN -> ReLU -> avgpool2]   # 16, 32, 64, 128 channels
      -> global average pool -> FC(2)

The fixed high-pass first layer is the key trick from the literature: without
it a CNN learns image content and never finds the +-1 embedding noise.
Training uses *pairs* (cover, its stego) in the same batch, and a curriculum
from high to low payload, both of which help this hard signal converge.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - torch is optional
    torch = None

DEFAULT_CNN = Path(__file__).resolve().parents[2] / "models" / "cnn_detector.pt"


def _hpf_bank() -> np.ndarray:
    kv = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12
    edge = np.zeros((5, 5), np.float32)
    edge[1:4, 1:4] = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4
    d1h = np.zeros((5, 5), np.float32); d1h[2, 2], d1h[2, 3] = -1, 1
    d1v = np.zeros((5, 5), np.float32); d1v[2, 2], d1v[3, 2] = -1, 1
    d2h = np.zeros((5, 5), np.float32); d2h[2, 1:4] = [1, -2, 1]; d2h /= 2
    d2v = np.zeros((5, 5), np.float32); d2v[1:4, 2] = [1, -2, 1]; d2v /= 2
    return np.stack([kv, edge, d1h, d1v, d2h, d2v])[:, None]


def require_torch():
    if torch is None:
        raise ImportError("the CNN detector needs PyTorch: "
                          "pip install torch --index-url https://download.pytorch.org/whl/cpu")


if torch is not None:
    class StegoCNN(nn.Module):
        def __init__(self):
            super().__init__()
            bank = torch.from_numpy(_hpf_bank())
            self.hpf = nn.Conv2d(1, bank.shape[0], 5, padding=2, bias=False)
            self.hpf.weight.data.copy_(bank)
            self.hpf.weight.requires_grad_(False)
            chans = [bank.shape[0], 16, 32, 64, 128]
            blocks = []
            for i in range(4):
                blocks += [nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False),
                           nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True)]
                if i < 3:
                    blocks.append(nn.AvgPool2d(3, stride=2, padding=1))
            self.body = nn.Sequential(*blocks)
            self.fc = nn.Linear(chans[-1], 2)

        def forward(self, x):
            r = torch.clamp(self.hpf(x), -3.0, 3.0)
            h = self.body(r)
            return self.fc(F.adaptive_avg_pool2d(h, 1).flatten(1))


def to_tensor(planes: list[np.ndarray] | np.ndarray):
    require_torch()
    arr = np.stack(planes) if isinstance(planes, list) else planes
    if arr.ndim == 2:
        arr = arr[None]
    return torch.from_numpy(arr.astype(np.float32) - 128.0)[:, None]


class CNNDetector:
    def __init__(self, model, threshold: float = 0.5, metadata: dict | None = None):
        self.model = model.eval()
        self.threshold = threshold
        self.metadata = metadata or {}

    def predict_proba(self, planes) -> np.ndarray:
        with torch.no_grad():
            logits = self.model(to_tensor(planes))
            return torch.softmax(logits, 1)[:, 1].numpy()

    def save(self, path: str | Path = DEFAULT_CNN):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.model.state_dict(), "threshold": self.threshold,
                    "metadata": self.metadata}, path)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CNN) -> "CNNDetector":
        require_torch()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = StegoCNN()
        m.load_state_dict(ck["state"])
        return cls(m, ck.get("threshold", 0.5), ck.get("metadata", {}))
