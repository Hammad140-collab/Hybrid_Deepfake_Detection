# utils/calibration.py

from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.optim as optim


class TemperatureScaler(nn.Module):
    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([init_temp], dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp_min(1e-6)

    def get_value(self) -> float:
        return float(self.temperature.detach().cpu().item())


@torch.no_grad()
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    t = max(float(temperature), 1e-6)
    return logits / t


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    max_iter: int = 200,
    lr: float = 0.01,
    device: str | torch.device = "cpu",
) -> float:
    """
    Fits a single temperature on validation logits.

    logits: shape [N] or [N, 1]
    labels: shape [N] with {0,1}
    """
    if logits.ndim > 1:
        logits = logits.view(-1)
    if labels.ndim > 1:
        labels = labels.view(-1)

    logits = logits.detach().float().to(device)
    labels = labels.detach().float().to(device)

    model = TemperatureScaler(init_temp=1.0).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.LBFGS([model.temperature], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        scaled_logits = model(logits)
        loss = criterion(scaled_logits, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return model.get_value()


def save_temperature(path: str | Path, temperature: float):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"temperature": float(temperature)}, f, indent=2)


def load_temperature(path: str | Path) -> float:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data["temperature"])