import argparse
from pathlib import Path
import numpy as np
import torch

from utils.calibration import fit_temperature, save_temperature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    logits = torch.tensor(np.load(args.logits), dtype=torch.float32)
    labels = torch.tensor(np.load(args.labels), dtype=torch.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    temperature = fit_temperature(logits, labels, device=device)
    save_temperature(args.out, temperature)

    print(f"Fitted temperature: {temperature:.6f}")


if __name__ == "__main__":
    main()