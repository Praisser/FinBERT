"""Saving trained models, and reloading them to reproduce a run's forecast.

    from stockpred.saved import reproduce_forecast
    reproduce_forecast("AAPL")   # the same prices as in artifacts/AAPL/summary.json
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ARTIFACTS_DIR, FEATURE_SETS, MAIN, ROOT, SEED, SEEDS, WINDOW
from .dataset import SequenceData
from .models import MODELS
from .train import Ensemble, predict

SETTINGS, WEIGHTS = "models.json", "models.pt"


def save_models(out: Path, networks: dict[str, Ensemble], params: dict[str, dict], seq: SequenceData) -> None:
    """Write the networks' weights to models.pt, and everything needed to use them to models.json."""
    settings = {
        "git_commit": git_commit(),
        "torch_version": torch.__version__,
        "features": FEATURE_SETS[MAIN],
        "window": WINDOW,
        "tuning_seed": SEED,
        "seeds": SEEDS,
        "params": params,
        "x_mean": seq.x_mean.tolist(),
        "x_std": seq.x_std.tolist(),
        "y_mean": seq.y_mean,
        "y_std": seq.y_std,
    }
    (out / SETTINGS).write_text(json.dumps(settings, indent=2), encoding="utf-8")
    torch.save({name: [member.state_dict() for member in network.members] for name, network in networks.items()}, out / WEIGHTS)


def load_models(folder: Path) -> tuple[dict[str, Ensemble], dict]:
    """The saved networks by name, and their settings."""
    settings = json.loads((folder / SETTINGS).read_text(encoding="utf-8"))
    networks = {}
    for name, states in torch.load(folder / WEIGHTS, weights_only=True).items():
        members = [MODELS[name](len(settings["features"]), settings["window"], **settings["params"][name]) for _ in states]
        for member, state in zip(members, states):
            member.load_state_dict(state)
        networks[name] = Ensemble(members).eval()
    return networks, settings


def reproduce_forecast(ticker: str) -> dict[str, float]:
    """Next-day close per model, computed again from the saved weights, scaling and dataset."""
    folder = ARTIFACTS_DIR / ticker.upper()
    networks, settings = load_models(folder)
    data = pd.read_csv(folder / "dataset.csv", index_col="date", parse_dates=True)
    latest = data[settings["features"]].to_numpy(np.float64)[-settings["window"] :]
    X = ((latest - settings["x_mean"]) / settings["x_std"]).astype(np.float32)[None]
    returns = {name: predict(network, X)[0] * settings["y_std"] + settings["y_mean"] for name, network in networks.items()}
    return {name: float(data["Close"].iloc[-1] * np.exp(value)) for name, value in returns.items()}


def git_commit() -> str | None:
    """Commit the code is at, marked "-dirty" if files were changed since. None outside a git checkout."""
    try:
        result = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()
