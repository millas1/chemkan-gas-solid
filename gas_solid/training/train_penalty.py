"""Train the ChemKAN kinetic core on TBM data, with an elemental conservation penalty."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# reuse Berke's pieces
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "chemkan" / "scripts"))
from train import load_npz, predict                                    
from reference_components import (NormalizedDynamics, build_core,     
                                  glorot_uniform_, julia_mse)
from chemkan.solver import SolverConfig                              

SETTINGS = {
    "data_file": REPO / "gas_solid/data/generated/tbm_oxidation_v1.npz",
    "hidden": 4, "seed": 0, "epochs": 1000, "lr": 1e-2,
    "rtol": 1e-2, "atol": 1e-6, "rhs_divisor": 50.0,     # same as train.py
    "penalty_weight": 1.0,                               # 0 = no penalty (baseline)
    "out_dir": REPO / "gas_solid/runs/tbm_penalty",
}


def balance_penalty(pred, norm, x_O2_0, ratio):
    """How much the predictions break the O and C balances (0 = perfect).
    pred: normalized predictions (particles, 3 states, times)."""
    # back to physical units: x_O2, x_CO2, X_C
    y = pred * (norm["y_max"] - norm["y_min"])[None, :, None] + norm["y_min"][None, :, None]
    x_O2, x_CO2, X_C = y[:, 0], y[:, 1], y[:, 2]          # each (particles, times)
    x0 = x_O2_0[:, None]

    oxygen = (x_O2 + x_CO2 - x0) / x0                   # O2 + CO2 must stay at the start value
    carbon = (X_C / ratio[:, None] - x_CO2) / x0        # carbon burned must equal CO2 formed
    return (oxygen**2 + carbon**2).mean()


def main(s):
    torch.set_default_dtype(torch.float64)

    # data, normalized as in train.py, plus the two extra numbers per particle
    data = load_npz(s["data_file"])
    t, m, norm = data["t"], data["m"], data["normalization"]
    d = np.load(s["data_file"])
    extras = {split: (torch.as_tensor(d[f"{split}_states"][:, 0, 0], dtype=torch.float64),
                      torch.as_tensor(d[f"{split}_gas_to_carbon"], dtype=torch.float64))
              for split in ("train", "test")}

    # model, dynamics, solver and optimizer, exactly as in train.py
    core = build_core(s["hidden"], species_dim=m)
    glorot_uniform_(core, torch.Generator().manual_seed(s["seed"]))
    dynamics = NormalizedDynamics(core, s["rhs_divisor"])
    solver = SolverConfig(method="tsit5", rtol=s["rtol"], atol=s["atol"],
                          sensitivity="direct_autograd")
    optimizer = torch.optim.Adam(core.parameters(), lr=s["lr"])

    # training: curve error + weight * penalty
    w = s["penalty_weight"]
    history = []
    for epoch in range(1, s["epochs"] + 1):
        optimizer.zero_grad()
        pred = predict(dynamics, data["u0_train"], t, solver, m)
        mse = julia_mse(pred, data["target_train"])
        pen = balance_penalty(pred, norm, *extras["train"])
        loss = mse + w * pen
        loss.backward()
        optimizer.step()
        history.append([mse.item(), pen.item()])

        if epoch == 1 or epoch % 100 == 0:
            with torch.no_grad():
                pt = predict(dynamics, data["u0_test"], t, solver, m)
                test_mse = julia_mse(pt, data["target_test"])
                test_pen = balance_penalty(pt, norm, *extras["test"])
            print(f"epoch {epoch:5d}  train: mse {mse.item():.3e} penalty {pen.item():.3e}"
                  f"   test: mse {test_mse.item():.3e} penalty {test_pen.item():.3e}")

    # save, in the same format as train.py (so the plot script works)
    out = Path(s["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": core.state_dict(), "species_dim": m, "normalization": norm,
                "history": history,
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.items()}},
               out / "chemkan_kinetic.pt")
    print("saved", out / "chemkan_kinetic.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weight", type=float, default=SETTINGS["penalty_weight"])
    p.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    p.add_argument("--out-dir", type=Path, default=SETTINGS["out_dir"])
    a = p.parse_args()
    main({**SETTINGS, "penalty_weight": a.weight, "epochs": a.epochs, "out_dir": a.out_dir})