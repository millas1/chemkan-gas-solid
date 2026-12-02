"""Train ChemKAN on the TBM v2 data: particle temperature from the data, plus the penalty."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# reuse Berke's pieces
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "chemkan" / "scripts"))
from train import load_npz                                              # noqa: E402
from reference_components import build_core, glorot_uniform_, julia_mse # noqa: E402
from chemkan.solver import SolverConfig, integrate                      # noqa: E402

SETTINGS = {
    "data_file": REPO / "gas_solid/data/generated/tbm_oxidation_v2.npz",
    "hidden": 4, "seed": 0, "epochs": 1000, "lr": 1e-2,
    "rtol": 1e-2, "atol": 1e-6,
    "rhs_divisor": 1.0,       # time is dimensionless (tau = 0 to 1.5), so no rescaling needed
    "penalty_weight": 0.0,
    "out_dir": REPO / "gas_solid/runs/v2_baseline",
}


class ObservedTemperatureDynamics(torch.nn.Module):
    """The rate of change for the solver: ChemKAN gets the current state
    plus the particle temperature at this moment, looked up from the data."""

    def __init__(self, core, t_grid, T_hat, divisor):
        super().__init__()
        self.core = core          # the ChemKAN network
        self.t_grid = t_grid      # the stored time points, (n_t,)
        self.T_hat = T_hat        # scaled particle temperature per particle, (particles, n_t)
        self.divisor = divisor

    def temperature(self, t):
        """Particle temperature at time t, interpolated between the stored points.
        Returns (particles, 1)."""
        t = t.clamp(self.t_grid[0], self.t_grid[-1])           # stay inside the stored range
        hi = torch.searchsorted(self.t_grid, t.reshape(1), right=True)
        hi = hi.clamp(1, len(self.t_grid) - 1)                 # index of the next stored point
        lo = hi - 1                                            # index of the previous one
        w = (t - self.t_grid[lo]) / (self.t_grid[hi] - self.t_grid[lo])   # 0 at lo, 1 at hi
        return (1 - w) * self.T_hat[:, lo] + w * self.T_hat[:, hi]

    def forward(self, t, z):
        """z: current scaled state (particles, 3) -> its rate of change (particles, 3)."""
        u = torch.cat([z, self.temperature(t)], dim=-1)        # append the temperature
        return self.core(u) / self.divisor



def predict(dyn, z0, t, solver):
    """Integrate all particles from their starting states -> (particles, 3 states, times)."""
    return integrate(dyn, z0, t, solver).permute(1, 2, 0)


def balance_penalty(pred, norm):
    """How much the predictions break X_C = O2 taken in = CO2 released (0 = perfect)."""
    y = pred * (norm["y_max"] - norm["y_min"])[None, :, None] + norm["y_min"][None, :, None]
    X_C, O2_in, CO2_out = y[:, 0], y[:, 1], y[:, 2]
    return ((X_C - O2_in)**2 + (X_C - CO2_out)**2).mean()


def main(s):
    torch.set_default_dtype(torch.float64)

    #data: scaled states and targets (as in train.py), and particle temperatures
    data = load_npz(s["data_file"])
    t, m, norm = data["t"], data["m"], data["normalization"]
    z0 = {"train": data["u0_train"][:, :m], "test": data["u0_test"][:, :m]}
    target = {"train": data["target_train"], "test": data["target_test"]}

    d = np.load(s["data_file"])
    Tp = {split: torch.as_tensor(d[f"{split}_T_p"]) for split in ("train", "test")}
    Tp_min, Tp_max = Tp["train"].min(), Tp["train"].max()      # scaling from training data only

    #model, and one dynamics per data split (sharing the same network)
    core = build_core(s["hidden"], species_dim=m)
    glorot_uniform_(core, torch.Generator().manual_seed(s["seed"]))
    dyn = {split: ObservedTemperatureDynamics(core, t, (Tp[split] - Tp_min) / (Tp_max - Tp_min),
                                              s["rhs_divisor"])
           for split in ("train", "test")}
    solver = SolverConfig(method="tsit5", rtol=s["rtol"], atol=s["atol"],
                          sensitivity="direct_autograd")
    optimizer = torch.optim.Adam(core.parameters(), lr=s["lr"])

    #training: curve error + weight * penalty
    w = s["penalty_weight"]
    history = []
    for epoch in range(1, s["epochs"] + 1):
        optimizer.zero_grad()
        pred = predict(dyn["train"], z0["train"], t, solver)
        mse = julia_mse(pred, target["train"])
        pen = balance_penalty(pred, norm)
        loss = mse + w * pen
        loss.backward()
        optimizer.step()
        history.append([mse.item(), pen.item()])

        if epoch == 1 or epoch % 100 == 0:
            with torch.no_grad():
                pt = predict(dyn["test"], z0["test"], t, solver)
                test_mse = julia_mse(pt, target["test"])
                test_pen = balance_penalty(pt, norm)
            print(f"epoch {epoch:5d}  train: mse {mse.item():.3e} penalty {pen.item():.3e}"
                  f"   test: mse {test_mse.item():.3e} penalty {test_pen.item():.3e}")

    #save
    out = Path(s["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": core.state_dict(), "species_dim": m, "normalization": norm,
                "Tp_min": Tp_min, "Tp_max": Tp_max, "history": history,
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