"""Train ChemKAN on the TBM v2 data: particle temperature from the data, plus the penalty."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# reuse Berke's pieces
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "chemkan" / "scripts"))
from train import load_npz                                             
from reference_components import (build_core, glorot_uniform_, julia_mse, NoInputTanhRBFEdges, NUM_BASIS, LIBRARY_H)
from chemkan.solver import SolverConfig, integrate                      

SETTINGS = {
    "data_file": REPO / "gas_solid/data/generated/tbm_oxidation_v2.npz",
    "hidden": 4, "seed": 0, "epochs": 1000, "lr": 1e-2,
    "rtol": 1e-2, "atol": 1e-6,
    "rhs_divisor": 1.0,       # time is dimensionless (tau = 0 to 1.5), so no rescaling needed
    "penalty_weight": 0.0,
    "out_dir": REPO / "gas_solid/runs/v2_baseline",
    "gate": False,
}

def build_core_with_inputs(hidden, species_dim, n_inputs):
    """Berke's kinetic core, with the first layer resized for n_inputs inputs."""
    core = build_core(hidden, species_dim=species_dim)
    core.add.edges = NoInputTanhRBFEdges(n_inputs, hidden, NUM_BASIS, use_base_act=False)
    core.add.edges.h = LIBRARY_H              # same bump width as in build_core
    return core

class ObservedTemperatureDynamics(torch.nn.Module):
    """The rate of change for the solver: ChemKAN gets the current state
    plus the particle temperature at this moment, looked up from the data."""

    def __init__(self, core, t_grid, T_hat, conditions, divisor, gate=False, gate_width=0.01):
        super().__init__()
        self.core = core
        self.t_grid = t_grid
        self.T_hat = T_hat
        self.conditions = conditions  # scaled constant conditions per particle, (particles, k)
        self.divisor = divisor
        self.gate = gate
        self.gate_width = gate_width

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
        u = torch.cat([z, self.temperature(t), self.conditions], dim=-1)   # state, T_p, conditions
        rate = self.core(u) / self.divisor
        if self.gate:
            x_c = z[:, :1]                                    # carbon conversion, one per particle
            switch = torch.sigmoid((1.0 - x_c) / self.gate_width - 3.0)
            rate = rate * switch                              # all rates stop when the carbon is gone
        return rate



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

    # data: scaled states and targets (as in train.py), and particle temperatures
    data = load_npz(s["data_file"])
    t, m, norm = data["t"], data["m"], data["normalization"]
    z0 = {"train": data["u0_train"][:, :m], "test": data["u0_test"][:, :m]}
    target = {"train": data["target_train"], "test": data["target_test"]}

    d = np.load(s["data_file"])
    Tp = {split: torch.as_tensor(d[f"{split}_T_p"]) for split in ("train", "test")}
    Tp_min, Tp_max = Tp["train"].min(), Tp["train"].max()      # scaling from training data only

    # temperature input: scaled particle temperature, or heating progress theta
    if s["temp_input"] == "theta":
        # theta: 0 = particle at its start temperature, 1 = particle at gas temperature
        T_gas = {split: torch.as_tensor(d[f"{split}_T"]) for split in ("train", "test")}
        T_hat = {split: (Tp[split] - Tp[split][:, :1]) / (T_gas[split][:, None] - Tp[split][:, :1])
                 for split in Tp}
    else:
        T_hat = {split: (Tp[split] - Tp_min) / (Tp_max - Tp_min) for split in Tp}

    # constant conditions: columns 0-3 = gas temperature, pressure, O2 fraction, velocity
    cols = [] if s["no_conditions"] else [0, 1, 2, 3]
    cond = {split: torch.as_tensor(d[f"{split}_conditions"][:, cols]) for split in ("train", "test")}
    if cols:
        c_min, c_max = cond["train"].min(dim=0).values, cond["train"].max(dim=0).values
        cond = {split: (cond[split] - c_min) / (c_max - c_min) for split in cond}
    else:
        c_min = c_max = None

    # model with room for all inputs, and one dynamics per data split
    core = build_core_with_inputs(s["hidden"], m, n_inputs=m + 1 + len(cols))
    glorot_uniform_(core, torch.Generator().manual_seed(s["seed"]))
    print("parameters:", sum(p.numel() for p in core.parameters()))
    dyn = {split: ObservedTemperatureDynamics(core, t, T_hat[split], cond[split], s["rhs_divisor"],
                                              gate=s["gate"])
           for split in ("train", "test")}
    solver = SolverConfig(method="tsit5", rtol=s["rtol"], atol=s["atol"],
                          sensitivity="direct_autograd")
    optimizer = torch.optim.Adam(core.parameters(), lr=s["lr"])

    # training: curve error + weight * penalty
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

    # save
    out = Path(s["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": core.state_dict(), "species_dim": m, "normalization": norm,
                "Tp_min": Tp_min, "Tp_max": Tp_max,
                "cols": cols, "c_min": c_min, "c_max": c_max,         
                "history": history,
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.items()}},
               out / "chemkan_kinetic.pt")
    print("saved", out / "chemkan_kinetic.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weight", type=float, default=SETTINGS["penalty_weight"])
    p.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    p.add_argument("--out-dir", type=Path, default=SETTINGS["out_dir"])
    p.add_argument("--no-conditions", action="store_true")
    p.add_argument("--temp-input", choices=["T_p", "theta"], default="T_p") 
    p.add_argument("--gate", action="store_true")              
    a = p.parse_args()
    main({**SETTINGS, "penalty_weight": a.weight, "epochs": a.epochs, "out_dir": a.out_dir,
          "no_conditions": a.no_conditions, "temp_input": a.temp_input, "gate": a.gate})                       