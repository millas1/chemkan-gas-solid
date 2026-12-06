"""Plot ChemKAN predictions against the TBM v2 data for the test particles."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gas_solid" / "training"))
from train_v2 import (ObservedTemperatureDynamics, predict, load_npz,    
                      build_core_with_inputs)
from chemkan.solver import SolverConfig                                       

DATA = REPO / "gas_solid/data/generated/tbm_oxidation_v2.npz"
RUN = REPO / "gas_solid/runs/v2_theta_gate_1"
NAMES = ["X_C (carbon conversion)", "O2 taken in", "CO2 released"]

torch.set_default_dtype(torch.float64)

# trained model and settings
ckpt = torch.load(RUN / "chemkan_kinetic.pt", weights_only=False)
s = ckpt["settings"]

# data, scaled exactly as in training
data = load_npz(DATA)
t, m = data["t"], data["m"]
d = np.load(DATA)
T_gas = d["test_T"]
Tp = torch.as_tensor(d["test_T_p"])

if s.get("temp_input", "T_p") == "theta":
    T_hat = (Tp - Tp[:, :1]) / (torch.as_tensor(T_gas)[:, None] - Tp[:, :1])
else:
    T_hat = (Tp - ckpt["Tp_min"]) / (ckpt["Tp_max"] - ckpt["Tp_min"])

cols = ckpt.get("cols", [])
cond = torch.as_tensor(d["test_conditions"][:, cols])
if cols:
    cond = (cond - ckpt["c_min"]) / (ckpt["c_max"] - ckpt["c_min"])

# rebuild the model with the trained knobs
core = build_core_with_inputs(s["hidden"], m, n_inputs=m + 1 + len(cols))
core.load_state_dict(ckpt["model_state"])
dyn = ObservedTemperatureDynamics(core, t, T_hat, cond, s["rhs_divisor"],
                                  gate=s.get("gate", False))
solver = SolverConfig(method="tsit5", rtol=s["rtol"], atol=s["atol"],
                      sensitivity="direct_autograd")

# predict the test particles
with torch.no_grad():
    pred = predict(dyn, data["u0_test"][:, :m], t, solver)
true = data["target_test"]

# error per particle, best to worst
mse = ((pred - true) ** 2).mean(dim=(1, 2)).numpy()
order = np.argsort(mse)
print("test particles, best to worst:")
for i in order:
    print(f"  particle {i}:  T_gas = {T_gas[i]:6.0f} K   MSE = {mse[i]:.2e}")

# back to physical units
n = data["normalization"]
y_min, y_span = n["y_min"][None, :, None], (n["y_max"] - n["y_min"])[None, :, None]
pred_phys = (pred * y_span + y_min).numpy()
true_phys = (true * y_span + y_min).numpy()

# plot best, middle and worst particle: three states plus the input temperature
picks = {"best": order[0], "middle": order[len(order) // 2], "worst": order[-1]}
fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
for row, (label, i) in enumerate(picks.items()):
    for col in range(3):
        ax = axes[row, col]
        ax.plot(t, true_phys[i, col], "o", ms=3, color="0.4", label="TBM (data)")
        ax.plot(t, pred_phys[i, col], "-", color="C0", label="ChemKAN")
        if row == 0:
            ax.set_title(NAMES[col])
    axes[row, 3].plot(t, Tp[i], color="C3")                 # the input, not predicted
    axes[row, 0].set_ylabel(f"{label}: T_gas {T_gas[i]:.0f} K")
axes[0, 3].set_title("particle temperature (input, K)")
for ax in axes[2]:
    ax.set_xlabel("dimensionless time tau")
axes[0, 0].legend()
fig.suptitle(f"ChemKAN vs TBM ({RUN.name})")
fig.tight_layout()

out = RUN / "predictions.png"
fig.savefig(out, dpi=150)
print("saved", out)
plt.show()