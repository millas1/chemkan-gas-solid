"""Plot all training trajectories of the TBM dataset."""

import matplotlib.pyplot as plt
import numpy as np

d = np.load("gas_solid/data/generated/tbm_oxidation_v2.npz")
tau, X_C, T_p, T_gas = d["t"], d["train_states"][:, :, 0], d["train_T_p"], d["train_T"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for i in range(len(X_C)):
    color = plt.cm.plasma((T_gas[i] - 600) / 2400)        # color by gas temperature
    axes[0].plot(tau, X_C[i], color=color, lw=1)
    axes[1].plot(tau, (T_p[i] - 300) / (T_gas[i] - 300), color=color, lw=1)

axes[0].set_title("carbon conversion X_C")
axes[1].set_title("particle heating, scaled: 0 = 300 K, 1 = gas temperature")
for ax in axes:
    ax.set_xlabel("dimensionless time tau")
fig.colorbar(plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(600, 3000)),
             ax=axes, label="gas temperature (K)")
plt.show()