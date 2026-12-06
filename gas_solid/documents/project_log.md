   # Project log

   ## 2026-10-28 — Setup
   - Forked bnkglu/chemkan-tuwien, set up Python 3.11 venv on Windows.
   - Tests: 258/260 pass; 2 failures are Windows-specific
     (bit-exact data comparison, deleting an open log file).
   - Ran scripts/train.py (biodiesel, 156 params, 1000 epochs):
     train MSE 5.4e-4, test MSE 1.6e-3, still decreasing.

  ## 2026-11-04
   **Done:** Worked through Berke's notebooks 01–04 and train.py.
   **Learned:** ChemKAN learns the rate rule; the TBM will produce the training curves.

  ## 2026-11-14
  **Done:** Built the TBM data generator (gas_solid/data_gen/tbm_oxidation.py):
  gas properties (Cantera), boundary layer (Re, Sc, Sh, beta), pores (D_eff, Thiele modulus, eta),
  oxidation rate, gas/carbon amounts, rate-of-change function, simulation over time.

  **Learned / decided:**
  - Coke oxidation only (C + O2 -> CO2); gasification later.
  - Parameter ranges: T 300-3000 K, p up to 10 bar, 5-30 % O2 (rest N2), U up to 150 m/s, alpha 0-0.7.
  - Formulas for eta, Thiele modulus, Sherwood number, D_eff and k_eff, and the oxidation kinetics: k_i = 4.8e9 * exp(-16731/T), n = 0.59.
  - Particle keeps its size, O2 is consumed, isothermal (for now).
  - Particle diameter fixed at d_p = 10 mm. Assumption.
  - Pore diameter 1 um (for Knudsen diffusion). Assumption
  - Coke density 1000 kg/m3. Assumption
  - Thiele modulus divided by D_eff (as thesis eq. 2.56; missing in the email).
  - Boundary-layer term in k_eff uses c^(1-n) (thesis eq. 2.66); the email has c^(n-1)
  - Gas volume per particle from the void fraction: V_gas = V_p * alpha / (1 - alpha). Assumption.
  - Reaction stops when x_O2 < 1e-10.
  - Gas properties (density, viscosity, O2 diffusion coefficient) from Cantera's gri30 model.
  - Dimensionless time tau = t / t_ref, so all trajectories share one time grid

  ## 2026-11-18

  **Done:**
  - Fixed pressure units (was bar = near vacuum, now Pa) and set U, alpha ranges to start at 0.1.
  - Fixed the effectiveness factor for very small phi: the full formula is numerically
  unstable for phi < 1e-3, so eta = 1 - phi^2/15 is used there. Before the fix, the
  307 K particle made the solver hang.
  - Regenerated the data: 40 train / 10 test trajectories, O2 + CO2 conserved exactly.
  - Trained the unchanged ChemKAN (train.py, 1000 epochs) on tbm_oxidation_v1.npz -> baseline.
  - Wrote gas_solid/analysis/plot_predictions.py to compare predictions with the TBM.

  **Baseline result:**
  - Train loss 3.7e-3, test loss 2.5e-3 (biodiesel: 5.4e-4 / 1.6e-3).
  - Test loss lowest around epoch 700 (1.6e-3), then rising: early sign of overfitting.
  - Plot: gas_solid/runs/tbm_baseline/predictions.png
    - O2 and CO2: right general shape and starting slope.
    - Timing errors, worst for the cold particle (495 K): TBM O2 hits zero sharply, ChemKAN gives a smooth tail. Small kink around tau = 1.4.
    - O2 goes slightly negative at the end; O2 + CO2 is not conserved by ChemKAN.
    - Carbon conversion is wrong: rises then falls, even negative. Its scale varies a lot
    between particles (1e-5 to 1e-3), and ChemKAN doesn't know it is tied to the O2 rate.

## 2026-11-27/28

**Markus's answers (emails 20–27 Nov):**
- Confirmed: D_eff inside the square root of the Thiele modulus; c^(1-n) in k_eff;
  d_p = 10 mm, pore diameter 1 um, coke density 1000 kg/m3 are reasonable.
- k_i is per m3 of particle, in kmol units.
- alpha is the particle share of the bed volume (not the gas share); use 0.5.
- Next step: penalize elemental conservation.
- Later: constant gas composition, with the particle temperature changing over time, 
  fed into training like the hydrogen case. Values for the energy balance still to be sent.

**Done:**
- Fixed k_i units: converted to mol units (x 1000^(1-n)) and multiplied by the
  particle volume in the chemistry resistance.
- alpha fixed at 0.5; gas volume per particle is now V_p * (1 - alpha) / alpha.
- Regenerated the data. Cold particles are now chemistry-controlled (O2 runs out
  sharply), hot particles boundary-layer-controlled (gradual); switch around 1000 K.
- Saved the gas-to-carbon ratio (n_gas / n_C0) per particle for the carbon balance.
  Check: X_C = ratio * x_CO2 holds in the data to 1e-18.
- Wrote gas_solid/training/train_penalty.py: training loss = curve error + weight * penalty.
  Penalty = mean squared relative violation of the O balance (O2 + CO2 = start O2)
  and the C balance (carbon burned = CO2 formed).

**Penalty weight comparison (1000 epochs):**

| Weight | Train mse | Train penalty | Test mse | Test penalty |
|---|---|---|---|---|
| 0 (baseline) | 0.0045 | 1.62 | 0.0038 | 4.08 |
| 0.001 | 0.0043 | 0.99 | 0.0041 | 1.82 |
| 0.01 | 0.0077 | 0.35 | 0.0079 | 0.60 |
| 1 | 0.088 | 0.062 | 0.057 | 0.049 |

**Findings:**
- 0.001 is best so far: same curve error as the baseline, penalty clearly lower.
  Carbon conversion now rises and levels off (in the baseline it decreased and went negative).
- 0.01 and higher: O2 curves become almost straight lines and go negative.
- The carbon level is still off (too high for some particles, too low for others).
  Reason: the final carbon conversion depends on the moles of gas, which depend on
  the pressure, and ChemKAN only knows the temperature. No penalty weight can fix that.

**Note:** with constant gas, constant size and constant temperature, every trajectory
would be the same straight line in dimensionless time, so the constant gas composition
only makes sense together with the temperature change.

**Next:** Add pressure (and the other conditions) as inputs to ChemKAN.

## 2026-12-02

**Done:**
- Updated the coke properties from Markus (density 1200 kg/m3, porosity 30%,
  pore size 500 nm, tortuosity 5) and added assumed thermal properties
  (heat capacity, emissivity, initial particle temperature 300 K).
- Data generator v2 (gas_solid/data_gen/tbm_oxidation.py):
  - gas properties now also return thermal conductivity and heat capacity;
  - new heating_rate function (energy balance: convection + radiation);
  - oxidation_rate uses the gas and the particle temperature;
  - constant gas composition; new states: X_C, O2 taken in, CO2 released, T_p;
  - burnout at X_C = 1 handled with a solver event and a second solve (heating only);
  - new time unit and a time grid that is denser at the start.
- Generated tbm_oxidation_v2.npz (40 train / 10 test) and checked it
  (balance exact, T_p from 300 K to the gas temperature).
- Plotted all training trajectories (gas_solid/analysis/plot_data.py).
- New training script gas_solid/training/train_v2.py: particle temperature fed in
  from the data at every solver step, with the elemental conservation penalty.
- Trained without penalty and with penalty (weight 1).
- New plot script gas_solid/analysis/plot_predictions_v2.py and plotted the predictions.

## 2026-12-06

- Added an option in `train_v2.py` to give the constant conditions (gas temperature,
  pressure, O2 fraction, velocity) to the model as extra inputs, and trained with it
  (`v2_inputs_penalty_1`).
- Added an option to use the heating progress θ = (T_p − T_p0)/(T_gas − T_p0) as the
  temperature input instead of the scaled particle temperature, and trained with it
  (`v2_theta_penalty_1`).
- Added an optional smooth switch that multiplies the rates and stops the reaction
  when the carbon is used up (X_C → 1), and trained with it (`v2_theta_gate_1`).
- Updated `plot_predictions_v2.py` to handle the new options, and plotted the runs.
- Fixed a bug in `plot_predictions_v2.py`: it did not read the temperature input
  setting from the saved run, so θ runs were plotted with the wrong input.