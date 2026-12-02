import cantera as ct
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from pathlib import Path

# constants
R = 8.314462618        # J/(mol K)
M_O2 = 0.032           # kg/mol
M_C = 0.012            # kg/mol
SIGMA = 5.670374e-8    # W/(m2 K4), Stefan-Boltzmann constant

settings = {
    # parameter ranges
    "T_range" : (600, 3000),          #K
    "P_range" : (0.1e5, 10e5),            #Pa (0.1-10) bar
    "U_range" : (0.1, 150),           #m/s
    "x_o2_range" : (0.05, 0.30),    #mole fraction o2, rest n2
    "alpha_range" : (0.5, 0.5),       #alpha

    # fixed values
    "d_p": 0.01,                        # m, particle diameter. ASSUMPTION
    "d_pore": 500e-9,                   # m, mean pore size 
    "rho_coke": 1200.0,                 # kg/m3, coke density 
    "porosity": 0.30,                   # particle porosity 
    "tortuosity": 5.0,                  # pore tortuosity
    "cp_coke": 1300.0,                  # J/(kg K), heat capacity. ASSUMPTION
    "emissivity": 0.9,                  # ASSUMPTION
    "T_p0": 300.0,                      # K, initial particle temperature
 
    # oxidation kinetics C + O2 -> CO2
    "A_ox": 4.8e9,                      # A 
    "TA_ox": 16731.0,                   # K, activation temperature
    "n_ox": 0.59,                       # reaction order in O2
 
}

# gas properties
gas = ct.Solution("gri30.yaml")
def gas_properties(T, P, x_O2, x_CO2):

    gas.TPX = T, P, {"O2": x_O2, "CO2": x_CO2, "N2": 1 - x_O2 - x_CO2}

    rho = gas.density
    mu = gas.viscosity
    D_O2 = gas.mix_diff_coeffs[gas.species_index("O2")]
    k_gas = gas.thermal_conductivity 
    cp_gas = gas.cp_mass

    return rho, mu, D_O2, k_gas, cp_gas

# beta calculation
def boundary_layer(rho, mu, D_O2, U, d_p, alpha):

    Re = (rho*U*d_p)/mu
    Sc = mu / (rho*D_O2)
    Sh = 0.357/(1-alpha)*Re**0.641*Sc**(1/3)
    beta = (Sh*D_O2)/d_p

    return beta

# how fast the particle heats up (energy balance, no heat of reaction)
def heating_rate(T_gas, T_p, P, x_O2, x_CO2, U, alpha, settings):

    d_p = settings["d_p"]

    # gas properties at the gas temperature
    rho, mu, D_O2, k_gas, cp_gas = gas_properties(T_gas, P, x_O2, x_CO2)

    # heat transfer coefficient: the heat counterpart of the Sherwood correlation
    Re = rho * U * d_p / mu
    Pr = mu * cp_gas / k_gas
    Nu = 0.357 / (1 - alpha) * Re**0.641 * Pr**(1/3)
    h = Nu * k_gas / d_p

    # heat flowing into the particle
    A = np.pi * d_p**2                                                 # surface, m2
    Q_conv = h * A * (T_gas - T_p)                                     # convection, W
    Q_rad = settings["emissivity"] * SIGMA * A * (T_gas**4 - T_p**4)   # radiation, W

    # heat needed per degree: particle mass x heat capacity
    m_p = settings["rho_coke"] * np.pi / 6 * d_p**3                    # kg
    return (Q_conv + Q_rad) / (m_p * settings["cp_coke"])              # K/s

# oxygen diffusing into the pores
def pores(T_p, T_gas, P, x_O2, D_O2, settings): 

    # Knudsen diffusion, inside the pores -> particle temperature
    D_K = settings["d_pore"] / 3 * np.sqrt((8*R*T_p) / (np.pi*M_O2)) 

    # Effective diffusion: Knudsen and bulk in series, reduced by the pore structure
    D_eff = settings["porosity"] / settings["tortuosity"] / ((1/D_K) + (1/D_O2))

    # Rate constant (per m3 of particle, mol units) -> particle temperature
    n = settings["n_ox"]
    k_i = settings["A_ox"] * np.exp(-settings["TA_ox"]/T_p) * 1000**(1 - n)

    # O2 concentration in the bulk gas -> gas temperature
    c = (x_O2 * P) / (R*T_gas) 

    # Thiele Modulus
    phi = (settings["d_p"]/2) * np.sqrt((n+1)/2 * k_i * c**(n-1) / D_eff)

    # Effectiveness factor
    if phi < 1e-3:
        eta = 1 - phi**2 / 15
    else:
        eta = (3/ phi)*(1/np.tanh(phi) - 1/phi)

    return eta, k_i, c


# Oxidation rate
def oxidation_rate(T_gas, T_p, P, x_O2, x_CO2, U, alpha, settings):
    n = settings["n_ox"]
    d_p = settings["d_p"]
    rho, mu, D_O2, k_gas, cp_gas = gas_properties(T_gas, P, x_O2, x_CO2) 
    beta = boundary_layer(rho, mu, D_O2, U, d_p, alpha)
    eta, k_i, c = pores(T_p, T_gas, P, x_O2, D_O2, settings)

    V_p = np.pi/6 * d_p**3
    resistence_bl = 1/(beta*np.pi*d_p**2*c**(1-n))
    resistence_chem = 1/(eta*k_i*V_p)
    k_eff = 1/(resistence_bl + resistence_chem)
    rate = k_eff*c**(n)

    return rate

# amount of gas
def amounts(T, P, alpha, settings):

    # particle volume
    V_p = np.pi/6 * settings["d_p"]**3

    # gas volume
    V_gas = V_p*(1-alpha) / alpha

    # moles of gas
    n_gas = P*V_gas / (R*T)

    # moles carbom
    n_C = settings["rho_coke"] * V_p / M_C

    return n_gas, n_C

# rate of change while the particle burns
# state: X_C, O2 taken in, CO2 released (both per mole of starting carbon), T_p
def rhs(t, y, T_gas, P, x_O2, U, alpha, n_C0, settings):

    X_C, O2_in, CO2_out, T_p = y

    # how fast the particle heats up; the gas stays constant, so no CO2 in it
    dT_p = heating_rate(T_gas, T_p, P, x_O2, 0.0, U, alpha, settings)

    # burning rate at the particle's temperature, mol/s
    rate = oxidation_rate(T_gas, T_p, P, x_O2, 0.0, U, alpha, settings)

    # each burned carbon atom takes one O2 and releases one CO2
    return [rate / n_C0, rate / n_C0, rate / n_C0, dT_p]


# rate of change after burnout: no more burning, only heating
def rhs_burned_out(t, y, T_gas, P, x_O2, U, alpha, n_C0, settings):
    dT_p = heating_rate(T_gas, y[3], P, x_O2, 0.0, U, alpha, settings)
    return [0.0, 0.0, 0.0, dT_p]


# event: crosses zero when all carbon has burned (X_C = 1), so the solver stops there
def burned_out(t, y, *args):
    return y[0] - 1.0
burned_out.terminal = True     # stop the solver at this point
burned_out.direction = 1       # only when X_C goes up through 1

# one particle over time, on a dimensionless time grid tau
def simulate(T_gas, P, x_O2, U, alpha, tau, settings):

    # moles of carbon at the start
    _, n_C0 = amounts(T_gas, P, alpha, settings)

    # this particle's time unit: time to burn all carbon if it were already at gas temperature
    rate_hot = oxidation_rate(T_gas, T_gas, P, x_O2, 0.0, U, alpha, settings)
    t_ref = n_C0 / rate_hot
    t = tau * t_ref

    args = (T_gas, P, x_O2, U, alpha, n_C0, settings)

    # phase 1: burning and heating, until all carbon is gone
    y0 = [0.0, 0.0, 0.0, settings["T_p0"]]
    sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, args=args, events=burned_out,
                    method="LSODA", rtol=1e-8, atol=1e-10)
    states = sol.y.T

    # phase 2: if it burned out before the end, continue with heating only
    remaining = t[len(sol.t):]                    # time points phase 1 didn't reach
    if len(remaining) > 0:
        t_burnout = sol.t_events[0][0]            # when X_C reached 1
        y_burnout = sol.y_events[0][0].copy()     # the state at that moment
        y_burnout[:3] = 1.0                       # exactly 1, not 0.9999999
        sol2 = solve_ivp(rhs_burned_out, (t_burnout, t[-1]), y_burnout, t_eval=remaining,
                         args=args, method="LSODA", rtol=1e-8, atol=1e-10)
        states = np.vstack([states, sol2.y.T])    # glue both phases together

    return states, t_ref

# random sets of conditions from the ranges in settings
def sample_conditions(n, rng, settings):
    T = rng.uniform(*settings["T_range"], n)
    P = rng.uniform(*settings["P_range"], n)
    x_O2 = rng.uniform(*settings["x_o2_range"], n)
    U = rng.uniform(*settings["U_range"], n)
    alpha = rng.uniform(*settings["alpha_range"], n)

    #one row per trajectory, one col per condition
    return np.column_stack([T, P, x_O2, U, alpha])

# simulate n particles with random conditions
def generate(n, rng, tau, settings, label):

    conditions = sample_conditions(n, rng, settings)

    # one trajectory per particle
    states = np.empty((n, len(tau), 3))     # (particles, time points, 3 states)
    t_refs = np.empty(n)                    # each particle's time unit
    ratios = np.empty(n)                    # NEW: moles of gas / moles of carbon

    for i in range(n):
        T, P, x_O2_0, U, alpha = conditions[i]
        states[i], t_refs[i] = simulate(T, P, x_O2_0, U, alpha, tau, settings)
        n_gas, n_C0 = amounts(T, P, alpha, settings)
        ratios[i] = n_gas / n_C0
        print(f"{label} {i + 1}/{n}  T = {T:.0f} K  t_ref = {t_refs[i]:.2e} s")

    return conditions, states, t_refs, ratios              # NEW: also return ratios

# --- generate the dataset ---
rng = np.random.default_rng(0)               # fixed seed: same data every run
tau = np.linspace(0, 5, 50)                  # dimensionless time grid

cond_train, states_train, tref_train, ratio_train = generate(40, rng, tau, settings, "train")
cond_test, states_test, tref_test, ratio_test = generate(10, rng, tau, settings, "test")

# --- save in the format train.py reads ---
out = Path("gas_solid/data/generated/tbm_oxidation_v1.npz")
out.parent.mkdir(parents=True, exist_ok=True) 

np.savez(
    out,
    # the five arrays train.py needs
    t=tau,
    train_states=states_train,
    test_states=states_test,
    train_T=cond_train[:, 0],                    # column 0 = temperature
    test_T=cond_test[:, 0],
    # extra information, ignored by train.py
    train_conditions=cond_train,
    test_conditions=cond_test,
    train_t_ref=tref_train,
    test_t_ref=tref_test,
    train_gas_to_carbon=ratio_train,
    test_gas_to_carbon=ratio_test,
)
print("saved", out)
