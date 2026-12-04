import numpy as np
from scipy.optimize import brentq, curve_fit

R = 8.31446
F = 96485.33
EPS0 = 8.85419e-12
EPSR = 78.3
M_MO = 327.33
D_DOSE = 1.0
PKA_BASE = 3.47
PHPZC = 7.10
PSI_CAP = 0.075
C_STERN = 0.20
X_ADS = 1.0e-9
X_SHEAR = 0.5e-9
ETA_H = 0.20
QMAX_REF = 79.49
BR_REF = 0.108
DH_AFF = 8705.0

def alpha_minus(pH, pKa=PKA_BASE):
    return 1.0 / (1.0 + 10.0 ** (pKa - pH))

def solve_electrostatics(pH, I_nacl, T=298.15):
    I_tot = I_nacl + 10.0 ** (-pH) + 10.0 ** (pH - 14.0)
    psi_N = (2.303 * R * T / F) * (PHPZC - pH)
    psi_0 = PSI_CAP * np.tanh(psi_N / PSI_CAP)
    kappa = np.sqrt((2.0 * F**2 * (1000.0 * I_tot)) / (EPSR * EPS0 * R * T))
    pref = np.sqrt(8.0 * EPSR * EPS0 * R * T * (1000.0 * I_tot))
    def residual(psi_d):
        sigma_stern = C_STERN * (psi_0 - psi_d)
        sigma_gc = pref * np.sinh((F * psi_d) / (2.0 * R * T))
        return sigma_stern - sigma_gc
    psi_d = brentq(residual, -0.5, 0.5)
    t_d = np.tanh((F * psi_d) / (4.0 * R * T))
    psi_ads = (4.0 * R * T / F) * np.arctanh(t_d * np.exp(-kappa * X_ADS))
    zeta = (4.0 * R * T / F) * np.arctanh(t_d * np.exp(-kappa * X_SHEAR))
    return psi_0, psi_d, psi_ads, zeta, 1.0 / kappa

def effective_b(pH, I_nacl, T=298.15, pKa=PKA_BASE):
    def H_factor(ph_val, i_val, t_val):
        _, _, psi_ads, _, _ = solve_electrostatics(ph_val, i_val, t_val)
        a_m = alpha_minus(ph_val, pKa)
        enrichment = np.exp(-(-1.0) * F * psi_ads / (R * t_val))
        return a_m * enrichment + ETA_H * (1.0 - a_m)
    H_state = H_factor(pH, I_nacl, T)
    H_ref = H_factor(6.0, 0.010, T)
    temp_scale = np.exp(-(DH_AFF / R) * (1.0 / T - 1.0 / 298.15))
    return BR_REF * temp_scale * (H_state / H_ref)

def solve_batch_ce(C0, b_val, qmax=QMAX_REF, D=D_DOSE):
    def mb_res(Ce):
        qe = (qmax * b_val * Ce) / (1.0 + b_val * Ce)
        return Ce + D * qe - C0
    Ce = brentq(mb_res, 0.0, C0, xtol=1e-12)
    qe = (C0 - Ce) / D
    return Ce, qe

def generate_datasets(seed=42):
    rng = np.random.default_rng(seed)
    c0_grid = np.linspace(10.0, 200.0, 13)
    temps = [298.15, 308.15, 318.15, 328.15]
    iso_records = []
    for T in temps:
        b_T = effective_b(6.0, 0.010, T)
        for C0 in c0_grid:
            Ce_true, _ = solve_batch_ce(C0, b_T)
            sd = 0.0275 * max(Ce_true, 1.0)
            for rep in range(3):
                Ce_obs = max(0.0, Ce_true + rng.normal(0.0, sd))
                qe_obs = (C0 - Ce_obs) / D_DOSE
                iso_records.append((T, C0, Ce_obs, qe_obs))
    return np.array(iso_records)

if __name__ == "__main__":
    data = generate_datasets(seed=42)
    print(f"Generated {len(data)} multi-temperature equilibrium rows successfully.")
