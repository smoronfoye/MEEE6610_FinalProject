"""Physics-based reduced circuit models of the MAST plasma current.

Author: om2425 (Oluwaseyi Moronfoye).

Display names vs. names in the code
-----------------------------------
    Coil-circuit model     CircuitModelB(use_nbi=False)            "B: linear circuit"
    Transformer model      TransformerModelAB(use_nbi=True)        "A+B: transformer circuit + NBI"
    Basic model            PlasmaModelA("A0")    loop-voltage model, constant L_p, R_p
    Heating model          PlasmaModelA("A1")    + NBI-dependent resistance
    Heating+Profile model  PlasmaModelA("A2")    + l_i-dependent inductance

Coil-circuit model (benchmark-compliant forecaster)
---------------------------------------------------
For magnetically coupled circuits V = R i + L di/dt (L, R constant over 25 ms),
    di/dt = L^{-1} V - L^{-1} R i,
so every current derivative is linear in all currents and all coil voltages. With state
x = [I_sol, I_coil(10), I_p] and input V = coil voltages [P1, P2, P4, P5]:
    coil rows  : dx_c/dt = A_c x + B_c V + c_c
    plasma row : dIp/dt  = a_p x + b_p V + c_p (+ theta^T [P_NBI, P_NBI Ip])
Coefficients are fitted by ridge regression on measured derivatives; a forecast integrates the
ODE from the last measured state with the known future coil voltages and NBI power.

Transformer model
-----------------
Coil rows as above, plasma row in transformer form (flux linkage psi = sum M_pj I_j + L_p I_p):
    dIp/dt = m^T dx_c/dt - r Ip + c0 + beta1 P_NBI + beta2 P_NBI Ip,   m_j = -M_pj / L_p

Loop-voltage models (controller models)
---------------------------------------
    L_p dIp/dt = V_loop - R_p Ip  =>  dIp/dt = W^T phi(V_loop, Ip, P_NBI, l_i)
V_loop is measured by the central-column flux loop. Its future values are not a benchmark input,
so these models are evaluated with the measured loop voltage over the horizon.
"""

from __future__ import annotations

import numpy as np

from ipctrl.data.preprocess import DT, ShotData
from ipctrl.eval.windows import N_OUT
from ipctrl.models.common import IDX_IP, N_V, N_X, actuators, gather, last_input, split_outputs, state, state_dot

X_SCALE = 1e5   # A
V_SCALE = 1e3   # V
P_SCALE = 1e6   # W


def _ridge(F, y, lam):
    """Ridge regression with column scaling.

    Input : F (n, p) features, y (n, q) targets, lam relative regularisation.
    Output: W (p, q) with y ~ F W.
    Pseudo-code: s = RMS of each column; Fs = F / s; A = Fs^T Fs;
                 W = (A + lam * tr(A)/p * I)^-1 Fs^T y, then undo the scaling.
    """
    s = np.sqrt((F ** 2).mean(0)) + 1e-12
    Fs = F / s
    A = Fs.T @ Fs
    reg = lam * np.trace(A) / A.shape[0]
    reg_m = reg * np.eye(A.shape[0])
    return np.linalg.solve(A + reg_m, Fs.T @ y) / s[:, None]


class CircuitModelB:
    """Coil-circuit model: coupled coil-plasma circuits identified from data."""

    # PF coils with no measured supply voltage (P3): their current is not driven by a known
    # input, so the model holds them at the last measured value.
    UNDRIVEN = ("P3",)

    def __init__(self, use_nbi: bool = True, lam: float = 1e-6, sub: int = 2):
        """Store hyper-parameters (ridge lam, regressor sub-sampling) and set the model's display name."""
        self.use_nbi, self.lam, self.sub = use_nbi, lam, sub
        self.name = "B: circuit + NBI" if use_nbi else "B: linear circuit"

    # features ---------------------------------------------------------------
    def _coil_feats(self, x, V):
        """Coil-row regressors [x, V, 1] (scaled).  Input: x (n, 12), V (n, 4)."""
        return np.column_stack([x / X_SCALE, V / V_SCALE, np.ones(len(x))])

    def _plasma_feats(self, x, V, P):
        """Plasma-row regressors [x, V, 1 (, P, P Ip)] (scaled)."""
        cols = [x / X_SCALE, V / V_SCALE, np.ones(len(x))]
        if self.use_nbi:
            p = P / P_SCALE
            cols += [p, p * x[:, IDX_IP] / X_SCALE]
        return np.column_stack(cols)

    # fit --------------------------------------------------------------------
    def fit(self, shots, windows=None):
        """Identify the circuit matrices from training shots.

        Input : list of ShotData (windows unused).   Output: self (A, B, c filled in).
        Pseudo-code:
            for each shot, every 2nd sample with finite data:
                coil rows  : features [x, V, 1]           target dx_c/dt
                plasma row : (plasma phase only) [x, V, 1, ...]  target dIp/dt
            Wc, Wp = ridge fits; P3 rows set to zero (held); build A, B, c
        """
        Fc, Yc, Fp, Yp = [], [], [], []
        for sd in shots:
            x, xd, u = state(sd), state_dot(sd), actuators(sd)
            V, P = u[:, :N_V], u[:, N_V]
            idx = np.arange(0, len(x), self.sub)
            ok = np.isfinite(x[idx]).all(1) & np.isfinite(xd[idx]).all(1) & np.isfinite(V[idx]).all(1)
            i = idx[ok]
            Fc.append(self._coil_feats(x[i], V[i]))
            Yc.append(xd[i, :IDX_IP] / X_SCALE)
            j = i[sd.mask_plasma[i]]
            Fp.append(self._plasma_feats(x[j], V[j], P[j]))
            Yp.append(xd[j, IDX_IP:] / X_SCALE)
        Fc, Yc, Fp, Yp = map(np.concatenate, (Fc, Yc, Fp, Yp))
        names = list(shots[0].coil_names)
        self.held = [1 + i for i, n in enumerate(names) if n.startswith(self.UNDRIVEN)]
        self.Wc = _ridge(Fc, Yc, self.lam)            # (n_feat_c, 11)
        self.Wp = _ridge(Fp, Yp, self.lam)            # (n_feat_p, 1)
        self.n_train = (len(Fc), len(Fp))
        self._prepare()
        return self

    def _prepare(self):
        """Assemble xdot_s = A x_s + B v_s + c (scaled units) and choose the Euler sub-step.

        The number of sub-steps per 0.25 ms sample keeps |lambda_max| * h <= 0.5 for stability.
        """
        A = np.zeros((N_X, N_X))
        B = np.zeros((N_X, N_V))
        c = np.zeros(N_X)
        A[:IDX_IP] = self.Wc[:N_X].T
        B[:IDX_IP] = self.Wc[N_X:N_X + N_V].T
        c[:IDX_IP] = self.Wc[N_X + N_V]
        A[IDX_IP] = self.Wp[:N_X, 0]
        B[IDX_IP] = self.Wp[N_X:N_X + N_V, 0]
        c[IDX_IP] = self.Wp[N_X + N_V, 0]
        for i in getattr(self, "held", []):
            A[i], B[i], c[i] = 0.0, 0.0, 0.0
        self.A, self.B, self.c = A, B, c
        self.e_p = self.Wp[N_X + N_V + 1:, 0] if self.use_nbi else np.zeros(2)
        lam = np.linalg.eigvals(A)
        self.eig = lam
        self.n_sub = int(np.ceil(np.max(np.abs(lam)) * DT / 0.5)) if lam.size else 1
        self.n_sub = max(1, min(self.n_sub, 50))

    # forecast ---------------------------------------------------------------
    def simulate(self, x0, V, P):
        """Integrate the circuit ODE.

        Input : x0 (n, 12) [A]; V (n, T, 4) [V]; P (n, T) [W].
        Output: states (n, T, 12) [A] after each 0.25 ms step.
        Pseudo-code: x = x0; for each step t: for n_sub Euler sub-steps: x += h (A x + B v_t + c).
        """
        n, T = V.shape[:2]
        xs = x0 / X_SCALE
        out = np.empty((n, T, N_X))
        h = DT / self.n_sub
        for t in range(T):
            v = np.nan_to_num(V[:, t] / V_SCALE)
            p = np.nan_to_num(P[:, t] / P_SCALE)
            for _ in range(self.n_sub):
                xd = xs @ self.A.T + v @ self.B.T + self.c
                xd[:, IDX_IP] += self.e_p[0] * p + self.e_p[1] * p * xs[:, IDX_IP]
                xs = xs + h * xd
            out[:, t] = xs
        return out * X_SCALE

    def predict(self, sd: ShotData, ks):
        """25 ms forecasts for the windows ks from x(k-1) and the known future actuators."""
        u = actuators(sd)
        # inputs applied over steps k-1 ... k+N_OUT-2 (zero-order hold)
        V = gather(u[:, :N_V], ks, -1, N_OUT - 1)
        P = gather(u[:, N_V], ks, -1, N_OUT - 1)
        return split_outputs(self.simulate(last_input(sd, ks), V, P))


class TransformerModelAB(CircuitModelB):
    """Transformer model: coil rows of the coil-circuit model + transformer plasma equation.

        dIp/dt = m^T dx_c/dt - r Ip + c0 + beta1 P_NBI + beta2 P_NBI Ip
    (code names: self.m, self.r (stored with sign, so the term is + r Ip), self.c0, self.th).
    The plasma current responds to the rate of change of the solenoid and PF coil currents,
    which the coil rows forecast from the coil voltages.
    """

    def __init__(self, use_nbi: bool = True, lam: float = 1e-6, sub: int = 2):
        """Store hyper-parameters (ridge lam, regressor sub-sampling) and set the model's display name."""
        super().__init__(use_nbi, lam, sub)
        self.name = "A+B: transformer circuit" + (" + NBI" if use_nbi else "")

    def _tp_feats(self, xd_c, ip, P):
        """Transformer-row regressors [dx_c/dt, Ip, 1 (, P, P Ip)] (scaled)."""
        cols = [xd_c / X_SCALE, ip[:, None] / X_SCALE, np.ones((len(ip), 1))]
        if self.use_nbi:
            p = (P / P_SCALE)[:, None]
            cols += [p, p * ip[:, None] / X_SCALE]
        return np.column_stack(cols)

    def fit(self, shots, windows=None):
        """Fit the coil rows (parent class), then the transformer plasma row.

        Pseudo-code: on plasma-phase samples, regress dIp/dt on
                     [measured dx_c/dt, Ip, 1, P_NBI, P_NBI Ip] -> m, r, c0, beta.
        """
        super().fit(shots, windows)       # coil rows (and an unused state-space plasma row)
        F, Y = [], []
        for sd in shots:
            x, xd, P = state(sd), state_dot(sd), sd.power_nbi
            i = np.arange(0, len(x), self.sub)
            i = i[sd.mask_plasma[i]]
            i = i[np.isfinite(xd[i]).all(1) & np.isfinite(x[i]).all(1)]
            F.append(self._tp_feats(xd[i, :IDX_IP], x[i, IDX_IP], P[i]))
            Y.append(xd[i, IDX_IP] / X_SCALE)
        self.Wt = _ridge(np.concatenate(F), np.concatenate(Y)[:, None], self.lam)[:, 0]
        self.m = self.Wt[:IDX_IP]
        self.r, self.c0 = self.Wt[IDX_IP], self.Wt[IDX_IP + 1]
        self.th = self.Wt[IDX_IP + 2:] if self.use_nbi else np.zeros(2)
        return self

    def simulate(self, x0, V, P):
        """Integrate coil rows and transformer plasma row together.

        Input/Output as CircuitModelB.simulate.
        Pseudo-code: each Euler sub-step:
            dx_c = A_c x + B_c v + c_c
            dIp  = m^T dx_c + r Ip + c0 + beta1 p + beta2 p Ip
            x_c += h dx_c;  Ip += h dIp
        """
        n, T = V.shape[:2]
        xs = x0 / X_SCALE
        out = np.empty((n, T, N_X))
        h = DT / self.n_sub
        Ac, Bc, cc = self.A[:IDX_IP], self.B[:IDX_IP], self.c[:IDX_IP]
        r, c0, t0, t1 = self.r, self.c0, self.th[0], self.th[1]
        for t in range(T):
            v = np.nan_to_num(V[:, t] / V_SCALE)
            p = np.nan_to_num(P[:, t] / P_SCALE)
            for _ in range(self.n_sub):
                xd_c = xs @ Ac.T + v @ Bc.T + cc
                ip = xs[:, IDX_IP]
                dip = xd_c @ self.m + r * ip + c0 + t0 * p + t1 * p * ip
                xs[:, :IDX_IP] += h * xd_c
                xs[:, IDX_IP] += h * dip
            out[:, t] = xs
        return out * X_SCALE


class PlasmaModelA:
    """Loop-voltage models (Basic A0, Heating A1, Heating+Profile A2): dIp/dt = W^T phi."""

    VARIANTS = {
        "A0": "constant L_p, R_p",
        "A1": "+ NBI-dependent resistance",
        "A2": "+ NBI + l_i-dependent inductance",
    }

    def __init__(self, variant: str = "A1", lam: float = 1e-6, sub: int = 2):
        """Store hyper-parameters (ridge lam, regressor sub-sampling) and set the model's display name."""
        self.variant, self.lam, self.sub = variant, lam, sub
        self.name = f"{variant}: plasma circuit ({self.VARIANTS[variant]}), measured V_loop"

    def phi(self, vl, ip, P, li):
        """Regressors of the loop-voltage models.

        Input : V_loop, Ip, P_NBI, l_i arrays of equal shape.   Output: (n, p) with
            A0: [V, Ip_s, 1];  A1: + [p, p Ip_s];  A2: + [V dli, Ip_s dli],  dli = l_i - 1
        (Ip_s = Ip/1e5, p = P_NBI/1e6; the dli terms are the first-order expansion of 1/L_p).
        """
        ip_s, p = ip / X_SCALE, P / P_SCALE
        cols = [vl, ip_s, np.ones_like(vl)]
        if self.variant in ("A1", "A2"):
            cols += [p, p * ip_s]
        if self.variant == "A2":
            dli = li - 1.0
            cols += [vl * dli, ip_s * dli]
        return np.column_stack(cols)

    @staticmethod
    def _li(sd):
        """Internal inductance l_i(t), with invalid/missing values replaced by the shot median."""
        li = sd.eq.get("li", np.full_like(sd.t, np.nan))
        med = np.nanmedian(li) if np.isfinite(li).any() else 1.0
        return np.where(np.isfinite(li) & (li > 0.2) & (li < 3), li, med)

    def fit(self, shots, windows=None):
        """Ridge fit of dIp/dt / 1e5 = W^T phi on plasma-phase samples of the training shots."""
        F, Y = [], []
        for sd in shots:
            i = np.arange(0, len(sd.t), self.sub)
            i = i[sd.mask_plasma[i]]
            ok = np.isfinite(sd.v_loop[i]) & np.isfinite(sd.dip_dt[i]) & np.isfinite(sd.ip[i])
            i = i[ok]
            F.append(self.phi(sd.v_loop[i], sd.ip[i], sd.power_nbi[i], self._li(sd)[i]))
            Y.append(sd.dip_dt[i] / X_SCALE)
        F, Y = np.concatenate(F), np.concatenate(Y)[:, None]
        self.W = _ridge(F, Y, self.lam)[:, 0]
        return self

    def physical_params(self):
        """Nominal L_p [uH], R_p [uOhm] and L/R time [ms] (at P_NBI = 0, l_i = 1).

        From dIp/dt = (1e5 W0) V + W1 Ip:  L_p = 1/(1e5 W0),  R_p = -W1 L_p.
        """
        a, b = self.W[0], self.W[1]
        L = 1.0 / (a * X_SCALE)
        R = -b * L
        return {"L_p_uH": L * 1e6, "R_p_uOhm": R * 1e6, "tau_LR_ms": 1e3 * L / R}

    def simulate(self, ip0, VL, P, LI):
        """Euler integration of dIp/dt = 1e5 W^T phi.  Input: ip0 (n,), VL/P/LI (n, T).  Output: (n, T)."""
        n, T = VL.shape
        ip = ip0.astype(float).copy()
        out = np.empty((n, T))
        for t in range(T):
            f = self.phi(VL[:, t], ip, P[:, t], LI[:, t]) @ self.W
            ip = ip + DT * f * X_SCALE
            out[:, t] = ip
        return out

    def predict(self, sd: ShotData, ks):
        """25 ms Ip forecasts given the measured V_loop, P_NBI and l_i over the horizon."""
        VL = gather(np.nan_to_num(sd.v_loop), ks, -1, N_OUT - 1)
        P = gather(sd.power_nbi, ks, -1, N_OUT - 1)
        LI = gather(self._li(sd), ks, -1, N_OUT - 1)
        return {"ip": self.simulate(sd.ip[ks - 1], VL, P, LI)}
