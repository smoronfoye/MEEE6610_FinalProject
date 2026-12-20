"""Lyapunov-based adaptive plasma-current control and online estimation (Heating model).

Author: om2425 (Oluwaseyi Moronfoye).
The controller design follows standard adaptive-control texts (Ioannou & Sun, "Robust Adaptive
Control"; Slotine & Li, "Applied Nonlinear Control"); the code is original.

Reduced model (Heating model in controller form):
    dIp/dt = g0 [ u + theta^T phi(z) ] + d(t),     u = V_loop  (virtual input)
    phi(z) = [ Ip/1e5, P_NBI Ip/1e11, 1, P_NBI/1e6 ]
theta collects the resistive terms; g0 = 1/L_p is the control effectiveness identified offline.

Controller (certainty equivalence + feedback linearisation)
    e      = Ip - Ip_ref
    u      = (1/g0) (dIp_ref/dt - k e) - theta_hat^T phi
    closed loop:  de/dt = -k e + g0 theta_tilde^T phi + d,   theta_tilde = theta - theta_hat
Lyapunov function V = e^2/2 + (g0/2) theta_tilde^T Gamma^{-1} theta_tilde
Adaptive law  dtheta_hat/dt = Gamma (phi e - sigma (theta_hat - theta_0)), then projection onto a
box (sigma-modification and projection keep the estimates bounded with a disturbance).

Online estimator on measured data (series-parallel observer)
    dIp_hat/dt = -a_m (Ip_hat - Ip) + g0 [ V_loop + theta_hat^T phi ]
    dtheta_hat/dt = -Gamma phi (Ip_hat - Ip)          =>  dV/dt = -a_m eps^2 <= 0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IP_S, P_S = 1e5, 1e6


def regressor(ip, p_nbi):
    """Controller regressor phi = [Ip_s, p Ip_s, 1, p] (Ip_s = Ip/1e5, p = P_NBI/1e6)."""
    ip_s, p = np.asarray(ip) / IP_S, np.asarray(p_nbi) / P_S
    return np.stack([ip_s, p * ip_s, np.ones_like(ip_s), p], -1)


@dataclass
class NominalModel:
    """Controller's nominal model: g0 [A/(V s)] and theta0 (volts per regressor unit)."""

    g0: float
    theta0: np.ndarray

    @classmethod
    def from_A1(cls, W: np.ndarray) -> "NominalModel":
        """Convert the Heating-model fit to controller form.

        A1: dIp/dt / 1e5 = W0 V + W1 Ip_s + W2 + W3 p + W4 p Ip_s
          = (1e5 W0) [V + (W1 Ip_s + W4 p Ip_s + W2 + W3 p)/W0] / 1e5
        => g0 = 1e5 W0, theta0 = [W1, W4, W2, W3] / W0.
        """
        a = W[0]
        g0 = a * IP_S
        theta0 = np.array([W[1], W[4], W[2], W[3]]) / a
        return cls(g0=g0, theta0=theta0)


class PIDController:
    """Discrete PID on e = Ip_ref - Ip with a filtered derivative and anti-windup.

    __call__(t, ip, ip_ref, dip_ref, p_nbi) -> u [V], called every dt = 0.25 ms.
    Pseudo-code: de = low-pass of (e - e_prev)/dt;  u = clip(kp e + ki int(e) + kd de, +-u_max);
                 integrate e only when not saturated or when integrating would unwind saturation.
    """

    name = "PID"

    def __init__(self, kp, ki, kd=0.0, u_max=10.0, dt=2.5e-4, tau_d=1e-3):
        """Store gains/limits and reset the internal state."""
        self.kp, self.ki, self.kd, self.u_max, self.dt, self.tau_d = kp, ki, kd, u_max, dt, tau_d
        self.reset()

    def reset(self, *_):
        """Reset the controller state before a new shot (integrator / parameter estimates)."""
        self.i, self.e_prev, self.de = 0.0, None, 0.0

    def __call__(self, t, ip, ip_ref, dip_ref, p_nbi):
        """One control step. Input: time t [s], Ip and Ip_ref [A], dIp_ref/dt [A/s], P_NBI [W]. Output: loop voltage u [V] (see class pseudo-code)."""
        e = ip_ref - ip
        if self.e_prev is not None:                       # filtered derivative
            a = self.dt / (self.tau_d + self.dt)
            self.de = (1 - a) * self.de + a * (e - self.e_prev) / self.dt
        self.e_prev = e
        u_unsat = self.kp * e + self.ki * self.i + self.kd * self.de
        u = float(np.clip(u_unsat, -self.u_max, self.u_max))
        if u == u_unsat or np.sign(e) != np.sign(u_unsat):  # conditional-integration anti-windup
            self.i += e * self.dt
        return u


class CEController:
    """Certainty-equivalence feedback-linearising controller; adaptive if any Gamma > 0.

    Fixed-parameter controller: gamma = None (theta_hat = theta0 always).
    __call__(t, ip, ip_ref, dip_ref, p_nbi) -> u [V].
    Pseudo-code each step:
        e = Ip - Ip_ref;  phi = regressor(Ip, P_NBI)
        u = clip((dIp_ref/dt - k e)/g0 - theta_hat^T phi, +-u_max)
        if adaptive and not saturated:
            theta_hat += dt Gamma (phi e/1e5 - sigma (theta_hat - theta0));  clip to the box
    """

    def __init__(self, nominal: NominalModel, k=100.0, gamma=None, sigma=0.0, u_max=10.0,
                 dt=2.5e-4, theta_box=None, name=None):
        """Store gains/limits and reset the internal state."""
        self.nom, self.k, self.u_max, self.dt = nominal, k, u_max, dt
        self.gamma = np.zeros(4) if gamma is None else np.asarray(gamma, float)
        self.sigma = sigma
        self.box = theta_box
        self.adaptive = bool(np.any(self.gamma > 0))
        self.name = name or ("Adaptive (Lyapunov)" if self.adaptive else "Fixed-parameter")
        self.reset()

    def reset(self, theta_init=None):
        """Reset the controller state before a new shot (integrator / parameter estimates)."""
        self.theta = self.nom.theta0.copy() if theta_init is None else np.array(theta_init, float)
        self.history = []

    def __call__(self, t, ip, ip_ref, dip_ref, p_nbi):
        """One control step. Input: time t [s], Ip and Ip_ref [A], dIp_ref/dt [A/s], P_NBI [W]. Output: loop voltage u [V] (see class pseudo-code)."""
        e = ip - ip_ref
        phi = regressor(ip, p_nbi)
        u_des = (dip_ref - self.k * e) / self.nom.g0 - self.theta @ phi
        u = float(np.clip(u_des, -self.u_max, self.u_max))
        if self.adaptive:
            # e in units of 1e5 A keeps Gamma well scaled; freeze adaptation while saturated
            if u == u_des:
                dth = self.gamma * (phi * e / IP_S - self.sigma * (self.theta - self.nom.theta0))
                self.theta = self.theta + self.dt * dth
                if self.box is not None:
                    self.theta = np.clip(self.theta, self.box[0], self.box[1])
            self.history.append(self.theta.copy())
        return u


def lyapunov_observer(ip, base_rate, phi, w0, gamma, active, a_m=200.0, sigma=0.0, dt=2.5e-4):
    """Series-parallel adaptive observer (causal), in units of 1e5 A.

    Input : measured ip (T,) [A]; known part of dIp_s/dt base_rate (T,); regressors phi (T, p);
            initial estimate w0 (p,); gains gamma (p,); active (T,) bool; observer pole a_m;
            sigma-modification sigma; sample time dt.
    Output: w_hat (T, p); w_hat[i] uses data up to sample i only.
    Model:  dIp_s/dt = base_rate(t) + w^T phi(t)
    Pseudo-code each sample i:
        store w_hat[i] = w
        if not active: reset observer state x = Ip_s[i]; continue
        eps = x - Ip_s[i]
        x  += dt (-a_m eps + base_rate[i] + w^T phi[i])
        w  += dt Gamma (-phi[i] eps - sigma (w - w0))
    """
    n, p = phi.shape
    ip_s = np.nan_to_num(np.asarray(ip, float) / IP_S)
    base_rate = np.nan_to_num(base_rate)
    phi = np.nan_to_num(phi)
    gamma = np.asarray(gamma, float)
    w = np.array(w0, float)
    x = ip_s[0]
    W = np.empty((n, p))
    for i in range(n):
        W[i] = w
        if not active[i]:
            x = ip_s[i]
            continue
        eps = x - ip_s[i]
        x += dt * (-a_m * eps + base_rate[i] + w @ phi[i])
        w = w + dt * gamma * (-phi[i] * eps - sigma * (w - w0))
    return W
