#!/usr/bin/env python3
"""
Cartpole + Von Karman wind sysid via Prediction Error Method (PEM).

Setup
-----
Plant (linearized cartpole about upright):
    dx/dt = (A0 + dA(theta)) x + (B0 + dB(theta)) u + E d(t)
        theta = (m_c, m_p, l)                  unknown physical parameters
        E     = [0, e_v, 0, e_omega]^T         unknown disturbance direction,
                                               supported only on acceleration rows
        d(t)                                   scalar wind, unit RMS, Von Karman PSD

Method
------
Augment plant state with Von Karman shaping-filter state w (2-dim):
    z = [x; w],   z[k+1] = F(theta, E) z[k] + Gu u[k] + Gx xi[k]
                  y[k]   = H z[k] + v[k]
Run Kalman filter parameterized by Theta = (m_c, m_p, l, e_v, e_omega), accumulate
innovation log-likelihood, optimize over Theta with Nelder-Mead. The RTS smoother
at the optimum returns the MMSE estimate of the wind realization.
"""
import os
import numpy as np
import scipy.linalg as la
from scipy import signal
from scipy.optimize import minimize
from scipy.signal import welch
import matplotlib.pyplot as plt

# ----- Constants -------------------------------------------------------------
g  = 9.81
dt = 0.02
N  = 2500          # 50 s rollout


# ----- 1. Cartpole linearization --------------------------------------------
def cartpole_AB(mc, mp, l):
    """Continuous-time linearization about the upright equilibrium."""
    A = np.array([
        [0., 1., 0.,                 0.],
        [0., 0., -mp*g/mc,           0.],
        [0., 0., 0.,                 1.],
        [0., 0., (mc+mp)*g/(mc*l),   0.],
    ])
    B = np.array([[0.], [1./mc], [0.], [-1./(mc*l)]])
    return A, B


def c2d(A, B, dt):
    """Exact (van Loan) discretization."""
    n = A.shape[0]; m = B.shape[1]
    M = np.zeros((n+m, n+m))
    M[:n, :n] = A; M[:n, n:] = B
    Md = la.expm(M * dt)
    return Md[:n, :n], Md[:n, n:]


# ----- 2. Von Karman shaping filter, normalized to unit output RMS ----------
T_w = 0.40
a, b, c = 0.25*T_w, 1.357*T_w, 0.1987*T_w**2
Aw_c = np.array([[0., 1.], [-1./c, -b/c]])
Bw_c = np.array([[0.], [1./c]])
Cw_c = np.array([[1., a]])
Aw_d_raw, Bw_d_raw, Cw_d, _, _ = signal.cont2discrete(
    (Aw_c, Bw_c, Cw_c, np.array([[0.]])), dt)
P_inf   = la.solve_discrete_lyapunov(Aw_d_raw, Bw_d_raw @ Bw_d_raw.T)
var0    = float((Cw_d @ P_inf @ Cw_d.T).ravel()[0])
Bw_d    = Bw_d_raw / np.sqrt(var0)   # rescale so output RMS = 1
Aw_d    = Aw_d_raw


# ----- 3. Augmented Kalman filter (PEM core) --------------------------------
def kalman_ll(theta, e_v, e_omega, y, u, sig_m, return_smooth=False):
    """
    Run the augmented Kalman filter parameterized by (theta, e_v, e_omega) and
    return the innovations log-likelihood. If return_smooth, also run the RTS
    smoother and return the smoothed augmented state.
    """
    A_c, B_c = cartpole_AB(*theta)
    Ad, Bd   = c2d(A_c, B_c, dt)
    E        = np.array([[0.], [e_v], [0.], [e_omega]])

    nx, nw = 4, 2; nz = nx + nw
    F = np.zeros((nz, nz))
    F[:nx, :nx] = Ad
    F[:nx, nx:] = E @ Cw_d
    F[nx:, nx:] = Aw_d
    Gu = np.zeros(nz); Gu[:nx] = Bd.ravel()
    Gx = np.zeros(nz); Gx[nx:] = Bw_d.ravel()
    Q  = np.outer(Gx, Gx)
    H  = np.zeros((nx, nz)); H[:, :nx] = np.eye(nx)
    R  = sig_m**2 * np.eye(nx)
    I  = np.eye(nz)

    N_ = y.shape[1]
    if return_smooth:
        zu = np.zeros((nz, N_)); Pu = np.zeros((nz, nz, N_))
        zp_arr = np.zeros((nz, N_)); Pp_arr = np.zeros((nz, nz, N_))

    z_prev = np.zeros(nz); z_prev[:nx] = y[:, 0]
    P_prev = np.eye(nz) * 0.5
    P_prev[:nx, :nx] = sig_m**2 * np.eye(nx)
    if return_smooth:
        zu[:, 0] = z_prev; Pu[:, :, 0] = P_prev

    ll = 0.0
    for k in range(N_-1):
        z_pred = F @ z_prev + Gu * u[k]
        P_pred = F @ P_prev @ F.T + Q
        S      = H @ P_pred @ H.T + R
        v_inn  = y[:, k+1] - H @ z_pred

        try:
            Lchol    = np.linalg.cholesky(S)
            v_solved = np.linalg.solve(Lchol, v_inn)
            quad     = v_solved @ v_solved
            logdetS  = 2 * np.sum(np.log(np.diag(Lchol)))
        except np.linalg.LinAlgError:
            return -1e10 if not return_smooth else (-1e10, None)

        ll -= 0.5 * (quad + logdetS)
        Kg     = P_pred @ H.T @ la.solve(S, np.eye(nx))
        z_prev = z_pred + Kg @ v_inn
        P_prev = (I - Kg @ H) @ P_pred

        if return_smooth:
            zp_arr[:, k+1] = z_pred; Pp_arr[:, :, k+1] = P_pred
            zu[:, k+1]     = z_prev; Pu[:, :, k+1]     = P_prev

    if not return_smooth:
        return ll

    # RTS smoother (backward pass)
    zs = zu.copy()
    for k in range(N_-2, -1, -1):
        C = Pu[:, :, k] @ F.T @ la.solve(Pp_arr[:, :, k+1], np.eye(nz))
        zs[:, k] = zu[:, k] + C @ (zs[:, k+1] - zp_arr[:, k+1])
    return ll, zs


# ----- 4. Generate a ground-truth rollout -----------------------------------
theta_true   = np.array([1.00, 0.10, 0.50])     # m_c, m_p, l
theta_nom    = np.array([0.85, 0.13, 0.58])     # initial guess
e_v_true     =  0.15
e_omega_true = -0.35
E_true       = np.array([[0.], [e_v_true], [0.], [e_omega_true]])

A_t, B_t   = cartpole_AB(*theta_true)
Ad_t, Bd_t = c2d(A_t, B_t, dt)

# Wind realization
np.random.seed(42)
xi      = np.random.randn(N)
w_state = np.zeros((2, N))
for k in range(N-1):
    w_state[:, k+1] = (Aw_d @ w_state[:, k:k+1] + Bw_d * xi[k]).ravel()
d = (Cw_d @ w_state).ravel()

# Stabilizing LQR
Q_lqr = np.diag([50., 5., 200., 20.])
R_lqr = np.array([[1.0]])
P_lqr = la.solve_continuous_are(A_t, B_t, Q_lqr, R_lqr)
K_lqr = (la.inv(R_lqr) @ B_t.T @ P_lqr).ravel()

# Excitation: independent of state, breaks closed-loop confounding
np.random.seed(101)
t = np.arange(N) * dt
u_exc = (0.25 * np.sin(2*np.pi*0.40*t)
       + 0.20 * np.sin(2*np.pi*1.00*t)
       + 0.15 * np.sin(2*np.pi*2.10*t)
       + 0.10 * np.sin(2*np.pi*3.70*t)
       + 0.10 * np.random.randn(N))

x = np.zeros((4, N)); u = np.zeros(N)
for k in range(N-1):
    u[k] = float(-K_lqr @ x[:, k] + u_exc[k])
    x[:, k+1] = Ad_t @ x[:, k] + Bd_t.ravel()*u[k] + E_true.ravel()*d[k]
u[-1] = u[-2]

sig_m = 0.005
y = x + sig_m * np.random.randn(*x.shape)
print(f"Rollout: N={N}, T={N*dt}s, state RMS={np.std(x,axis=1).round(3)}")


# ----- 5. Joint PEM ---------------------------------------------------------
def neg_ll(p):
    log_th, e_v, e_om = p[:3], p[3], p[4]
    th = np.exp(log_th)
    if np.any(th < 1e-3) or np.any(th > 100):
        return 1e10
    try:
        return -kalman_ll(th, e_v, e_om, y, u, sig_m)
    except Exception:
        return 1e10

print("\nOptimizing PEM likelihood over (m_c, m_p, l, e_v, e_omega)...")
x0  = np.concatenate([np.log(theta_nom), [0.1, -0.3]])
res = minimize(neg_ll, x0, method='Nelder-Mead',
               options={'xatol': 1e-4, 'fatol': 1e-1, 'maxiter': 1500})
theta_hat = np.exp(res.x[:3])
e_v_hat   = res.x[3]
e_om_hat  = res.x[4]

# Resolve sign degeneracy by convention (E and d can be jointly negated)
_, zs = kalman_ll(theta_hat, e_v_hat, e_om_hat, y, u, sig_m, return_smooth=True)
d_hat = (Cw_d @ zs[4:, :]).ravel()
if np.sign(e_v_hat) != np.sign(e_v_true):
    e_v_hat *= -1; e_om_hat *= -1; d_hat *= -1


# ----- 6. Baseline: assume wrong E (E = B) ----------------------------------
def neg_ll_wrongE(log_th):
    th = np.exp(log_th)
    if np.any(th < 1e-3) or np.any(th > 100):
        return 1e10
    _, Bd = c2d(*cartpole_AB(*th), dt)
    return -kalman_ll(th, Bd[1, 0], Bd[3, 0], y, u, sig_m)
r2 = minimize(neg_ll_wrongE, np.log(theta_nom), method='Nelder-Mead',
              options={'xatol': 1e-4, 'fatol': 1e-1, 'maxiter': 1000})
theta_wrong = np.exp(r2.x)


# ----- 7. Whitening diagnostic for rho = e_omega / e_v ----------------------
# Compute residuals under TRUE A, B (independent of theta sensitivity)
res_data = y[:, 1:] - Ad_t @ y[:, :-1] - Bd_t @ u[:-1][None, :]
r2_, r4_ = res_data[1], res_data[3]
rhos = np.linspace(-6, 2, 200)
auto1 = np.array([
    (np.mean((r4_ - rho * r2_)[:-1] * (r4_ - rho * r2_)[1:])
     / max(np.var(r4_ - rho * r2_), 1e-12))
    for rho in rhos
])
rho_min = rhos[np.argmin(np.abs(auto1))]


# ----- 8. Report ------------------------------------------------------------
def pct(a, b): return 100 * (a - b) / b
print("\n" + "=" * 70)
print(f"{'':14s}{'m_c':>9s}{'m_p':>9s}{'l':>9s}{'e_v':>10s}{'e_omega':>10s}")
print(f"{'true':14s}{theta_true[0]:9.4f}{theta_true[1]:9.4f}{theta_true[2]:9.4f}"
      f"{e_v_true:10.4f}{e_omega_true:10.4f}")
print(f"{'nominal':14s}{theta_nom[0]:9.4f}{theta_nom[1]:9.4f}{theta_nom[2]:9.4f}"
      f"{'---':>10s}{'---':>10s}")
print(f"{'wrong E (=B)':14s}{theta_wrong[0]:9.4f}{theta_wrong[1]:9.4f}{theta_wrong[2]:9.4f}"
      f"{'(=B)':>10s}{'(=B)':>10s}")
print(f"{'joint PEM':14s}{theta_hat[0]:9.4f}{theta_hat[1]:9.4f}{theta_hat[2]:9.4f}"
      f"{e_v_hat:10.4f}{e_om_hat:10.4f}")
print(f"\n%err joint  : mc {pct(theta_hat[0],theta_true[0]):+6.2f}%, "
      f"mp {pct(theta_hat[1],theta_true[1]):+6.2f}%, "
      f"l {pct(theta_hat[2],theta_true[2]):+6.2f}%, "
      f"e_v {pct(e_v_hat,e_v_true):+6.2f}%, "
      f"e_omega {pct(e_om_hat,e_omega_true):+6.2f}%")
print(f"rho true = {e_omega_true/e_v_true:+.4f}, rho PEM = {e_om_hat/e_v_hat:+.4f}, "
      f"rho whitening = {rho_min:+.4f}")
rmse = np.sqrt(np.mean((d - d_hat)**2))
print(f"wind RMSE = {rmse:.4f} (signal RMS = {np.std(d):.4f}, "
      f"relative = {100*rmse/np.std(d):.1f}%)")


# ----- 9. Plots --------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(11, 14))

# Wind reconstruction
m = t < 25
ax[0].plot(t[m], d[m], 'k-', lw=1.6, label=r'true $d(t)$')
ax[0].plot(t[m], d_hat[m], 'r--', lw=1.2, label=r'smoothed $\hat d(t)$')
ax[0].set(xlabel='time [s]', ylabel='wind (unit RMS)',
          title=f'Wind reconstruction (RMSE {rmse:.3f}, '
                f'relative {100*rmse/np.std(d):.0f}%)')
ax[0].legend(); ax[0].grid(alpha=.3)

# Parameter comparison
labels = [r'$m_c$', r'$m_p$', r'$l$', r'$e_v$', r'$e_\omega$']
tv = [*theta_true, e_v_true, e_omega_true]
hv = [*theta_hat,  e_v_hat,  e_om_hat]
xs = np.arange(5); wd = 0.28
ax[1].bar(xs - wd, tv, wd, label='true', color='k')
ax[1].bar(xs,      hv, wd, label='joint PEM', color='C2')
ax[1].bar(np.arange(3) + wd, theta_wrong, wd,
          label='wrong-E baseline (assumes $E{=}B$)', color='C3')
ax[1].set_xticks(xs); ax[1].set_xticklabels(labels)
ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_title('Parameter recovery')
ax[1].legend(); ax[1].grid(alpha=.3, axis='y')

# Whitening diagnostic
ax[2].plot(rhos, auto1, 'b-', lw=1.5)
ax[2].axvline(e_omega_true/e_v_true, color='k', ls='--', label='true $\\rho$')
ax[2].axvline(rho_min, color='r', ls=':', label=r'argmin $|\rho_1|$')
ax[2].axhline(0, color='gray', lw=0.5)
ax[2].set(xlabel=r'$\rho$', ylabel=r'lag-1 autocorr of $r_4-\rho r_2$',
          title=r'Wind direction $\rho$ from whitening: wind-free combination has '
                'zero autocorrelation')
ax[2].legend(); ax[2].grid(alpha=.3)

# PSD
f, Pt = welch(d,     fs=1/dt, nperseg=512)
_, Pe = welch(d_hat, fs=1/dt, nperseg=512)
ax[3].loglog(f[1:], Pt[1:], 'k-',  lw=1.6, label='true wind PSD')
ax[3].loglog(f[1:], Pe[1:], 'r--', lw=1.3, label='estimated wind PSD')
fr = f[(f > 0.7) & (f < 10)]
ax[3].loglog(fr, Pt[5]*(fr/f[5])**(-5/3), 'g:', lw=1.5, label=r'$\propto f^{-5/3}$')
ax[3].set(xlabel='frequency [Hz]', ylabel='PSD',
          title='Spectral fingerprint: true vs recovered wind')
ax[3].legend(); ax[3].grid(alpha=.3, which='both')

plt.tight_layout()
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cartpole_unknown_E.png')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=140, bbox_inches='tight')
print(f"\nSaved figure -> {out_path}")
