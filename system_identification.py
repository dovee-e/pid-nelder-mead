"""
system_identification.py
------------------------
Identifies FOPDT parameters (K, tau, theta) from a step-response CSV
and writes them to  plant_params.txt  for the C optimiser.

Expected CSV format (produced by download_dataset.py or real hardware):
    time_s, heater_pct, temperature_C

Algorithm:
  1. Detect the largest step in the input column.
  2. Detect any subsequent step changes and TRUNCATE the identification
     window at the next step — so only a single clean transient is used.
  3a. If the truncated window is long enough to reach steady state (> 3*tau_0):
       Estimate K from steady-state ratio; fit tau & theta with 2-parameter
       curve_fit on the normalised step response.
  3b. If the window is truncated before steady state:
       Fit K, tau, theta JOINTLY with 3-parameter curve_fit on the absolute
       temperature response — avoiding the bias that would come from using an
       apparent (under-estimated) steady-state to estimate K.
  4. Save plant_params.txt and produce an identification plot.
"""
import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ── FOPDT step-response models ─────────────────────────────────────────────

def fopdt_norm(t_shifted, tau, theta):
    """Normalised FOPDT: K*delta_u = 1, y_0 = 0."""
    return np.where(t_shifted > theta,
                    1.0 - np.exp(-(t_shifted - theta) / tau),
                    0.0)


def make_fopdt_abs(y_0, delta_u):
    """Return an absolute FOPDT function for 3-parameter curve_fit."""
    def fopdt_abs(t_shifted, K, tau, theta):
        return y_0 + K * delta_u * np.where(
            t_shifted > theta,
            1.0 - np.exp(-(t_shifted - theta) / tau),
            0.0)
    return fopdt_abs


def identify(csv_path: str, plot: bool = True):
    # ── Load data ──────────────────────────────────────────────────────────
    print(f"Loading: {csv_path}")
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    t_raw = data[:, 0]
    u_raw = data[:, 1]
    y_raw = data[:, 2]

    # ── Detect primary step (largest |du|) ────────────────────────────────
    du     = np.abs(np.diff(u_raw))
    idx    = int(np.argmax(du))
    t_step = 0.5 * (t_raw[idx] + t_raw[idx + 1])
    delta_u = u_raw[idx + 1] - u_raw[idx]

    if abs(delta_u) < 1e-6:
        raise ValueError("No significant step found in input column.")

    print(f"Primary step at t = {t_step:.1f} s  (delta_u = {delta_u:+.2f})")

    # ── Detect subsequent steps — truncate window there ───────────────────
    # Any change > 10 % of the primary delta that occurs after the step
    future_mask  = np.arange(len(du)) > idx + 3
    big_change   = du > 0.10 * abs(delta_u)
    future_steps = np.where(future_mask & big_change)[0]

    if len(future_steps) > 0:
        truncate_idx = future_steps[0]       # index in diff array
        t_end = t_raw[truncate_idx]          # truncate just before next step
        truncated = True
        print(f"Next step at t = {t_end:.1f} s — identification window truncated there.")
    else:
        t_end = t_raw[-1]
        truncated = False

    # ── Extract post-step segment ─────────────────────────────────────────
    post_mask  = (t_raw > t_step) & (t_raw <= t_end)
    t_post     = t_raw[post_mask]
    y_post     = y_raw[post_mask]
    t_shifted  = t_post - t_step
    window_len = t_end - t_step

    print(f"Identification window: {window_len:.0f} s  ({len(t_post)} samples)")

    # ── y before step ────────────────────────────────────────────────────
    pre_mask = t_raw < t_step
    y_0 = float(np.mean(y_raw[pre_mask][-max(1, int(0.2 * pre_mask.sum())):]))

    # ── Initial parameter guesses from response shape ─────────────────────
    y_rise    = y_post - y_0
    y_frac    = y_rise / (y_rise[-1] if abs(y_rise[-1]) > 1e-6 else 1.0)
    y_frac    = np.clip(y_frac, 0.0, 1.0)

    idx_05    = np.argmax(y_frac >= 0.05)
    theta_0   = float(t_shifted[idx_05]) if idx_05 > 0 else 5.0

    idx_63    = np.argmax(y_frac >= 0.632)
    tau_0     = float(t_shifted[idx_63] - theta_0) if idx_63 > 0 else 60.0
    tau_0     = max(tau_0, 1.0)

    # ── Choose fit strategy ───────────────────────────────────────────────
    if not truncated and window_len > 2.5 * tau_0:
        # ── 2-parameter fit: K from steady state, fit only tau & theta ────
        n_end = max(5, int(0.10 * len(y_post)))
        y_inf = float(np.mean(y_post[-n_end:]))
        K_est = (y_inf - y_0) / delta_u

        print(f"\nSteady-state identification:")
        print(f"  y0    = {y_0:.2f} degC")
        print(f"  y_inf = {y_inf:.2f} degC")
        print(f"  K_est = {K_est:.4f} degC/pct  (from steady-state ratio)")

        y_norm = (y_post - y_0) / (K_est * delta_u)
        y_norm = np.clip(y_norm, -0.1, 1.1)

        popt, pcov = curve_fit(
            fopdt_norm, t_shifted, y_norm,
            p0=[tau_0, theta_0],
            bounds=([0.5, 0.0], [2000.0, 200.0]),
            maxfev=10000,
        )
        tau_hat, theta_hat = popt
        perr = np.sqrt(np.diag(pcov))

        y_fit_norm = fopdt_norm(t_shifted, tau_hat, theta_hat)
        r2 = 1.0 - np.var(y_norm - y_fit_norm) / np.var(y_norm)
        fit_method = "2-param (steady-state K)"

    else:
        # ── 3-parameter joint fit: K, tau, theta simultaneously ───────────
        K_0 = (y_post[-1] - y_0) / delta_u   # lower-bound estimate
        K_0 = max(K_0, 0.1)

        fopdt_abs = make_fopdt_abs(y_0, delta_u)

        popt, pcov = curve_fit(
            fopdt_abs, t_shifted, y_post,
            p0=[K_0, tau_0, theta_0],
            bounds=([0.05, 0.5, 0.0], [10.0, 2000.0, 200.0]),
            maxfev=20000,
        )
        K_est, tau_hat, theta_hat = popt
        perr = np.sqrt(np.diag(pcov))

        y_fit_abs = fopdt_abs(t_shifted, K_est, tau_hat, theta_hat)
        y_norm     = (y_post - y_0) / (K_est * delta_u + 1e-12)
        y_fit_norm = fopdt_norm(t_shifted, tau_hat, theta_hat)
        r2 = 1.0 - np.var(y_post - y_fit_abs) / np.var(y_post - y_0 + 1e-12)
        fit_method = "3-param joint (truncated window)"

        print(f"\nTruncated window — joint K/tau/theta fit:")
        print(f"  y0    = {y_0:.2f} degC  (pre-step mean)")
        print(f"  K_est = {K_est:.4f} degC/pct  (±{perr[0]:.4f})")

    print(f"\nIdentified FOPDT parameters  [{fit_method}]:")
    print(f"  K     = {K_est:.4f}  degC/pct")
    print(f"  tau   = {tau_hat:.2f} s  (±{perr[-2]:.2f})")
    print(f"  theta = {theta_hat:.2f} s  (±{perr[-1]:.2f})")
    print(f"  R2    = {r2:.4f}")

    # ── Save plant_params.txt ──────────────────────────────────────────────
    with open("plant_params.txt", "w") as f:
        f.write(f"K     {K_est:.6f}\n")
        f.write(f"tau   {tau_hat:.4f}\n")
        f.write(f"theta {theta_hat:.4f}\n")
    print("\nPlant parameters saved to: plant_params.txt")
    print("Next step:  make  (or: gcc pid_main.c pid_optimizer.c -o pid_autotuning -lm)")

    # ── Plot ───────────────────────────────────────────────────────────────
    if plot:
        t_fit   = np.linspace(0, t_shifted[-1], 500)
        y_fit   = K_est * delta_u * fopdt_norm(t_fit, tau_hat, theta_hat) + y_0

        fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=False)

        # Panel 1 — full experiment + fit overlay
        ax = axes[0]
        ax2 = ax.twinx()
        ax.plot(t_raw, y_raw, 'b-', linewidth=1.5, label='Measured temp (degC)')
        ax.plot(t_post + 0, y_fit[:len(t_post)], 'r--', linewidth=2,
                label='FOPDT fit (identification window)')
        if truncated:
            ax.axvline(t_end, color='orange', linestyle='--', linewidth=1,
                       label=f'Truncation at t={t_end:.0f} s')
        ax2.step(t_raw, u_raw, 'g-', alpha=0.4, linewidth=1.5, where='post',
                 label='Heater (%)')
        ax.set_ylabel('Temperature (degC)', fontsize=11)
        ax2.set_ylabel('Heater power (%)', fontsize=11, color='g')
        ax.set_title('System Identification — FOPDT Step Response (Real TCLab Data)',
                     fontsize=12, fontweight='bold')
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)

        # Panel 2 — normalised fit quality
        ax = axes[1]
        ax.plot(t_shifted, y_norm, 'b.', markersize=3, label='Measured (normalised)')
        ax.plot(t_fit, fopdt_norm(t_fit, tau_hat, theta_hat), 'r-',
                linewidth=2, label=f'FOPDT fit  (R2={r2:.4f})')
        ax.axvline(theta_hat, color='orange', linestyle='--', linewidth=1.5,
                   label=f'theta = {theta_hat:.1f} s')
        ax.axhline(0.632, color='gray', linestyle=':', linewidth=1)
        ax.text(max(tau_hat + theta_hat + 2, 2), 0.642, '63.2%',
                fontsize=9, color='gray')
        ax.set_xlabel('Time since step (s)', fontsize=11)
        ax.set_ylabel('Normalised output', fontsize=11)
        ax.set_title(
            f'Parameter Fit  |  K={K_est:.3f}  tau={tau_hat:.1f} s  theta={theta_hat:.1f} s'
            + ('  [joint fit — truncated]' if truncated else ''),
            fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.15])

        plt.tight_layout()
        plt.savefig("pid_identification_results.png", dpi=180, bbox_inches='tight')
        print("Identification plot saved: pid_identification_results.png")
        plt.show()

    return K_est, tau_hat, theta_hat


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/step_response_data.csv",
                        help="Path to step-response CSV file")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"ERROR: {args.csv} not found.")
        print("Run:  python download_dataset.py   to fetch the real TCLab dataset.")
        sys.exit(1)

    identify(args.csv, plot=not args.no_plot)
