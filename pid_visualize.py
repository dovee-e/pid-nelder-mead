"""
pid_visualize.py
----------------
Reads C output files and produces a polished 3-panel figure:
  Panel 1 (top):          Step-response comparison — ZN vs Nelder-Mead optimal
  Panel 2 (bottom-left):  Cost convergence history (log scale)
  Panel 3 (bottom-right): Parameter sensitivity analysis

Input files:  optimization_results.txt, zn_response.txt, cost_history.txt
Output:       PID_AutoTuning_Results.png

Usage:
    python pid_visualize.py
    python pid_visualize.py --no-show   # save without opening a window
"""
import argparse
import sys
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker

# ── Must match C optimiser constants in pid_optimizer.h ──────────────────────
T_SIM    = 1500.0
DT       = 0.5
N_STEPS  = 3000
W1, W2, W3 = 0.4, 0.5, 0.1
MAX_DELAY   = 210
U_SAT_MIN, U_SAT_MAX = 0.0, 100.0
N_FILTER = 20.0

# Palette (colourblind-friendly)
C_ZN   = '#D32F2F'   # strong red
C_OPT  = '#1565C0'   # deep blue
C_BAND = '#43A047'   # green for ±5 % band
C_SETPT= '#111111'


# ─────────────────────────────────────────────────────────────────────────────
# Python replica of C simulate_step_response (exact dead-time, no Padé)
# ─────────────────────────────────────────────────────────────────────────────
def simulate(Kp, Ki, Kd, plant, n_steps=N_STEPS):
    K, tau, theta = plant['K'], plant['tau'], plant['theta']
    n_delay = int(round(theta / DT))
    if n_delay < 1:
        n_delay = 1
    if n_delay >= MAX_DELAY:
        raise SystemExit(
            f"ERROR: theta/DT = {n_delay} >= MAX_DELAY ({MAX_DELAY}). "
            "Increase MAX_DELAY in pid_visualize.py."
        )
    buf_size = n_delay + 1
    y_buf    = np.zeros(buf_size)
    wpos     = 0
    x = integral = 0.0
    prev_meas = 0.0
    deriv_state = 0.0
    initialized = 0
    r = 1.0
    output   = np.empty(n_steps)
    time_arr = np.arange(n_steps) * DT
    alpha_n = N_FILTER * DT / (1.0 + N_FILTER * DT)

    for i in range(n_steps):
        rpos      = (wpos + 1) % buf_size
        y         = y_buf[rpos]
        output[i] = y
        e = r - y

        de = 0.0
        if initialized:
            raw_de = -(y - prev_meas) / DT
            deriv_state += alpha_n * (raw_de - deriv_state)
            de = deriv_state
        prev_meas = y
        initialized = 1

        u = Kp * e + Ki * integral + Kd * de
        if u > U_SAT_MAX: u = U_SAT_MAX
        if u < U_SAT_MIN: u = U_SAT_MIN

        if not ((u >= U_SAT_MAX and e > 0.0) or (u <= U_SAT_MIN and e < 0.0)):
            integral += e * DT

        k1 = (-x            + K * u) / tau
        k2 = (-(x+DT/2*k1) + K * u) / tau
        k3 = (-(x+DT/2*k2) + K * u) / tau
        k4 = (-(x+DT*k3)   + K * u) / tau
        x += DT / 6 * (k1 + 2*k2 + 2*k3 + k4)
        y_buf[wpos] = x
        wpos = (wpos + 1) % buf_size

    return time_arr, output


def compute_cost(Kp, Ki, Kd, plant):
    t, y = simulate(Kp, Ki, Kd, plant)
    if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 20.0:
        return 1e6
    r    = 1.0
    itae = np.sum(t * np.abs(r - y) * DT) / (0.5 * T_SIM * T_SIM * r)
    ov   = max(0.0, (np.max(y) - r) / r) ** 2
    last = np.where(np.abs(y - r) > 0.05 * r)[0]
    st   = float(t[last[-1]]) if len(last) else 0.0
    return W1 * itae + W2 * ov + W3 * st / T_SIM


# ─────────────────────────────────────────────────────────────────────────────
# File readers
# ─────────────────────────────────────────────────────────────────────────────
def read_results(filename):
    res, t_data, y_data, reading = {}, [], [], False
    with open(filename, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#'):
                if 'Time(s) Output' in line:
                    reading = True
                continue
            if not line:
                continue
            if reading:
                p = line.split()
                if len(p) == 2:
                    t_data.append(float(p[0]))
                    y_data.append(float(p[1]))
            else:
                for k in ['Kp', 'Ki', 'Kd', 'final_cost', 'overshoot',
                          'settle_time', 'itae', 'plant_K', 'plant_tau', 'plant_theta']:
                    if line.startswith(k + ' ='):
                        res[k] = float(line.split('=')[1])
                        break
                if line.startswith('iterations'):
                    res['iterations'] = int(line.split('=')[1])
    res['time']   = np.array(t_data)
    res['output'] = np.array(y_data)
    return res


def read_zn(filename):
    params, t_data, y_data, reading = {}, [], [], False
    with open(filename, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#'):
                if 'Data' in line:
                    reading = True
                continue
            if not line:
                continue
            if not reading:
                for k in ['Kp_ZN', 'Ki_ZN', 'Kd_ZN']:
                    if line.startswith(k + ' ='):
                        params[k] = float(line.split('=')[1])
                        break
            else:
                p = line.split()
                if len(p) == 2:
                    t_data.append(float(p[0]))
                    y_data.append(float(p[1]))
    return params, np.array(t_data), np.array(y_data)


def read_cost_history(filename):
    iters, costs = [], []
    with open(filename, encoding='utf-8') as f:
        for line in f:
            p = line.strip().split()
            if len(p) == 2:
                iters.append(int(p[0]))
                costs.append(float(p[1]))
    return np.array(iters), np.array(costs)


# ─────────────────────────────────────────────────────────────────────────────
# Main plotting function
# ─────────────────────────────────────────────────────────────────────────────
def plot_all(res, zn_p, zn_t, zn_y, iters, costs, show=True):
    plant = {'K': res['plant_K'], 'tau': res['plant_tau'],
             'theta': res['plant_theta']}

    plt.rcParams.update({
        'font.family':     'DejaVu Sans',
        'axes.spines.top':    False,
        'axes.spines.right':  False,
        'axes.grid':          True,
        'grid.alpha':         0.25,
        'grid.linestyle':     '--',
    })

    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.55, 1],
        hspace=0.38, wspace=0.32,
        left=0.07, right=0.97, top=0.93, bottom=0.07,
    )
    ax1 = fig.add_subplot(gs[0, :])   # full-width step response
    ax2 = fig.add_subplot(gs[1, 0])   # convergence
    ax3 = fig.add_subplot(gs[1, 1])   # sensitivity

    # ── Panel 1: step-response comparison ─────────────────────────────────
    t_opt, y_opt = res['time'], res['output']

    # Clip to the interesting window
    x_clip = 600.0
    m_zn   = zn_t  <= x_clip
    m_opt  = t_opt <= x_clip

    ax1.fill_between(zn_t[m_zn], 0.95, 1.05,
                     alpha=0.12, color=C_BAND, zorder=1)
    ax1.axhline(1.0,  color=C_SETPT, ls=':',  lw=1.2, zorder=2,
                label='Setpoint  r = 1')
    ax1.axhline(1.05, color=C_BAND,  ls='--', lw=0.8, alpha=0.6, zorder=2)
    ax1.axhline(0.95, color=C_BAND,  ls='--', lw=0.8, alpha=0.6, zorder=2,
                label='±5 % band')

    ax1.plot(zn_t[m_zn], zn_y[m_zn], color=C_ZN, lw=2.2, ls='--', zorder=3,
             label=(f'Ziegler-Nichols    '
                    f'Kp={zn_p["Kp_ZN"]:.1f}  '
                    f'Ki={zn_p["Ki_ZN"]:.4f}  '
                    f'Kd={zn_p["Kd_ZN"]:.1f}'))
    ax1.plot(t_opt[m_opt], y_opt[m_opt], color=C_OPT, lw=2.4, zorder=4,
             label=(f'Nelder-Mead Opt.   '
                    f'Kp={res["Kp"]:.3f}  '
                    f'Ki={res["Ki"]:.5f}  '
                    f'Kd={res["Kd"]:.2f}'))

    # Auto y-limits with padding
    all_y = np.concatenate([zn_y[m_zn], y_opt[m_opt]])
    y_lo  = min(all_y.min(), 0.0) - 0.08
    y_hi  = max(all_y.max(), 1.0) + 0.14
    ax1.set_ylim([y_lo, y_hi])
    ax1.set_xlim([0, x_clip])

    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Normalised output  y(t) / r', fontsize=12)
    ax1.set_title(
        f'Step Response — ZN vs. Nelder-Mead Optimal  |  '
        f'K={plant["K"]:.3f}  τ={plant["tau"]:.0f}s  θ={plant["theta"]:.0f}s  '
        f'(Real TCLab Hardware)',
        fontsize=12, fontweight='bold', pad=8,
    )

    # Legend positioned lower-right (avoids initial ZN peak)
    leg = ax1.legend(loc='lower right', fontsize=9.5,
                     framealpha=0.92, edgecolor='#BDBDBD')

    # Metrics inset — placed in upper right, after the ZN peak dies out
    r = 1.0
    ov_zn   = max(0.0, (np.max(zn_y) - r) / r * 100)
    last_zn = np.where(np.abs(zn_y - r) > 0.05)[0]
    st_zn   = float(zn_t[last_zn[-1]]) if len(last_zn) else 0.0
    itae_zn = float(np.sum(zn_t * np.abs(r - zn_y) * DT) / (0.5 * T_SIM * T_SIM * r))

    def _pct(val):
        return f'{val:+.1f} pp' if abs(val) < 100 else f'{val:+.0f} pp'

    rows = [
        ('Overshoot',    f'{ov_zn:.1f}%',     f'{res["overshoot"]:.1f}%',
         f'{res["overshoot"] - ov_zn:+.1f} pp'),
        ('Settle (±5%)', f'{st_zn:.0f} s',    f'{res["settle_time"]:.0f} s',
         f'{res["settle_time"] - st_zn:+.0f} s'),
        ('ITAE',         f'{itae_zn:.4f}',     f'{res["itae"]:.4f}',
         f'{res["itae"] - itae_zn:+.4f}'),
    ]
    col_w = [14, 10, 10, 10]
    hdr   = f'{"Metric":<{col_w[0]}}{"ZN":>{col_w[1]}}{"Optimal":>{col_w[2]}}{"Delta":>{col_w[3]}}'
    sep   = '─' * sum(col_w)
    lines = [hdr, sep]
    for name, zn_v, opt_v, delta in rows:
        lines.append(f'{name:<{col_w[0]}}{zn_v:>{col_w[1]}}{opt_v:>{col_w[2]}}{delta:>{col_w[3]}}')
    txt = '\n'.join(lines)

    # Place table where there is empty space (after t~300s everything is settled)
    ax1.text(0.595, 0.97, txt, transform=ax1.transAxes, va='top', ha='left',
             fontsize=9.2, fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', fc='#FFFDE7',
                       ec='#F9A825', alpha=0.95, lw=1.2))

    # Annotate settle-time markers (place near the top to avoid clutter)
    y_ann = y_hi - 0.07 * (y_hi - y_lo)
    if res['settle_time'] < x_clip:
        ax1.axvline(res['settle_time'], color=C_OPT, ls=':', lw=1.2, alpha=0.7)
        ax1.text(res['settle_time'] + 5, y_ann,
                 f't_s = {res["settle_time"]:.0f}s', color=C_OPT,
                 fontsize=8.5, va='top', fontweight='bold')
    if st_zn < x_clip:
        ax1.axvline(st_zn, color=C_ZN, ls=':', lw=1.2, alpha=0.7)
        ax1.text(st_zn + 5, y_ann - 0.12 * (y_hi - y_lo),
                 f't_s = {st_zn:.0f}s', color=C_ZN,
                 fontsize=8.5, va='top', fontweight='bold')

    # ── Panel 2: convergence ───────────────────────────────────────────────
    # Filter out 1e6 plateau to keep y-axis readable
    finite_mask = costs < 1e5
    if finite_mask.any():
        c_finite = costs[finite_mask]
        i_finite = iters[finite_mask]
    else:
        c_finite, i_finite = costs, iters

    ax2.semilogy(iters, np.clip(costs, 1e-4, 1e4),
                 color='#90CAF9', lw=1.0, alpha=0.6, zorder=1)
    ax2.semilogy(i_finite, c_finite,
                 color=C_OPT, lw=2.2, zorder=2)

    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Cost  J  (log scale)', fontsize=12)
    ax2.set_title('Nelder-Mead Convergence History', fontsize=12, fontweight='bold')

    cost_start = c_finite[0] if len(c_finite) else costs[0]
    ax2.text(0.97, 0.95,
             f'Start: {cost_start:.4f}\nFinal: {costs[-1]:.4f}\nIter:  {len(iters)}',
             transform=ax2.transAxes, ha='right', va='top', fontsize=10,
             bbox=dict(boxstyle='round', fc='white', ec='#BDBDBD', alpha=0.9))

    # ── Panel 3: parameter sensitivity ────────────────────────────────────
    Kp0, Ki0, Kd0 = res['Kp'], res['Ki'], res['Kd']
    factors = np.linspace(0.15, 5.0, 35)
    print('Computing sensitivity analysis (105 simulations)...')
    cKp = [min(compute_cost(Kp0 * f, Ki0,       Kd0,       plant), 2.0) for f in factors]
    cKi = [min(compute_cost(Kp0,     Ki0 * f,   Kd0,       plant), 2.0) for f in factors]
    cKd = [min(compute_cost(Kp0,     Ki0,        Kd0 * f,   plant), 2.0) for f in factors]

    ax3.plot(factors, cKp, color='#E53935', lw=2.0, marker='o', ms=3.5, label='Vary Kp')
    ax3.plot(factors, cKi, color='#43A047', lw=2.0, marker='s', ms=3.5, label='Vary Ki')
    ax3.plot(factors, cKd, color='#1565C0', lw=2.0, marker='^', ms=3.5, label='Vary Kd')
    ax3.axvline(1.0, color='#333', ls='--', lw=1.5, label='Optimal (×1.0)')

    ax3.set_xlabel('Parameter scale factor  (×optimal)', fontsize=12)
    ax3.set_ylabel('Cost  J', fontsize=12)
    ax3.set_title('Parameter Sensitivity', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10, framealpha=0.9)
    ax3.set_xlim([0.15, 5.0])
    ax3.set_ylim([0, 2.05])
    ax3.xaxis.set_minor_locator(ticker.AutoMinorLocator())

    # ── Super-title (positioned well above the subplots) ──────────────────
    fig.suptitle(
        'PID Auto-Tuning via Nelder-Mead Simplex  |  '
        'Real TCLab Data  |  Exact Dead-Time Simulation',
        fontsize=12, fontweight='bold', y=1.002,
    )

    out = os.path.join('docs', 'PID_AutoTuning_Results.png')
    plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    print(f'\nFigure saved: {out}')
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='PID auto-tuning visualiser')
    parser.add_argument('--no-show', action='store_true',
                        help='save figure without opening a display window')
    args = parser.parse_args()

    if args.no_show:
        matplotlib.use('Agg')

    print('=== PID Auto-Tuning Visualisation ===\n')

    try:
        res = read_results('optimization_results.txt')
        print(f'Optimal PID: Kp={res["Kp"]:.4f}  Ki={res["Ki"]:.5f}  Kd={res["Kd"]:.3f}')
        print(f'  Cost={res["final_cost"]:.5f}  OS={res["overshoot"]:.1f}%  '
              f'Settle={res["settle_time"]:.0f}s  ITAE={res["itae"]:.4f}')
    except Exception as e:
        print(f'ERROR reading optimization_results.txt: {e}')
        sys.exit(1)

    plant = {'K': res['plant_K'], 'tau': res['plant_tau'],
             'theta': res['plant_theta']}

    try:
        zn_p, zn_t, zn_y = read_zn('zn_response.txt')
    except Exception as e:
        print(f'Warning: {e}  — regenerating ZN response')
        K, tau, theta = plant['K'], plant['tau'], plant['theta']
        Kp_ZN = 1.2 * tau / (K * theta)
        zn_p  = {'Kp_ZN': Kp_ZN,
                 'Ki_ZN': Kp_ZN / (2 * theta),
                 'Kd_ZN': Kp_ZN * 0.5 * theta}
        zn_t, zn_y = simulate(zn_p['Kp_ZN'], zn_p['Ki_ZN'],
                               zn_p['Kd_ZN'], plant)

    try:
        iters, costs = read_cost_history('cost_history.txt')
    except Exception as e:
        print(f'Warning: {e}  — using placeholder')
        iters = np.arange(res['iterations'])
        costs = np.full(res['iterations'], res['final_cost'])

    print('\nGenerating plots...')
    plot_all(res, zn_p, zn_t, zn_y, iters, costs, show=not args.no_show)
    print('Done.')


if __name__ == '__main__':
    main()
