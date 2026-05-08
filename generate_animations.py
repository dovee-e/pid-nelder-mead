"""
generate_animations.py
----------------------
Produces two animated GIFs saved to  docs/ :

  docs/simplex_evolution.gif   -- Nelder-Mead simplex contracting in
                                   log10(Kp) × log10(Ki) parameter space
                                   (Kd fixed at the optimised value)

  docs/response_improvement.gif -- Step response evolving from the
                                    Ziegler-Nichols starting point to the
                                    Nelder-Mead optimal solution

Run AFTER the full optimisation pipeline:
    python download_dataset.py
    python system_identification.py --no-plot
    make && ./pid_autotuning

Requirements:
    pip install Pillow matplotlib numpy
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon
from matplotlib.colors import LogNorm
import matplotlib.ticker as ticker

# ── Match C constants ────────────────────────────────────────────────────────
T_SIM_FULL  = 1500.0
DT          = 0.5
N_STEPS_FULL= 3000
MAX_DELAY   = 210
W1, W2, W3  = 0.4, 0.5, 0.1
U_SAT_MIN, U_SAT_MAX = 0.0, 100.0
N_FILTER = 20.0

# Reduced simulation for animation speed (landscape + 2D NM)
T_SIM_FAST  = 300.0
N_STEPS_FAST= int(T_SIM_FAST / DT)   # 600 steps

DOCS_DIR = 'docs'


# ─────────────────────────────────────────────────────────────────────────────
# Simulation kernel
# ─────────────────────────────────────────────────────────────────────────────
def simulate(Kp, Ki, Kd, plant, n_steps=N_STEPS_FULL):
    K, tau, theta = plant['K'], plant['tau'], plant['theta']
    n_delay = int(round(theta / DT))
    if n_delay < 1:
        n_delay = 1
    if n_delay >= MAX_DELAY:
        raise SystemExit(
            f"ERROR: theta/DT = {n_delay} >= MAX_DELAY ({MAX_DELAY}). "
            "Increase MAX_DELAY in generate_animations.py."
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


def cost_fn(Kp, Ki, Kd, plant, n_steps=N_STEPS_FULL, t_sim=T_SIM_FULL):
    t, y = simulate(Kp, Ki, Kd, plant, n_steps)
    if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 20.0:
        return 1e6
    r    = 1.0
    itae = np.sum(t * np.abs(r - y) * DT) / (0.5 * t_sim * t_sim * r)
    ov   = max(0.0, (np.max(y) - r) / r) ** 2
    last = np.where(np.abs(y - r) > 0.05 * r)[0]
    st   = float(t[last[-1]]) if len(last) else 0.0
    return W1 * itae + W2 * ov + W3 * st / t_sim


def cost_fast(lKp, lKi, lKd_fixed, plant):
    return cost_fn(10**lKp, 10**lKi, 10**lKd_fixed, plant,
                   N_STEPS_FAST, T_SIM_FAST)


# ─────────────────────────────────────────────────────────────────────────────
# 2-D Nelder-Mead with full state recording
# (lKp × lKi plane; cost_func(lKp, lKi) -> scalar)
# ─────────────────────────────────────────────────────────────────────────────
def nm2d_record(cost_func, x0, step=0.5, tol=1e-5, max_iter=200):
    """
    Returns list of frames:
      {'verts': 3×2 array, 'costs': len-3 array, 'op': str}
    """
    def c(v):
        return cost_func(v[0], v[1])

    verts = [np.array(x0, dtype=float),
             np.array(x0, dtype=float) + np.array([step, 0.0]),
             np.array(x0, dtype=float) + np.array([0.0, step])]
    costs = [c(v) for v in verts]
    frames = []

    def _record(op):
        order = np.argsort(costs)
        frames.append({
            'verts': np.array([verts[i] for i in order]),
            'costs': np.array([costs[i] for i in order]),
            'op':    op,
        })

    _record('init')

    for _ in range(max_iter):
        order = np.argsort(costs)
        verts[:] = [verts[i] for i in order]
        costs[:] = [costs[i] for i in order]

        if np.std(costs) < tol:
            break

        cen = (np.array(verts[0]) + np.array(verts[1])) / 2.0

        # Reflection
        xr = cen + (cen - np.array(verts[2]))
        cr = c(xr)

        if cr < costs[0]:
            # Expansion
            xe = cen + 2.0 * (xr - cen)
            ce = c(xe)
            if ce < cr:
                verts[2] = xe; costs[2] = ce
                _record('expansion')
            else:
                verts[2] = xr; costs[2] = cr
                _record('reflection')
        elif cr < costs[1]:
            verts[2] = xr; costs[2] = cr
            _record('reflection')
        else:
            # Contraction
            if cr < costs[2]:
                xc = cen + 0.5 * (xr - cen)
            else:
                xc = cen + 0.5 * (np.array(verts[2]) - cen)
            cc = c(xc)
            if cc < costs[2]:
                verts[2] = xc; costs[2] = cc
                _record('contraction')
            else:
                # Shrink
                verts[1] = np.array(verts[0]) + 0.5 * (np.array(verts[1]) - np.array(verts[0]))
                verts[2] = np.array(verts[0]) + 0.5 * (np.array(verts[2]) - np.array(verts[0]))
                costs[1] = c(verts[1])
                costs[2] = c(verts[2])
                _record('shrink')

    return frames


# ─────────────────────────────────────────────────────────────────────────────
# GIF 1 — Simplex evolution
# ─────────────────────────────────────────────────────────────────────────────
OP_COLORS = {
    'init':        '#9E9E9E',
    'reflection':  '#1565C0',
    'expansion':   '#2E7D32',
    'contraction': '#F57F17',
    'shrink':      '#B71C1C',
}


def make_simplex_gif(plant, zn_params, opt_params, out_path):
    print('\n[1/2] Simplex evolution GIF')
    lKd_opt = np.log10(opt_params['Kd'])

    # Grid bounds
    lKp_lo, lKp_hi = -0.5, 2.2
    lKi_lo, lKi_hi = -3.0,  0.3
    nx, ny = 20, 24   # reduced from 28×32 for speed; landscape is illustrative

    lKp_grid = np.linspace(lKp_lo, lKp_hi, nx)
    lKi_grid = np.linspace(lKi_lo, lKi_hi, ny)
    LKP, LKI = np.meshgrid(lKp_grid, lKi_grid)

    print(f'  Computing {nx*ny} landscape points (fast sim)...')
    Z = np.zeros((ny, nx))
    total = nx * ny
    for j in range(ny):
        for i in range(nx):
            Z[j, i] = cost_fast(LKP[j, i], LKI[j, i], lKd_opt, plant)
            done = j * nx + i + 1
            if done % 100 == 0:
                print(f'  {done}/{total}', end='\r')
    print(f'  {total}/{total} done')

    Z_vis = np.clip(Z, 0.02, 5.0)

    # 2D Nelder-Mead using full-length simulation for accurate convergence.
    # The ZN starting point has high Ki; the global minimum is at much lower Ki.
    # We run two phases: (1) from ZN to show the initial exploration, then
    # (2) a restart that pushes into the low-Ki basin to reach the global minimum.
    cost_nm = lambda lKp, lKi: cost_fn(
        10**lKp, 10**lKi, 10**lKd_opt, plant, N_STEPS_FULL, T_SIM_FULL)
    x0 = [np.log10(zn_params['Kp']), np.log10(zn_params['Ki'])]
    lKp_opt_2d = np.log10(opt_params['Kp'])
    lKi_opt_2d = np.log10(opt_params['Ki'])

    print('  Phase 1: NM from ZN starting point...')
    frames1 = nm2d_record(cost_nm, x0, step=0.5, max_iter=100, tol=1e-7)
    best1 = frames1[-1]['verts'][0]

    # Restart: shift one decade lower in Ki to escape the local minimum
    ki_restart = max(lKi_lo + 0.5, best1[1] - 1.3)
    x0_r = [best1[0], ki_restart]
    print(f'  Phase 2: NM from Ki-pushed restart (lKi={ki_restart:.2f})...')
    frames2 = nm2d_record(cost_nm, x0_r, step=0.4, max_iter=250, tol=1e-9)

    frames = frames1 + frames2
    print(f'  Recorded {len(frames)} frames  '
          f'(best: Kp={10**frames[-1]["verts"][0,0]:.2f} '
          f'Ki={10**frames[-1]["verts"][0,1]:.4f})')

    # Optimal point in log space
    opt_pt = np.array([np.log10(opt_params['Kp']),
                       np.log10(opt_params['Ki'])])

    # Thin frames to at most 90
    step_f = max(1, len(frames) // 90)
    key_frames = frames[::step_f]
    if key_frames[-1] is not frames[-1]:
        key_frames.append(frames[-1])

    print(f'  Animating {len(key_frames)} frames...')
    fig, ax = plt.subplots(figsize=(7, 6))
    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig.patch.set_facecolor('#1A1A2E')
    ax.set_facecolor('#1A1A2E')

    # Background heatmap (draw once)
    im = ax.pcolormesh(LKP, LKI, np.log10(Z_vis + 1e-3),
                       cmap='RdYlGn_r', shading='auto',
                       vmin=np.log10(0.02), vmax=np.log10(5.0))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('log₁₀(Cost J)', fontsize=9, color='#CCCCCC')
    cb.ax.tick_params(colors='#CCCCCC')

    # Optimal star (always visible)
    ax.plot(*opt_pt, '*', color='#FFD600', ms=14, mew=1.2,
            mec='black', zorder=10, label='Optimal')
    # ZN start
    ax.plot(x0[0], x0[1], 'o', color='#D32F2F', ms=9, mew=1.2,
            mec='black', zorder=10, label='ZN start')

    # Axis formatting
    kp_ticks = [-1, 0, 1, 2]
    ki_ticks = [-3, -2, -1, 0]
    ax.set_xticks(kp_ticks)
    ax.set_xticklabels([f'$10^{{{t}}}$' for t in kp_ticks], color='#CCCCCC')
    ax.set_yticks(ki_ticks)
    ax.set_yticklabels([f'$10^{{{t}}}$' for t in ki_ticks], color='#CCCCCC')
    ax.tick_params(colors='#CCCCCC')
    ax.set_xlabel('log₁₀(Kp)', fontsize=11, color='#DDDDDD')
    ax.set_ylabel('log₁₀(Ki)', fontsize=11, color='#DDDDDD')
    ax.set_xlim([lKp_lo, lKp_hi])
    ax.set_ylim([lKi_lo, lKi_hi])
    for sp in ax.spines.values():
        sp.set_color('#555555')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.7,
              facecolor='#1A1A2E', edgecolor='#555555', labelcolor='white')

    # Dynamic elements
    poly   = plt.Polygon([[0, 0], [0, 0], [0, 0]], fill=True,
                         alpha=0.35, zorder=5)
    edges, = ax.plot([], [], color='white', lw=1.5, zorder=6)
    best_pt,= ax.plot([], [], 'o', color='cyan', ms=7, mew=1.2,
                      mec='white', zorder=7)
    title_txt = ax.set_title('', fontsize=11, fontweight='bold', pad=8,
                             color='white')
    op_text   = ax.text(0.02, 0.97, '', transform=ax.transAxes,
                        va='top', fontsize=10, color='white',
                        bbox=dict(boxstyle='round', fc='#222244', alpha=0.85))
    ax.add_patch(poly)

    def _update(idx):
        fr = key_frames[idx]
        v  = fr['verts']            # shape (3, 2): sorted best→worst
        op = fr['op']
        col = OP_COLORS.get(op, '#9E9E9E')

        poly.set_xy(v)
        poly.set_facecolor(col)
        poly.set_edgecolor('white')
        poly.set_linewidth(1.8)

        # Close the triangle for edge plot
        vclose = np.vstack([v, v[0]])
        edges.set_data(vclose[:, 0], vclose[:, 1])
        edges.set_color(col)

        best_pt.set_data([v[0, 0]], [v[0, 1]])

        title_txt.set_text(
            f'Nelder-Mead Simplex Evolution   (frame {idx+1}/{len(key_frames)})\n'
            f'Kp vs Ki plane  |  log₁₀(Kd) = {lKd_opt:.2f} fixed'
        )
        cost_str = f'{fr["costs"][0]:.5f}' if fr['costs'][0] < 1e5 else '>1e5'
        op_text.set_text(
            f'Op: {op.upper()}\n'
            f'Best cost: {cost_str}\n'
            f'Kp={10**v[0,0]:.2f}  Ki={10**v[0,1]:.4f}'
        )
        op_text.set_bbox(dict(boxstyle='round', fc=col, alpha=0.55))
        return poly, edges, best_pt, title_txt, op_text

    ani = animation.FuncAnimation(
        fig, _update,
        frames=len(key_frames),
        interval=120, blit=True,
    )

    os.makedirs(DOCS_DIR, exist_ok=True)
    gif_path = os.path.join(DOCS_DIR, 'simplex_evolution.gif')
    ani.save(gif_path, writer='pillow', fps=8, dpi=110,
             savefig_kwargs={'facecolor': '#1A1A2E'})
    plt.close()
    size_kb = os.path.getsize(gif_path) // 1024
    print(f'  Saved: {gif_path}  ({size_kb} KB)')


# ─────────────────────────────────────────────────────────────────────────────
# GIF 2 — Step response improvement
# ─────────────────────────────────────────────────────────────────────────────
def make_response_gif(plant, zn_params, opt_params, out_path):
    print('\n[2/2] Step response improvement GIF')

    # Interpolate from ZN to optimal in log10 gain space
    lKp_zn  = np.log10(zn_params['Kp'])
    lKi_zn  = np.log10(zn_params['Ki'])
    lKd_zn  = np.log10(zn_params['Kd'])
    lKp_opt = np.log10(opt_params['Kp'])
    lKi_opt = np.log10(opt_params['Ki'])
    lKd_opt = np.log10(opt_params['Kd'])

    n_frames = 55
    alphas   = np.concatenate([
        np.linspace(0, 1, n_frames - 8) ** 1.4,   # accelerate at start
        np.ones(8),                                  # hold at optimal
    ])

    # Pre-compute step responses
    print('  Simulating step responses...')
    responses = []
    for i, a in enumerate(alphas):
        lKp = lKp_zn + a * (lKp_opt - lKp_zn)
        lKi = lKi_zn + a * (lKi_opt - lKi_zn)
        lKd = lKd_zn + a * (lKd_opt - lKd_zn)
        Kp, Ki, Kd = 10**lKp, 10**lKi, 10**lKd
        t, y = simulate(Kp, Ki, Kd, plant, N_STEPS_FULL)
        ov = max(0.0, (np.max(y) - 1.0) / 1.0 * 100)
        cost = cost_fn(Kp, Ki, Kd, plant, N_STEPS_FULL, T_SIM_FULL)
        responses.append({'t': t, 'y': y, 'Kp': Kp, 'Ki': Ki, 'Kd': Kd,
                          'ov': ov, 'cost': cost, 'alpha': a})
        if (i + 1) % 10 == 0:
            print(f'  {i+1}/{len(alphas)}', end='\r')
    print(f'  {len(alphas)}/{len(alphas)} done')

    # Clip x-axis for animation
    x_clip = 600.0

    # Find global y range across all frames
    y_lo_all = min(r['y'][r['t'] <= x_clip].min() for r in responses)
    y_hi_all = max(r['y'][r['t'] <= x_clip].max() for r in responses)
    y_lo = min(y_lo_all, 0.0) - 0.07
    y_hi = max(y_hi_all, 1.0) + 0.15

    print(f'  Animating {len(responses)} frames...')
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig.patch.set_facecolor('#0D1117')
    ax.set_facecolor('#0D1117')

    # Static elements
    mask_clip = responses[0]['t'] <= x_clip
    ax.fill_between(responses[0]['t'][mask_clip], 0.95, 1.05,
                    alpha=0.12, color='#43A047', zorder=1)
    ax.axhline(1.0,  color='#EEEEEE', ls=':', lw=1.2, zorder=2)
    ax.axhline(1.05, color='#43A047', ls='--', lw=0.7, alpha=0.5, zorder=2)
    ax.axhline(0.95, color='#43A047', ls='--', lw=0.7, alpha=0.5, zorder=2)

    # ZN reference (grey, always shown)
    r0 = responses[0]
    m0 = r0['t'] <= x_clip
    ax.plot(r0['t'][m0], r0['y'][m0], color='#555555', lw=1.5, ls='--',
            zorder=3, alpha=0.5, label=f'Ziegler-Nichols (OS={r0["ov"]:.0f}%)')

    # Dynamic line
    dyn_line, = ax.plot([], [], lw=2.6, zorder=5)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.3,
              labelcolor='white', facecolor='#1A1A2E', edgecolor='#444')

    ax.set_xlim([0, x_clip])
    ax.set_ylim([y_lo, y_hi])
    ax.set_xlabel('Time (s)', fontsize=11, color='#CCCCCC')
    ax.set_ylabel('Normalised output  y(t) / r', fontsize=11, color='#CCCCCC')
    ax.tick_params(colors='#AAAAAA')
    for sp in ax.spines.values():
        sp.set_color('#444444')
    ax.grid(True, alpha=0.18, color='#AAAAAA', ls='--')

    # Info box — upper right, away from the initial spike peak
    info_box = ax.text(
        0.63, 0.97, '', transform=ax.transAxes,
        va='top', fontsize=10, color='white',
        bbox=dict(boxstyle='round,pad=0.5', fc='#1A1A2E',
                  ec='#444444', alpha=0.85),
    )
    title_txt = ax.set_title('', fontsize=12, fontweight='bold',
                              color='white', pad=10)

    # Progress bar
    bar_bg = ax.axhspan(y_lo, y_lo + 0.02 * (y_hi - y_lo),
                        xmin=0, xmax=1, color='#222222', zorder=0)
    bar_fill, = ax.fill([0, 0, 0, 0], [y_lo, y_lo, y_lo, y_lo],
                        color='#1565C0', zorder=6, alpha=0.8)

    def _lerp_color(a):
        r_c = int(211 + a * (21 - 211))
        g_c = int(47  + a * (101 - 47))
        b_c = int(47  + a * (192 - 47))
        return f'#{r_c:02x}{g_c:02x}{b_c:02x}'

    def _update(idx):
        resp = responses[idx]
        m    = resp['t'] <= x_clip
        color = _lerp_color(resp['alpha'])
        dyn_line.set_data(resp['t'][m], resp['y'][m])
        dyn_line.set_color(color)

        pct = (idx + 1) / len(responses)
        bar_fill.set_xy([[0, y_lo],
                         [pct, y_lo],
                         [pct, y_lo + 0.018*(y_hi-y_lo)],
                         [0,   y_lo + 0.018*(y_hi-y_lo)]])

        info_box.set_text(
            f'Kp = {resp["Kp"]:6.2f}\n'
            f'Ki = {resp["Ki"]:6.4f}\n'
            f'Kd = {resp["Kd"]:6.2f}\n'
            f'OS = {resp["ov"]:5.1f} %\n'
            f'J  = {resp["cost"]:6.4f}'
        )
        title_txt.set_text(
            'PID Step Response — Nelder-Mead Optimisation Progress\n'
            f'Interpolation: ZN  →  Optimal   (step {idx+1}/{len(responses)})'
        )
        return dyn_line, info_box, title_txt, bar_fill

    ani = animation.FuncAnimation(
        fig, _update,
        frames=len(responses),
        interval=140, blit=True,
    )

    os.makedirs(DOCS_DIR, exist_ok=True)
    gif_path = os.path.join(DOCS_DIR, 'response_improvement.gif')
    ani.save(gif_path, writer='pillow', fps=9, dpi=120,
             savefig_kwargs={'facecolor': '#0D1117'})
    plt.close()
    size_kb = os.path.getsize(gif_path) // 1024
    print(f'  Saved: {gif_path}  ({size_kb} KB)')


# ─────────────────────────────────────────────────────────────────────────────
# File readers (same format as pid_visualize.py)
# ─────────────────────────────────────────────────────────────────────────────
def read_results(filename):
    res = {}
    with open(filename, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            for k in ['Kp', 'Ki', 'Kd', 'final_cost', 'overshoot',
                      'settle_time', 'itae', 'plant_K', 'plant_tau', 'plant_theta']:
                if line.startswith(k + ' ='):
                    res[k] = float(line.split('=')[1])
                    break
    return res


def read_zn(filename):
    params = {}
    with open(filename, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            for k in ['Kp_ZN', 'Ki_ZN', 'Kd_ZN']:
                if line.startswith(k + ' ='):
                    params[k] = float(line.split('=')[1])
                    break
    return params


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print('=== PID Auto-Tuning — Animation Generator ===\n')

    # Check Pillow
    try:
        import PIL
    except ImportError:
        print('ERROR: Pillow is required.  pip install Pillow')
        sys.exit(1)

    for f in ['optimization_results.txt', 'zn_response.txt']:
        if not os.path.exists(f):
            print(f'ERROR: {f} not found. Run the optimiser first.')
            sys.exit(1)

    res    = read_results('optimization_results.txt')
    zn_raw = read_zn('zn_response.txt')

    plant = {'K': res['plant_K'], 'tau': res['plant_tau'],
             'theta': res['plant_theta']}

    K, tau, theta = plant['K'], plant['tau'], plant['theta']
    Kp_ZN = 1.2 * tau / (K * theta)
    zn_params  = {
        'Kp': zn_raw.get('Kp_ZN', Kp_ZN),
        'Ki': zn_raw.get('Ki_ZN', Kp_ZN / (2 * theta)),
        'Kd': zn_raw.get('Kd_ZN', Kp_ZN * 0.5 * theta),
    }
    opt_params = {'Kp': res['Kp'], 'Ki': res['Ki'], 'Kd': res['Kd']}

    print(f'Plant  : K={plant["K"]:.3f}  tau={plant["tau"]:.1f}s  theta={plant["theta"]:.1f}s')
    print(f'ZN     : Kp={zn_params["Kp"]:.2f}  Ki={zn_params["Ki"]:.4f}  Kd={zn_params["Kd"]:.2f}')
    print(f'Optimal: Kp={opt_params["Kp"]:.4f}  Ki={opt_params["Ki"]:.5f}  Kd={opt_params["Kd"]:.3f}')

    make_simplex_gif(plant, zn_params, opt_params,
                     os.path.join(DOCS_DIR, 'simplex_evolution.gif'))
    make_response_gif(plant, zn_params, opt_params,
                      os.path.join(DOCS_DIR, 'response_improvement.gif'))

    print('\n=== Done ===')
    print(f'GIFs saved to  {DOCS_DIR}/')
    print('Commit docs/ to GitHub to display them in the README.')


if __name__ == '__main__':
    main()
