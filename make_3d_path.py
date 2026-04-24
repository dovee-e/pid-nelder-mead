"""
make_3d_path.py
───────────────
Generate docs/simplex_path_3d.gif — the **real** 3D trajectory of the
C Nelder-Mead optimiser through log₁₀(Kp) × log₁₀(Ki) × log₁₀(Kd) space,
read directly from simplex_path.txt written by pid_optimizer.c.

Usage:
    python make_3d_path.py        # requires: Pillow, pandas, matplotlib
"""

import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 (registers 3d)
from matplotlib.lines import Line2D
from PIL import Image

# ── 0. Load path ─────────────────────────────────────────────────────────────
df = pd.read_csv("simplex_path.txt", sep=" ")
lKp     = df["lKp"].values
lKi     = df["lKi"].values
lKd     = df["lKd"].values
cost    = df["cost"].values
restart = df["restart"].values
N       = len(df)

# Key coordinates
zn_pt  = (lKp[0], lKi[0], lKd[0])          # iter=-1 row (ZN start)
opt_i  = int(np.argmin(cost))
opt_pt = (lKp[opt_i], lKi[opt_i], lKd[opt_i])

# Axis limits with padding
PAD = 0.18
xl = (lKp.min() - PAD, lKp.max() + PAD)
yl = (lKi.min() - PAD, lKi.max() + PAD)
zl = (lKd.min() - PAD, lKd.max() + PAD)

# ── 1. Colour palette per restart phase ──────────────────────────────────────
# restart: -1=ZN init, 0=first run, 1..3=random restarts (→ local min),
#           4=low-Ki deterministic restart (→ global min)
PHASE_COLORS = {
    0: "#4FC3F7",   # sky blue  — initial NM run
    1: "#81C784",   # mint      — random restart 1
    2: "#FFD54F",   # amber     — random restart 2
    3: "#FF8A65",   # coral     — random restart 3
    4: "#EF5350",   # red       — low-Ki sweep → global min
}
PHASE_LABELS = {
    0: "Phase 0 – initial run",
    1: "Phase 1 – restart 1",
    2: "Phase 2 – restart 2",
    3: "Phase 3 – restart 3",
    4: "Phase 4 – low-Ki restart → global min",
}

DARK_BG     = "#0D1117"
PANE_COLOR  = "#161B22"
GRID_COLOR  = "#30363D"
TICK_COLOR  = "#8B949E"
LABEL_COLOR = "#C9D1D9"

# ── 2. Frame schedule ─────────────────────────────────────────────────────────
# Phase 4 start index (the dramatic part)
p4_start = int(np.where(restart == 4)[0][0])

N_PATH = 130     # frames while drawing the path
N_ROT  = 60      # frames for final camera orbit
FRAME_MS = 70    # ms per frame  (~14 fps)

# Non-linear mapping: slow on phase 4 (the exciting part)
def frame_to_npts(f):
    FAST_FRAMES = 45   # frames spent on phases 0-3
    if f < FAST_FRAMES:
        # 0..FAST_FRAMES → data[0..p4_start]
        idx = int(f / FAST_FRAMES * p4_start)
    else:
        # FAST_FRAMES..N_PATH → data[p4_start..N]
        idx = p4_start + int((f - FAST_FRAMES) / (N_PATH - FAST_FRAMES) * (N - p4_start))
    return min(max(idx, 1), N - 1)

# ── 3. Frame renderer ─────────────────────────────────────────────────────────
def render_frame(n_pts: int, elev: float = 22, azim: float = -55) -> Image.Image:
    fig = plt.figure(figsize=(7.2, 5.0), facecolor=DARK_BG, dpi=100)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(DARK_BG)

    # ── pane / grid style ──
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = True
        pane.set_facecolor(PANE_COLOR)
        pane.set_edgecolor(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, lw=0.6, linestyle="--")

    # ── Draw accumulated path, coloured by restart phase ──
    visible = np.arange(n_pts)

    for ph, color in PHASE_COLORS.items():
        mask = restart[visible] == ph
        if mask.sum() < 1:
            continue
        ix = visible[mask]
        # Prepend the last point of the previous segment for visual continuity
        if ix[0] > 0:
            ix = np.concatenate([[ix[0] - 1], ix])
        ax.plot(lKp[ix], lKi[ix], lKd[ix],
                color=color, lw=1.8, alpha=0.9, zorder=5)

    # ── ZN starting star ──
    ax.scatter(*zn_pt, s=180, marker="*", c="white",
               edgecolors="white", zorder=10)
    ax.text(zn_pt[0], zn_pt[1], zn_pt[2] + 0.06,
            "ZN start", color="white", fontsize=7,
            ha="center", va="bottom")

    # ── Local-min region indicator (phases 0-3 cluster) ──
    local_mask = (restart[visible] >= 0) & (restart[visible] <= 3)
    if local_mask.sum() > 2:
        lm_x = lKp[visible][local_mask].mean()
        lm_y = lKi[visible][local_mask].mean()
        lm_z = lKd[visible][local_mask].mean()
        ax.scatter(lm_x, lm_y, lm_z, s=90, marker="x",
                   c="#FF8A65", linewidths=2.0, zorder=8)

    # ── Optimal ⭐ (show from phase 4 onwards) ──
    if restart[n_pts - 1] == 4 and n_pts > p4_start + 5:
        ax.scatter(*opt_pt, s=260, marker="*", c="gold",
                   edgecolors="gold", zorder=11)
        ax.text(opt_pt[0], opt_pt[1] - 0.08, opt_pt[2] + 0.06,
                "Optimal", color="gold", fontsize=7,
                ha="center", va="top")

    # ── Current-point dot ──
    cur = n_pts - 1
    ax.scatter(lKp[cur], lKi[cur], lKd[cur],
               s=50, c="#FFFFFF", edgecolors="white", zorder=12)

    # ── Axes labels & limits ──
    ax.set_xlabel("$\\log_{10}(K_p)$", color=LABEL_COLOR, fontsize=9, labelpad=10)
    ax.set_ylabel("$\\log_{10}(K_i)$", color=LABEL_COLOR, fontsize=9, labelpad=10)
    ax.set_zlabel("$\\log_{10}(K_d)$", color=LABEL_COLOR, fontsize=9, labelpad=10)
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_zlim(zl)
    ax.tick_params(colors=TICK_COLOR, labelsize=7, pad=2)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    # ── Camera ──
    ax.view_init(elev=elev, azim=azim)

    # ── Title ──
    ph_now = int(restart[cur])
    ph_label = PHASE_LABELS.get(ph_now, f"Phase {ph_now}")
    title_str = (
        "C Optimizer — Real Nelder-Mead Path in 3-D PID Gain Space\n"
        f"iter {int(df['iter'].iloc[cur]):>3d}  "
        f"cost {cost[cur]:.4f}   {ph_label}"
    )
    ax.set_title(title_str, color=LABEL_COLOR, fontsize=8.5,
                 pad=14, linespacing=1.5)

    # ── Phase legend (top-right) ──
    legend_handles = [
        Line2D([0], [0], color=PHASE_COLORS[ph], lw=2.5, label=PHASE_LABELS[ph])
        for ph in sorted(PHASE_COLORS)
    ] + [
        Line2D([0], [0], marker="*", color="white",  ms=9,
               lw=0, label="ZN start"),
        Line2D([0], [0], marker="*", color="gold",   ms=9,
               lw=0, label="Optimal (global min)"),
        Line2D([0], [0], marker="x", color="#FF8A65", ms=7,
               lw=0, markeredgewidth=2, label="Local min"),
    ]
    leg = ax.legend(handles=legend_handles, loc="upper left",
                    fontsize=6.5, framealpha=0.25,
                    facecolor=DARK_BG, edgecolor=GRID_COLOR,
                    labelcolor=LABEL_COLOR, ncol=1,
                    borderpad=0.6, handletextpad=0.5)

    # ── Render to PIL ──
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100,
                facecolor=DARK_BG, edgecolor="none",
                bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── 4. Build frame list ───────────────────────────────────────────────────────
print(f"Rendering {N_PATH + N_ROT} frames …")
frames: list[Image.Image] = []

for f in range(N_PATH):
    n = frame_to_npts(f)
    frames.append(render_frame(n))
    if f % 20 == 0:
        print(f"  path frame {f}/{N_PATH}  (data pts shown: {n}/{N})")

# Final rotation
print("  Rotating …")
for f in range(N_ROT):
    azim = -55 + 360.0 * f / N_ROT
    frames.append(render_frame(N, azim=azim))

# ── 5. Save GIF ───────────────────────────────────────────────────────────────
out_path = "docs/simplex_path_3d.gif"
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=FRAME_MS,
    loop=0,
    optimize=False,
)
print(f"\nSaved {out_path}  ({len(frames)} frames, {FRAME_MS} ms/frame)")
print(f"File size: {__import__('os').path.getsize(out_path) / 1024:.0f} KB")
