"""
make_nm_ops.py — Nelder-Mead four-operations infographic
Strict zone layout: header | formula | [diagram] | description
All geometric elements are hard-clamped within the diagram zone.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({'font.family': 'DejaVu Sans',
                     'mathtext.fontset': 'dejavusans'})

# ── Colour palette ─────────────────────────────────────────────────────────────
BG    = '#EFF1F5'
WHITE = '#FFFFFF'
DARK  = '#1E293B'
GREY  = '#94A3B8'
SUB   = '#64748B'
DIV   = '#E2E8F0'

PAL = [
    dict(main='#1E40AF', pale='#DBEAFE', mid='#3B82F6'),  # Reflection  – blue
    dict(main='#166534', pale='#DCFCE7', mid='#16A34A'),  # Expansion   – green
    dict(main='#9A3412', pale='#FFEDD5', mid='#EA580C'),  # Contraction – orange
    dict(main='#6D28D9', pale='#EDE9FE', mid='#8B5CF6'),  # Shrink      – purple
]
NAMES    = ['REFLECTION', 'EXPANSION', 'CONTRACTION', 'SHRINK']
COEFFS   = ['α = 1', 'β = 2', 'γ = 0.5', 'δ = 0.5']
FORMULAS = [
    r'$x_r = \bar{x} + \alpha\,(\bar{x} - x_w)$',
    r'$x_e = \bar{x} + \beta\,(x_r - \bar{x})$',
    r'$x_c = \bar{x} + \gamma\,(x_w - \bar{x})$',
    r'$x_i \leftarrow x_b + \delta\,(x_i - x_b)$',
]
DESCS = [
    'Reflect the worst vertex through\nthe centroid of the other vertices.',
    'Extend reflection further when it\nyields the new global best vertex.',
    'Move worst vertex halfway toward\ncentroid when reflection fails.',
    'All non-best vertices shrink toward\nthe best — costs n evaluations.',
]

# ── Strict zone boundaries (data coords; axes ylim = -0.06 … 1.14) ─────────────
#
#   1.14 ┌────────────────────────────┐
#        │   Header (coloured band)   │  ghost number + operation name + coefficient
#   0.90 ├────────────────────────────┤  DIV_HDR
#        │        Formula             │  one line of maths
#   0.76 ├────────────────────────────┤  DIV_TOP   ← hard ceiling for diagram
#        │                            │
#        │      Diagram zone          │  triangles, dots, arrows, labels
#        │   (y ∈ [0.18, 0.72])      │
#        │                            │
#   0.16 ├────────────────────────────┤  DIV_BOT   ← hard floor for diagram
#        │       Description          │  short text
#  -0.06 └────────────────────────────┘

DIV_HDR  = 0.90   # bottom of header stripe
DIV_TOP  = 0.76   # top   of diagram zone  (= bottom of formula zone)
DIV_BOT  = 0.16   # bottom of diagram zone (= top of description zone)
Y_FORMULA = 0.83  # formula text centre   (between DIV_HDR and DIV_TOP)
Y_DESC    = 0.060 # description text centre

# Diagram zone safe limits (with margin for vertex label bboxes)
ZT = 0.72   # safe ceiling for any diagram element centre
ZB = 0.20   # safe floor   for any diagram element centre

# ── Simplex geometry (all points within [ZB, ZT]) ─────────────────────────────
#
#  Standard triangle  (Reflection, Contraction, Shrink)
#     B=(0.18,0.42) ────────── G=(0.78,0.42)
#          \                       /
#           \                     /
#            \                   /
#             W=(0.48,0.22)
#
B  = np.array([0.18, 0.42])
G  = np.array([0.78, 0.42])
W  = np.array([0.48, 0.22])
Cn = (B + G) / 2                  # centroid of {B,G} = (0.48, 0.42)
xr  = 2*Cn - W                    # reflection         = (0.48, 0.62) ✓ < ZT=0.72
xci = Cn + 0.5*(W - Cn)           # inside contraction = (0.48, 0.32) ✓ > ZB=0.20
Gs  = B + 0.5*(G - B)             # shrunken G         = (0.48, 0.42) ✓
Ws  = B + 0.5*(W - B)             # shrunken W         = (0.33, 0.32) ✓

# Expansion triangle — W placed higher so xe remains below ZT
#   xe = 3·Cn_y − 2·W2_y  →  need W2_y > (3·0.42 − ZT) / 2 = (1.26−0.70)/2 = 0.28
B2  = np.array([0.18, 0.42])
G2  = np.array([0.78, 0.42])
W2  = np.array([0.48, 0.30])      # higher W → smaller reflection step
Cn2 = (B2 + G2) / 2               # (0.48, 0.42)
xr2 = 2*Cn2 - W2                  # (0.48, 0.54) ✓
xe2 = Cn2 + 2*(xr2 - Cn2)        # (0.48, 0.66) ✓ < ZT=0.72


# ── Drawing helpers ────────────────────────────────────────────────────────────
def tri(ax, pts, color, lw=1.8, ls='-', alpha=1.0, z=3):
    v = list(pts) + [pts[0]]
    for k in range(3):
        ax.plot([v[k][0], v[k+1][0]], [v[k][1], v[k+1][1]],
                color=color, lw=lw, ls=ls, alpha=alpha,
                solid_capstyle='round', zorder=z)

def dot(ax, pt, color, s=80, z=8):
    ax.scatter(pt[0], pt[1], s=s, color=color, zorder=z, linewidths=0)

def vlabel(ax, pt, text, bg=WHITE, edge=GREY, tc=DARK, fs=9.5, dx=0, dy=0.060):
    """Vertex badge label — offset from vertex centre."""
    ax.text(pt[0]+dx, pt[1]+dy, text, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=tc, zorder=12,
            bbox=dict(boxstyle='round,pad=0.28', fc=bg, ec=edge, lw=1.4))

def cmark(ax, pt, color):
    """Centroid marker: small diamond + italic x̄ label."""
    ax.scatter(pt[0], pt[1], s=42, color=color, marker='D', zorder=9, linewidths=0)
    ax.text(pt[0]+0.060, pt[1]+0.010, r'$\bar{x}$',
            ha='left', va='center', fontsize=10.5,
            color=color, style='italic', zorder=10)

def arrow(ax, p0, p1, color, lw=2.4):
    ax.annotate('', xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                mutation_scale=14), zorder=9)

def dguide(ax, p0, p1, color, alpha=0.32):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
            color=color, lw=0.9, ls='--', alpha=alpha, zorder=2)


# ── Figure ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10.4), facecolor=BG)
fig.text(0.50, 0.971, 'NELDER-MEAD  SIMPLEX',
         ha='center', va='top', fontsize=29, fontweight='bold', color=DARK)
fig.text(0.50, 0.932, 'Four Geometric Operations  ·  Gradient-Free Optimization',
         ha='center', va='top', fontsize=12.5, color=SUB)
fig.add_artist(plt.Line2D([0.06, 0.94], [0.914, 0.914],
                           transform=fig.transFigure, color=DIV, lw=1.5))

PANEL_POS = [
    (0.034, 0.465, 0.453, 0.432),   # Reflection   TL
    (0.513, 0.465, 0.453, 0.432),   # Expansion    TR
    (0.034, 0.028, 0.453, 0.432),   # Contraction  BL
    (0.513, 0.028, 0.453, 0.432),   # Shrink       BR
]

for idx, pos in enumerate(PANEL_POS):
    c = PAL[idx]
    ax = fig.add_axes(pos)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.06, 1.14)
    ax.set_facecolor(WHITE)
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines:
        ax.spines[side].set_color(c['pale'])
        ax.spines[side].set_linewidth(3.0)

    # ── Header coloured stripe ──────────────────────────────────────────────
    ax.add_patch(mpatches.Rectangle(
        (0, DIV_HDR), 1.0, 1.14 - DIV_HDR,
        fc=c['main'], ec='none', zorder=1, transform=ax.transData))
    ax.text(0.09, 1.02, f'0{idx+1}',
            ha='center', va='center', fontsize=28, fontweight='bold',
            color='white', alpha=0.20, zorder=2)
    ax.text(0.52, 1.07, NAMES[idx],
            ha='center', va='center', fontsize=16.5, fontweight='bold',
            color='white', zorder=3)
    ax.text(0.88, 0.95, COEFFS[idx],
            ha='center', va='center', fontsize=9.5, color='white',
            fontweight='bold', zorder=3,
            bbox=dict(boxstyle='round,pad=0.24', fc='none',
                      ec='white', lw=1.1, alpha=0.70))

    # ── Zone dividers (three horizontal rules) ──────────────────────────────
    for yy in [DIV_HDR, DIV_TOP, DIV_BOT]:
        ax.axhline(yy, color=DIV, lw=1.2, xmin=0.03, xmax=0.97, zorder=2)

    # ── Formula (formula zone: DIV_TOP … DIV_HDR) ──────────────────────────
    ax.text(0.50, Y_FORMULA, FORMULAS[idx],
            ha='center', va='center', fontsize=13.5, color=c['main'], zorder=3)

    # ── Description (below DIV_BOT) ────────────────────────────────────────
    ax.text(0.50, Y_DESC, DESCS[idx],
            ha='center', va='center', fontsize=9.5,
            color='#374151', linespacing=1.60, zorder=3)

    # ── Geometric diagram (diagram zone: DIV_BOT … DIV_TOP) ────────────────
    # All vertices, dots, arrows and labels confined to y ∈ [ZB=0.20, ZT=0.72]

    if idx == 0:  # ── REFLECTION ─────────────────────────────────────────────
        # Base triangle (faded grey)
        tri(ax, [B, G, W], GREY, lw=1.9)
        dot(ax, B, GREY, s=55)
        dot(ax, G, GREY, s=55)
        # Worst vertex highlighted
        dot(ax, W, c['main'], s=100)
        # Centroid marker
        cmark(ax, Cn, c['mid'])
        # Dashed guide: W → xr through centroid
        dguide(ax, W, xr, c['mid'])
        # Arrow and reflected point
        arrow(ax, W, xr, c['main'], lw=2.6)
        dot(ax, xr, c['mid'], s=130, z=10)
        # Labels
        vlabel(ax, B, 'B')
        vlabel(ax, G, 'G')
        vlabel(ax, W, 'W', bg=c['pale'], edge=c['main'], tc=c['main'], dy=-0.062)
        ax.text(xr[0]+0.07, xr[1], r'$x_r$',
                ha='left', va='center', fontsize=12,
                color=c['mid'], fontweight='bold')

    elif idx == 1:  # ── EXPANSION ───────────────────────────────────────────
        tri(ax, [B2, G2, W2], GREY, lw=1.9)
        dot(ax, B2, GREY, s=55); dot(ax, G2, GREY, s=55); dot(ax, W2, GREY, s=55)
        cmark(ax, Cn2, c['mid'])
        # x_r shown dimmed — expansion starts from here
        dot(ax, xr2, '#CBD5E1', s=70, z=7)
        ax.text(xr2[0]+0.065, xr2[1], r'$x_r$',
                ha='left', va='center', fontsize=9.5, color='#94A3B8')
        # Dashed guide centroid → xe, arrow xr → xe
        dguide(ax, Cn2, xe2, c['mid'])
        arrow(ax, xr2, xe2, c['main'], lw=2.6)
        dot(ax, xe2, c['mid'], s=130, z=10)
        vlabel(ax, B2, 'B')
        vlabel(ax, G2, 'G')
        vlabel(ax, W2, 'W', dy=-0.062)
        ax.text(xe2[0]+0.07, xe2[1], r'$x_e$',
                ha='left', va='center', fontsize=12,
                color=c['mid'], fontweight='bold')

    elif idx == 2:  # ── CONTRACTION ─────────────────────────────────────────
        tri(ax, [B, G, W], GREY, lw=1.9)
        dot(ax, B, GREY, s=55); dot(ax, G, GREY, s=55)
        dot(ax, W, c['main'], s=100)
        cmark(ax, Cn, c['mid'])
        arrow(ax, W, xci, c['main'], lw=2.6)
        dot(ax, xci, c['mid'], s=130, z=10)
        vlabel(ax, B, 'B')
        vlabel(ax, G, 'G')
        vlabel(ax, W, 'W', bg=c['pale'], edge=c['main'], tc=c['main'], dy=-0.062)
        ax.text(xci[0]+0.07, xci[1], r'$x_c$',
                ha='left', va='center', fontsize=12,
                color=c['mid'], fontweight='bold')

    elif idx == 3:  # ── SHRINK ──────────────────────────────────────────────
        # Ghost original triangle
        tri(ax, [B, G, W], GREY, lw=1.5, ls='--', alpha=0.38)
        dot(ax, G, GREY, s=50, z=6)
        dot(ax, W, GREY, s=50, z=6)
        # Shrink arrows: G → G'  and  W → W'
        arrow(ax, G, Gs, c['main'], lw=2.0)
        arrow(ax, W, Ws, c['main'], lw=2.0)
        # Smaller new triangle
        tri(ax, [B, Gs, Ws], c['main'], lw=2.3)
        dot(ax, B,  c['main'], s=115, z=10)
        dot(ax, Gs, c['mid'],  s=90,  z=9)
        dot(ax, Ws, c['mid'],  s=90,  z=9)
        # Vertex labels
        vlabel(ax, B,  'B',  bg=c['pale'], edge=c['main'], tc=c['main'])
        vlabel(ax, Gs, "G'", bg=c['pale'], edge=c['mid'],  tc=c['mid'])
        vlabel(ax, Ws, "W'", bg=c['pale'], edge=c['mid'],  tc=c['mid'], dy=-0.062)
        # Faint labels for original positions
        ax.text(G[0]+0.04, G[1]+0.050, 'G',
                ha='left', va='bottom', fontsize=8.5, color=GREY, style='italic')
        ax.text(W[0]+0.04, W[1]-0.046, 'W',
                ha='left', va='top',    fontsize=8.5, color=GREY, style='italic')

# ── Bottom legend ──────────────────────────────────────────────────────────────
LEG = [
    (PAL[0]['main'], '● Worst vertex  xw'),
    (PAL[1]['mid'],  '● New candidate point'),
    (GREY,           '● Best / Good  (unchanged)'),
    (PAL[2]['mid'],  '◆ Centroid  x̄'),
]
for k, (col, label) in enumerate(LEG):
    fig.text(0.09 + k*0.22, 0.014, label,
             ha='left', va='center', fontsize=9.5, color=col)
fig.add_artist(plt.Line2D([0.06, 0.94], [0.025, 0.025],
                           transform=fig.transFigure, color=DIV, lw=1.2))

# ── Export ─────────────────────────────────────────────────────────────────────
OUT = r'D:\单纯形-PID\docs\nm_operations.png'
plt.savefig(OUT, dpi=180, bbox_inches='tight', facecolor=BG, edgecolor='none')
plt.close()
print(f'Saved → {OUT}')
