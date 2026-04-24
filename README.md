# PID Auto-Tuning via Nelder-Mead Simplex

**PID gains optimised from real step-response data recorded by the
[APMonitor TCLab](https://github.com/APMonitor/tclab) hardware (BYU Hedengren Lab)**

---

## Visual Demonstrations

### Step Response: ZN vs Nelder-Mead Optimal

The animation below interpolates the PID gains from the Ziegler-Nichols starting
point towards the Nelder-Mead optimal solution, showing how the step response
transforms from oscillatory to well-damped.

![Step response improvement animation](docs/response_improvement.gif)

### Nelder-Mead Optimizer — Real 3-D Trajectory

The animation shows the **actual path** logged from the C optimiser
(`pid_optimizer.c`) through the full 3-D parameter space
log₁₀(Kp) × log₁₀(Ki) × log₁₀(Kd).
Each colour is one restart phase; the final red phase is the deterministic
low-Ki sweep that escapes the local minimum and converges to the global optimum.

![3-D real optimizer path](docs/simplex_path_3d.gif)

> Generate these GIFs on your machine:
> ```bash
> python generate_animations.py   # step-response GIF (requires Pillow)
> python make_3d_path.py          # 3-D path GIF (requires Pillow, pandas)
> ```

---

## Quick Start

```bash
# 1. Download real TCLab step-response data  (no login required)
python download_dataset.py          # fetches from APMonitor / BYU

# 2. Identify FOPDT plant parameters
python system_identification.py     # handles multi-step experiments; R² > 0.999

# 3. Build and run the Nelder-Mead optimiser
make
./pid_autotuning                    # reads plant_params.txt automatically

# 4. Visualise results
python pid_visualize.py

# 5. Generate animated GIFs  (optional)
python generate_animations.py   # step-response GIF
python make_3d_path.py          # 3-D real C-optimizer path GIF

# ── Or run the full pipeline in one command ──
make pipeline
```

> **No hardware required.** `download_dataset.py` fetches a real multi-step
> TCLab experiment from APMonitor / BYU (`tclab_data2.txt`, 601 s, four Q1 steps).

---

## Pipeline Overview

![Pipeline overview diagram](docs/pipeline_diagram.png)

---

## Engineering Motivation

Industrial PID loops are ubiquitous yet chronically mis-tuned:

| Statistic | Source |
|---|---|
| > 90 % of process control loops use PID | Åström & Hägglund, *Control Eng. Practice* |
| Only ~20 % are correctly tuned | IntechOpen control survey |
| 20–30 % run in full manual mode | Valmet plant audit data |
| ZN method targets 25 % amplitude decay → inherently ≥ 40 % overshoot | Ziegler & Nichols, 1942 |

Manual tuning fails because Kp, Ki, Kd are coupled: faster rise worsens
overshoot; eliminating steady-state error slows settling. Dead time makes
this near-impossible — the loop cannot feel the effect of a change for θ seconds.

---

## Mathematical Model

### Plant — FOPDT (First-Order Plus Dead Time)

Covers ≈ 80 % of industrial single-loop processes (temperature, pressure, flow, level):

$$G(s) = \frac{K}{\tau s + 1}\, e^{-\theta s}$$

| Symbol | Physical meaning | Real TCLab value |
|---|---|---|
| K | Static gain (°C / % heater) | 1.10 °C/% |
| τ | Dominant time constant | 222 s |
| θ | Pure dead time | 11 s |

### Exact Dead-Time Simulation — No Padé Approximation

The standard 1st-order Padé approximation replaces `exp(−θs)` with a rational
function that introduces a **right-half-plane zero**, causing:

- An artificial initial undershoot that does not exist in the real plant
- An unrealistically short apparent settling time (4.8 s for a τ = 60 s plant)

This project uses an **exact circular delay buffer**:

$$\tau\,\dot{x} = -x + K u \quad \text{(RK4, no approximation)}$$

$$y(t) = x(t - n\,\Delta t), \qquad n = \operatorname{round}\!\left(\frac{\theta}{\Delta t}\right)$$

The buffer stores the last $n$ plant outputs on the stack — zero heap allocation,
zero approximation error beyond the $\Delta t = 0.5\,\text{s}$ discretisation.

### PID Controller (Parallel Form)

$$u(t) = K_p\, e(t) \;+\; K_i \int_0^t e\,d\tau \;+\; K_d\,\frac{de}{dt}$$

$$e(t) = r - y(t)$$

### Composite Cost Function

$$\boxed{J = 0.4\; J_\text{ITAE} \;+\; 0.5\; J_\text{overshoot}^2 \;+\; 0.1\; J_\text{settle}}$$

| Term | Formula | Note |
|---|---|---|
| $J_\text{ITAE}$ | $\displaystyle\frac{1}{T\cdot r}\int_0^T t\,\lvert e(t)\rvert\,dt$ | normalised, $\in(0,1)$ |
| $J_\text{overshoot}$ | $\displaystyle\left(\frac{y_{\mathrm{max}} - r}{r}\right)^2$ if $y_{\mathrm{max}} > r$ | continuous square penalty |
| $J_\text{settle}$ | $T_\text{settle}\;/\;T$ | normalised settling time |

The **continuous square penalty** on overshoot is critical.
A binary (0 / 1) threshold creates large flat regions where gradient-free
algorithms cannot navigate.

Weights $W_2 = 0.5 > W_1 = 0.4$ reflect a temperature-control priority:
overshoot is more damaging than slow response (thermal stress, material damage).

---

## Algorithm — Nelder-Mead Simplex

### Why Gradient-Free?

The cost function $J(K_p, K_i, K_d)$ has **no analytical gradient**:

1. $e^{-\theta s}$ makes the closed-loop characteristic equation transcendental
   → infinitely many poles → no closed-form time-domain $y(t)$
2. Without $y(t)$ in closed form, $\partial J/\partial K_p$ cannot be computed
3. $J$ is a **black-box function**: parameters → simulation → scalar

### The Four Operations

The Nelder-Mead algorithm maintains a **simplex** — a geometric shape with
n+1 vertices in n-dimensional space (triangle in 2D, tetrahedron in 3D).
At each step it performs one of four operations on the **worst** vertex:


![Nelder-Mead simplex operations diagram](docs/nm_operations.png)

### Why Log₁₀ Space?

PID gains span 3–4 decades: $K_p \in [0.1,\,100]$, $K_i \in [0.001,\,2]$, $K_d \in [1,\,1000]$.
In linear space the simplex degenerates into a sliver aligned with the
largest-scale parameter, making it blind to changes in small parameters.

Searching in $\log_{10}(K_p) \times \log_{10}(K_i) \times \log_{10}(K_d)$ gives each gain equal
geometric weight: a step of 0.5 in log-space corresponds to a factor of $\sqrt{10} \approx 3.2\times$
regardless of the gain's absolute magnitude.

### Initialisation and Restart Strategy

| Phase | Action |
|---|---|
| Initial simplex | Centred on Ziegler-Nichols gains — a known finite-cost starting point |
| Convergence check | std-dev of vertex costs < 10⁻⁸ |
| Smart restart (×4) | Perturb around global best with growing step 0.3 → 0.9 in log₁₀ units |
| Global best tracker | Preserved across all restarts — never loses the best solution found |

Starting from ZN instead of random is crucial: random initialisation often
lands in the unstable region (cost = 10⁶), from which restarts cannot escape.

---

## Results

Benchmark on **real APMonitor TCLab hardware data** (K = 1.10, τ = 222 s, θ = 11 s),
identified from a 190-second truncated step response (R² = 0.9996):

| Metric | Ziegler-Nichols | Nelder-Mead Optimal | Improvement |
|---|---|---|---|
| Overshoot | 72.7 % | **2.4 %** | **−97 %** |
| Settling time (±5 %) | 77 s | **25 s** | **−68 %** |
| ITAE (normalised) | 0.557 | 0.123 | −78 % |
| Cost J | 0.373 | 0.051 | **−86 %** |
| Computation time | — | < 5 s (PC) | — |

Optimal PID: **Kp = 14.68, Ki = 0.0504, Kd = 60.66**

Convergence completes within 400–600 iterations.
The key insight: ZN gives aggressive tuning (Kp ≈ 21.5) that causes 73 %
overshoot. The optimizer finds a less aggressive but well-damped solution with
a much lower Ki (0.05 vs 0.96), eliminating overshoot while still settling
faster than ZN.

![PID Auto-Tuning Results](PID_AutoTuning_Results.png)

---

## System Identification

`system_identification.py` fits a FOPDT model to any step-response CSV:

1. **Detect** the largest step change in the input column
2. **Truncate** at the next step change (common in multi-step experiments)
3. **Estimate** initial guesses from the 63 % crossing (τ₀) and 5 % crossing (θ₀)
4. **Fit jointly** when the window is truncated before steady state:
   - Full window → 2-parameter `curve_fit` (K from steady-state ratio)
   - Truncated window → 3-parameter `curve_fit` (K, τ, θ simultaneously)

```
Identified:  K = 1.1013  τ = 221.6 s  θ = 11.2 s  R² = 0.9996
```

---

## Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| FOPDT model assumed | Higher-order or underdamped plants poorly captured | Use 2nd-order SOPDT for resonant systems |
| Nelder-Mead can stall in local minima | Suboptimal result | Restart mechanism (increase `MAX_RESTARTS`) |
| T_SIM fixed at 1500 s | Very slow plants (τ > 600 s) need longer window | Increase `T_SIM` and `N_STEPS` in `pid_optimizer.h` |
| Noise-free simulation | Real derivative action degrades with sensor noise | Add derivative filter (N-filter) in embedded PID |
| Short identification window (190 s for 222 s plant) | K accuracy depends on truncated-response fit | Collect longer single-step experiments |

---

## Embedded Deployment

`embedded/pid_controller.c` targets bare-metal ARM Cortex-M:
- No `malloc`, no `printf`, no floating-point library dependencies
- Anti-windup clamping prevents integrator saturation against actuator limits
- Derivative-on-error with first-call initialisation (no kick on setpoint change)

```bash
# 1. Run the PC optimiser, note the output:
#       Optimal PID: Kp=14.6752   Ki=0.05040   Kd=60.660

# 2. Edit embedded/pid_controller.h:
#       #define PID_KP  14.6752f
#       #define PID_KI   0.0504f
#       #define PID_KD  60.660f

# 3. Cross-compile (requires arm-none-eabi-gcc):
make arm
# → embedded/pid_controller.o  (~800 bytes .text, zero heap)

# 4. Link into your STM32 / nRF5x / RP2040 project:
arm-none-eabi-gcc your_main.c embedded/pid_controller.o \
    -T STM32F103.ld -o firmware.elf
arm-none-eabi-objcopy -O binary firmware.elf firmware.bin
```

```c
#include "embedded/pid_controller.h"

PIDController pid;

void control_init(void) {
    PID_Init(&pid, PID_KP, PID_KI, PID_KD,
             /*i_limit=*/100.0f, /*out_limit=*/100.0f);
}

/* Call from 500 ms timer ISR */
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim) {
    float temp     = read_temperature_sensor();   /* °C */
    float setpoint = 50.0f;
    float power    = PID_Update(&pid, setpoint, temp, 0.5f);
    set_heater_pwm((uint16_t)power);
}
```

---

## Project Structure

```
pid-autotuning/
├── data/
│   └── step_response_data.csv     Real TCLab hardware experiment (via download)
├── docs/
│   ├── simplex_path_3d.gif        Real 3-D C-optimizer trajectory (make_3d_path.py)
│   └── response_improvement.gif   Step response improvement animation (generate_animations.py)
├── embedded/
│   ├── pid_controller.h           Lean embedded PID API
│   └── pid_controller.c           ARM Cortex-M implementation (anti-windup, no malloc)
├── pure_py_version/               Original pure-Python prototype (reference)
├── pid_optimizer.h                FOPDT structs, simulation constants
├── pid_optimizer.c                Circular-buffer dead time + Nelder-Mead core
├── pid_main.c                     Entry point: reads plant_params.txt, runs optimiser
├── pid_visualize.py               3-panel visualisation (response / convergence / sensitivity)
├── generate_animations.py         Generates step-response GIF (requires Pillow)
├── make_3d_path.py                Generates 3-D real-path GIF from simplex_path.txt
├── system_identification.py       FOPDT curve-fitting from multi-step CSV
├── download_dataset.py            Fetches real APMonitor TCLab data (no login)
├── generate_dataset.py            Synthesises TCLab-like data (offline fallback)
├── Makefile                       Native build + ARM cross-compile + pipeline target
└── README.md
```

---

## Dataset

`data/step_response_data.csv` is downloaded from a **real hardware experiment**
by the Hedengren Lab at Brigham Young University:

| Source | Columns | License |
|---|---|---|
| `apmonitor.com/pdc/uploads/Main/tclab_data2.txt` | Time, Q1, Q2, T1, T2 | Public, no auth |

The script uses Q1 (heater %) and T1 (temperature °C).
The experiment contains four Q1 step changes over 600 s;
the identification uses only the largest step (0 → 80 % at t ≈ 9 s)
and truncates at the next step (t = 199 s).

**Using your own data:** replace the CSV with any file containing
`time_s, heater_pct, temperature_C` and re-run `system_identification.py`.

Reference: Hedengren, J. (2020). *Temperature Control Laboratory (TCLab).*
[APMonitor/tclab](https://github.com/APMonitor/tclab)

---

## References

1. Åström, K.J. & Hägglund, T. (1995). *PID Controllers: Theory, Design, and Tuning.* ISA.
2. Ziegler, J.G. & Nichols, N.B. (1942). Optimum Settings for Automatic Controllers. *Trans. ASME*, 64, 759–768.
3. Priyambodo, T.K. et al. (2021). Optimizing PID control using the Nelder-Mead method. *IEEE Access*.
4. Lagarias, J.C. et al. (1998). Convergence Properties of the Nelder-Mead Simplex Method. *SIAM J. Optim.*, 9(1), 112–147.
5. Nelder, J.A. & Mead, R. (1965). A Simplex Method for Function Minimization. *Computer Journal*, 7(4), 308–313.
6. Hedengren, J. (2020). Temperature Control Laboratory. https://github.com/APMonitor/tclab
