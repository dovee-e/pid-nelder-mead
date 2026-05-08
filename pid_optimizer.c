#include "pid_optimizer.h"

/* ── Nelder-Mead coefficients ── */
#define ALPHA 1.0   /* reflection  */
#define BETA  2.0   /* expansion   */
#define GAMMA 0.5   /* contraction */
#define DELTA 0.5   /* shrink      */

/* ── Composite cost weights  J = W1·ITAE + W2·overshoot² + W3·settle ──
 *   Overshoot is penalised more heavily than speed for temperature-control
 *   applications where overshoot can damage the process.                  */
#define W1 0.4
#define W2 0.5
#define W3 0.1

/* ── Actuator physical limits (0–100 % heater power) ─────────────────── */
#define U_SAT_MIN  0.0
#define U_SAT_MAX  100.0

/* ── Derivative N-filter coefficient (low-pass cutoff ≈ N rad/s) ───────
 *   Typical range 10–100; higher → less filtering, more noise sensitivity */
#define N_FILTER 20.0

/* ────────────────────────────────────────────────────────────────────────
 * read_plant_params
 *   Reads K / tau / theta from a file written by system_identification.py.
 *   Format (one token per line):
 *       K     <value>
 *       tau   <value>
 *       theta <value>
 *   Returns 1 on success, 0 if the file cannot be opened.
 * ──────────────────────────────────────────────────────────────────────── */
int read_plant_params(PlantSpecs *plant, const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return 0;
    char key[32];
    double val;
    while (fscanf(f, "%31s %lf", key, &val) == 2) {
        if      (strcmp(key, "K")     == 0) plant->K     = val;
        else if (strcmp(key, "tau")   == 0) plant->tau   = val;
        else if (strcmp(key, "theta") == 0) plant->theta = val;
    }
    fclose(f);
    return 1;
}

/* ────────────────────────────────────────────────────────────────────────
 * simulate_step_response  — EXACT dead-time via circular delay buffer
 *
 * Plant decomposition:
 *   G(s) = K/(tau·s + 1) · exp(-theta·s)
 *
 *   Step 1 – first-order ODE (no approximation):
 *       tau · ẋ = -x + K·u      →   y_plant(t) = x(t)
 *
 *   Step 2 – pure dead time via circular buffer:
 *       y(t) = y_plant(t - theta)
 *       n_delay = round(theta / DT),   buffer length = n_delay + 1
 *
 *   The buffer is allocated on the stack (size MAX_DELAY_STEPS, compile-time
 *   constant) so there is zero heap allocation inside the cost function loop.
 *
 * PID (parallel form, forward-Euler integral, filtered derivative-on-measurement):
 *   e(t)  = r - y(t)
 *   u(t)  = Kp·e + Ki·∫e dt + Kd·D_filtered
 *   D_filtered = dt/(1/N+dt)·(raw_deriv − D_filtered)   (1st-order LP filter)
 *   raw_deriv  = −(y − y_prev)/dt                        (derivative on measurement)
 *   Actuator saturation [U_SAT_MIN, U_SAT_MAX] with anti-windup.
 * ──────────────────────────────────────────────────────────────────────── */
void simulate_step_response(double Kp, double Ki, double Kd,
                             PlantSpecs plant,
                             double *time_arr, double *output, int n_steps) {
    /* Dead-time buffer -------------------------------------------------- */
    int n_delay = (int)round(plant.theta / DT);
    if (n_delay < 1)                    n_delay = 1;
    if (n_delay >= MAX_DELAY_STEPS) {
        fprintf(stderr,
                "ERROR: theta/DT = %d >= MAX_DELAY_STEPS (%d). "
                "Increase MAX_DELAY_STEPS in pid_optimizer.h and recompile.\n",
                n_delay, MAX_DELAY_STEPS);
        exit(1);
    }
    int buf_size = n_delay + 1;

    double y_buf[MAX_DELAY_STEPS];      /* stack-allocated, zero-initialised */
    memset(y_buf, 0, buf_size * sizeof(double));
    int write_pos = 0;

    /* Controller & plant state ------------------------------------------ */
    double x               = 0.0;      /* first-order state: y_plant = x   */
    double integral         = 0.0;
    double prev_measurement = 0.0;      /* for derivative on measurement   */
    double deriv_state      = 0.0;      /* filtered derivative (N-filter)  */
    int    initialized      = 0;
    const double r  = 1.0;             /* unit-step setpoint               */

    /* Pre-compute N-filter coefficient (constant per simulation) */
    double alpha_n = N_FILTER * DT / (1.0 + N_FILTER * DT);

    for (int i = 0; i < n_steps; i++) {
        time_arr[i] = i * DT;

        /* ── Read delayed output (n_delay steps ago) ── */
        int read_pos = (write_pos + 1) % buf_size;
        double y     = y_buf[read_pos];
        output[i]    = y;

        /* ── PID ── */
        double e = r - y;

        /* Derivative on measurement with N-filter (no setpoint kick) */
        double de = 0.0;
        if (initialized) {
            double raw_de = -(y - prev_measurement) / DT;
            deriv_state += alpha_n * (raw_de - deriv_state);
            de = deriv_state;
        }
        prev_measurement = y;
        initialized = 1;

        double u = Kp * e + Ki * integral + Kd * de;

        /* ── Actuator saturation ── */
        if (u > U_SAT_MAX) u = U_SAT_MAX;
        if (u < U_SAT_MIN) u = U_SAT_MIN;

        /* ── Anti-windup: conditional integration ──
         *   If u is pegged at a limit and error pushes in the same
         *   direction, integrator is frozen to prevent windup.          */
        int windup_pos = (u >= U_SAT_MAX && e > 0.0);
        int windup_neg = (u <= U_SAT_MIN && e < 0.0);
        if (!windup_pos && !windup_neg)
            integral += e * DT;

        /* ── RK4 for first-order plant:  tau·ẋ = -x + K·u ── */
        double k1 = (-x               + plant.K * u) / plant.tau;
        double k2 = (-(x+0.5*DT*k1)  + plant.K * u) / plant.tau;
        double k3 = (-(x+0.5*DT*k2)  + plant.K * u) / plant.tau;
        double k4 = (-(x+    DT*k3)  + plant.K * u) / plant.tau;
        x += DT / 6.0 * (k1 + 2.0*k2 + 2.0*k3 + k4);

        /* ── Store current plant output into delay buffer ── */
        y_buf[write_pos] = x;
        write_pos = (write_pos + 1) % buf_size;
    }
}

/* ────────────────────────────────────────────────────────────────────────
 * pid_cost_function  — composite, continuous, no flat regions
 *
 *   J = W1·J_ITAE + W2·J_overshoot + W3·J_settle
 *
 *   J_ITAE     = integral(t·|e|, 0..T) / (0.5·T²·r)  normalised to [0,1]
 *                (max occurs when y≡0 → ∫t·r dt = 0.5·T²·r)
 *   J_overshoot = [(y_max-r)/r]²  if y_max > r      continuous square penalty
 *   J_settle   = T_settle / T_SIM                    normalised to [0,1]
 *
 *  Returns 1e6 for unstable/diverging responses.
 * ──────────────────────────────────────────────────────────────────────── */
double pid_cost_function(double log_Kp, double log_Ki, double log_Kd,
                          PlantSpecs plant) {
    double Kp = pow(10.0, log_Kp);
    double Ki = pow(10.0, log_Ki);
    double Kd = pow(10.0, log_Kd);

    double time_arr[N_STEPS], out[N_STEPS];
    simulate_step_response(Kp, Ki, Kd, plant, time_arr, out, N_STEPS);

    /* Divergence guard */
    double y_end = out[N_STEPS - 1];
    if (isnan(y_end) || isinf(y_end) || fabs(y_end) > 20.0) return 1e6;

    const double r   = 1.0;
    const double band = 0.05 * r;
    double itae       = 0.0;
    double y_max      = out[0];
    double settle_time = 0.0;

    for (int i = 0; i < N_STEPS; i++) {
        itae += time_arr[i] * fabs(r - out[i]) * DT;
        if (out[i] > y_max) y_max = out[i];
    }
    for (int i = N_STEPS - 1; i >= 0; i--) {
        if (fabs(out[i] - r) > band) { settle_time = time_arr[i]; break; }
    }

    double J_itae      = itae / (0.5 * T_SIM * T_SIM * r);
    double ov          = (y_max > r) ? (y_max - r) / r : 0.0;
    double J_overshoot = ov * ov;
    double J_settle    = settle_time / T_SIM;

    return W1 * J_itae + W2 * J_overshoot + W3 * J_settle;
}

/* ────────────────────────────────────────────────────────────────────────
 * Simplex helpers  (structure unchanged from original PN2 code)
 * ──────────────────────────────────────────────────────────────────────── */
void initialize_simplex(Simplex *simplex, double *param_bounds) {
    double Kp_lo = param_bounds[0], Kp_hi = param_bounds[1];
    double Ki_lo = param_bounds[2], Ki_hi = param_bounds[3];
    double Kd_lo = param_bounds[4], Kd_hi = param_bounds[5];

    simplex->vertices[0].log_Kp = Kp_lo + (Kp_hi-Kp_lo)*(rand()/(double)RAND_MAX);
    simplex->vertices[0].log_Ki = Ki_lo + (Ki_hi-Ki_lo)*(rand()/(double)RAND_MAX);
    simplex->vertices[0].log_Kd = Kd_lo + (Kd_hi-Kd_lo)*(rand()/(double)RAND_MAX);

    double sKp = (Kp_hi-Kp_lo)*0.10;
    double sKi = (Ki_hi-Ki_lo)*0.10;
    double sKd = (Kd_hi-Kd_lo)*0.10;

    for (int i = 1; i < simplex->n_vertices; i++) {
        simplex->vertices[i] = simplex->vertices[0];
        if (i == 1) simplex->vertices[i].log_Kp += sKp;
        if (i == 2) simplex->vertices[i].log_Ki += sKi;
        if (i == 3) simplex->vertices[i].log_Kd += sKd;
        if (simplex->vertices[i].log_Kp > Kp_hi) simplex->vertices[i].log_Kp -= 2*sKp;
        if (simplex->vertices[i].log_Ki > Ki_hi) simplex->vertices[i].log_Ki -= 2*sKi;
        if (simplex->vertices[i].log_Kd > Kd_hi) simplex->vertices[i].log_Kd -= 2*sKd;
    }
}

void evaluate_simplex(Simplex *simplex, PlantSpecs plant) {
    for (int i = 0; i < simplex->n_vertices; i++)
        simplex->vertices[i].cost = pid_cost_function(
            simplex->vertices[i].log_Kp,
            simplex->vertices[i].log_Ki,
            simplex->vertices[i].log_Kd, plant);
}

void sort_simplex(Simplex *simplex) {
    for (int i = 0; i < simplex->n_vertices - 1; i++)
        for (int j = 0; j < simplex->n_vertices - i - 1; j++)
            if (simplex->vertices[j].cost > simplex->vertices[j+1].cost) {
                Vertex tmp        = simplex->vertices[j];
                simplex->vertices[j]   = simplex->vertices[j+1];
                simplex->vertices[j+1] = tmp;
            }
}

/* ────────────────────────────────────────────────────────────────────────
 * nelder_mead_optimization
 *   Searches log10(Kp) × log10(Ki) × log10(Kd) space.
 *   Bounds cover the range expected for typical FOPDT industrial processes.
 *   A restart mechanism (up to MAX_RESTARTS) escapes shallow local minima.
 * ──────────────────────────────────────────────────────────────────────── */
void nelder_mead_optimization(OptimizationResult *result, PlantSpecs plant,
                               int max_iterations, double tolerance) {
    const int n_params   = 3;
    const int n_vertices = n_params + 1;

    /* log10 search bounds
     *   Kp : 0.1 ~ 100      → [-1, 2]
     *   Ki : 0.001 ~ 2      → [-3, 0.3]   (extended to handle high-gain plants)
     *   Kd : 1   ~ 1000     → [ 0, 3] */
    double param_bounds[] = { -1.0, 2.0,   -3.0, 0.3,   0.0, 3.0 };

    Simplex simplex;
    simplex.n_vertices = n_vertices;
    simplex.n_params   = n_params;
    simplex.vertices   = (Vertex *)malloc(n_vertices * sizeof(Vertex));
    double *cost_hist  = (double *)malloc(max_iterations * sizeof(double));

    srand((unsigned int)time(NULL));

    /* Initialise simplex centred on ZN gains — guarantees a finite-cost
     * starting point so that the global-best tracker starts from a workable
     * solution rather than the random 1e6 that a random initialisation often
     * produces for plants where the stable region is small.                 */
    {
        double Kp0 = 1.2 * plant.tau / (plant.K * plant.theta);
        double Ki0 = Kp0 / (2.0 * plant.theta);
        double Kd0 = Kp0 * (0.5 * plant.theta);
        double lKp = log10(Kp0);
        double lKi = log10(Ki0 > 1e-9 ? Ki0 : 1e-9);
        double lKd = log10(Kd0 > 1e-9 ? Kd0 : 1e-9);
        /* clamp to search space */
        if (lKp < param_bounds[0]) lKp = param_bounds[0];
        if (lKp > param_bounds[1]) lKp = param_bounds[1];
        if (lKi < param_bounds[2]) lKi = param_bounds[2];
        if (lKi > param_bounds[3]) lKi = param_bounds[3];
        if (lKd < param_bounds[4]) lKd = param_bounds[4];
        if (lKd > param_bounds[5]) lKd = param_bounds[5];

        double step = 0.5;   /* ×3.2 / ÷3.2 in each direction in log10 space */
        simplex.vertices[0].log_Kp = lKp;
        simplex.vertices[0].log_Ki = lKi;
        simplex.vertices[0].log_Kd = lKd;
        for (int i = 1; i < n_vertices; i++) {
            simplex.vertices[i] = simplex.vertices[0];
            if (i == 1) simplex.vertices[i].log_Kp += step;
            if (i == 2) simplex.vertices[i].log_Ki += step;
            if (i == 3) simplex.vertices[i].log_Kd += step;
            if (simplex.vertices[i].log_Kp > param_bounds[1]) simplex.vertices[i].log_Kp -= 2*step;
            if (simplex.vertices[i].log_Ki > param_bounds[3]) simplex.vertices[i].log_Ki -= 2*step;
            if (simplex.vertices[i].log_Kd > param_bounds[5]) simplex.vertices[i].log_Kd -= 2*step;
        }
    }
    evaluate_simplex(&simplex, plant);

    /* Global best tracker — preserved across restarts */
    double gbest_Kp   = simplex.vertices[0].log_Kp;
    double gbest_Ki   = simplex.vertices[0].log_Ki;
    double gbest_Kd   = simplex.vertices[0].log_Kd;
    double gbest_cost = simplex.vertices[0].cost;

    int iteration = 0, restarts = 0;
    const int MAX_RESTARTS = 4;

    /* Path log — records best vertex after every NM step (real 3D trajectory) */
    FILE *path_file = fopen("simplex_path.txt", "w");
    if (path_file) {
        fprintf(path_file, "iter restart lKp lKi lKd cost\n");
        /* Log ZN starting point (iter = -1, restart = -1) */
        fprintf(path_file, "-1 -1 %.6f %.6f %.6f %.6f\n",
                gbest_Kp, gbest_Ki, gbest_Kd, gbest_cost);
    }

    while (iteration < max_iterations) {
        sort_simplex(&simplex);
        cost_hist[iteration] = simplex.vertices[0].cost;

        /* Log current best vertex every iteration */
        if (path_file)
            fprintf(path_file, "%d %d %.6f %.6f %.6f %.6f\n",
                    iteration, restarts,
                    simplex.vertices[0].log_Kp,
                    simplex.vertices[0].log_Ki,
                    simplex.vertices[0].log_Kd,
                    simplex.vertices[0].cost);

        /* Update global best */
        if (simplex.vertices[0].cost < gbest_cost) {
            gbest_cost = simplex.vertices[0].cost;
            gbest_Kp   = simplex.vertices[0].log_Kp;
            gbest_Ki   = simplex.vertices[0].log_Ki;
            gbest_Kd   = simplex.vertices[0].log_Kd;
        }

        if (iteration % 100 == 0)
            printf("  [%4d]  cost=%.5f  Kp=%.3f  Ki=%.5f  Kd=%.2f\n",
                   iteration, gbest_cost,
                   pow(10.0, gbest_Kp),
                   pow(10.0, gbest_Ki),
                   pow(10.0, gbest_Kd));

        if (gbest_cost < 1e-6) { iteration++; break; }

        /* Convergence: std-dev of vertex costs */
        double mean = 0.0;
        for (int i = 0; i < n_vertices; i++) mean += simplex.vertices[i].cost;
        mean /= n_vertices;
        double var = 0.0;
        for (int i = 0; i < n_vertices; i++)
            var += (simplex.vertices[i].cost - mean)*(simplex.vertices[i].cost - mean);
        double std = sqrt(var / n_vertices);

        if (std < tolerance) {
            if (gbest_cost > 0.005 && restarts < MAX_RESTARTS) {
                double step = 0.3 + 0.2 * restarts;

                if (restarts == MAX_RESTARTS - 1) {
                    /* Final restart: deterministic low-Ki sweep.
                     * High Ki causes overshoot; shifting ~1 log-decade lower
                     * reliably explores the well-damped basin when all random
                     * restarts have converged to a high-overshoot local minimum. */
                    double lKi_lo = gbest_Ki - 1.0;
                    if (lKi_lo < param_bounds[2]) lKi_lo = param_bounds[2];
                    printf("  Smart restart %d/%d — low-Ki sweep (Ki=%.4f, step=%.1f)\n",
                           restarts + 1, MAX_RESTARTS, pow(10.0, lKi_lo), step);
                    simplex.vertices[0].log_Kp = gbest_Kp;
                    simplex.vertices[0].log_Ki = lKi_lo;
                    simplex.vertices[0].log_Kd = gbest_Kd;
                    for (int i = 1; i < n_vertices; i++) {
                        simplex.vertices[i].log_Kp = gbest_Kp + 0.5*(2.0*rand()/RAND_MAX-1.0);
                        simplex.vertices[i].log_Ki = lKi_lo  + 0.5*(2.0*rand()/RAND_MAX-1.0);
                        simplex.vertices[i].log_Kd = gbest_Kd + 0.5*(2.0*rand()/RAND_MAX-1.0);
                        if (simplex.vertices[i].log_Kp < param_bounds[0]) simplex.vertices[i].log_Kp = param_bounds[0];
                        if (simplex.vertices[i].log_Kp > param_bounds[1]) simplex.vertices[i].log_Kp = param_bounds[1];
                        if (simplex.vertices[i].log_Ki < param_bounds[2]) simplex.vertices[i].log_Ki = param_bounds[2];
                        if (simplex.vertices[i].log_Ki > param_bounds[3]) simplex.vertices[i].log_Ki = param_bounds[3];
                        if (simplex.vertices[i].log_Kd < param_bounds[4]) simplex.vertices[i].log_Kd = param_bounds[4];
                        if (simplex.vertices[i].log_Kd > param_bounds[5]) simplex.vertices[i].log_Kd = param_bounds[5];
                    }
                } else {
                    /* Random restart: perturb around global best */
                    printf("  Smart restart %d/%d around best (cost=%.4f, step=%.1f)\n",
                           restarts + 1, MAX_RESTARTS, gbest_cost, step);
                    simplex.vertices[0].log_Kp = gbest_Kp;
                    simplex.vertices[0].log_Ki = gbest_Ki;
                    simplex.vertices[0].log_Kd = gbest_Kd;
                    for (int i = 1; i < n_vertices; i++) {
                        simplex.vertices[i].log_Kp = gbest_Kp + step*(2.0*rand()/RAND_MAX-1.0);
                        simplex.vertices[i].log_Ki = gbest_Ki + step*(2.0*rand()/RAND_MAX-1.0);
                        simplex.vertices[i].log_Kd = gbest_Kd + step*(2.0*rand()/RAND_MAX-1.0);
                        if (simplex.vertices[i].log_Kp < param_bounds[0]) simplex.vertices[i].log_Kp = param_bounds[0];
                        if (simplex.vertices[i].log_Kp > param_bounds[1]) simplex.vertices[i].log_Kp = param_bounds[1];
                        if (simplex.vertices[i].log_Ki < param_bounds[2]) simplex.vertices[i].log_Ki = param_bounds[2];
                        if (simplex.vertices[i].log_Ki > param_bounds[3]) simplex.vertices[i].log_Ki = param_bounds[3];
                        if (simplex.vertices[i].log_Kd < param_bounds[4]) simplex.vertices[i].log_Kd = param_bounds[4];
                        if (simplex.vertices[i].log_Kd > param_bounds[5]) simplex.vertices[i].log_Kd = param_bounds[5];
                    }
                }
                evaluate_simplex(&simplex, plant);
                restarts++;
                continue;
            }
            break;
        }

        /* ── Centroid of best n vertices ── */
        Vertex cen = {0, 0, 0, 0};
        for (int i = 0; i < n_vertices-1; i++) {
            cen.log_Kp += simplex.vertices[i].log_Kp;
            cen.log_Ki += simplex.vertices[i].log_Ki;
            cen.log_Kd += simplex.vertices[i].log_Kd;
        }
        cen.log_Kp /= (n_vertices-1);
        cen.log_Ki /= (n_vertices-1);
        cen.log_Kd /= (n_vertices-1);

        Vertex *worst = &simplex.vertices[n_vertices-1];

        /* ── Reflection ── */
        Vertex xr;
        xr.log_Kp = cen.log_Kp + ALPHA*(cen.log_Kp - worst->log_Kp);
        xr.log_Ki = cen.log_Ki + ALPHA*(cen.log_Ki - worst->log_Ki);
        xr.log_Kd = cen.log_Kd + ALPHA*(cen.log_Kd - worst->log_Kd);
        xr.cost   = pid_cost_function(xr.log_Kp, xr.log_Ki, xr.log_Kd, plant);

        if (xr.cost < simplex.vertices[0].cost) {
            /* ── Expansion ── */
            Vertex xe;
            xe.log_Kp = cen.log_Kp + BETA*(xr.log_Kp - cen.log_Kp);
            xe.log_Ki = cen.log_Ki + BETA*(xr.log_Ki - cen.log_Ki);
            xe.log_Kd = cen.log_Kd + BETA*(xr.log_Kd - cen.log_Kd);
            xe.cost   = pid_cost_function(xe.log_Kp, xe.log_Ki, xe.log_Kd, plant);
            *worst = (xe.cost < xr.cost) ? xe : xr;
        } else if (xr.cost < simplex.vertices[n_vertices-2].cost) {
            *worst = xr;
        } else {
            /* ── Contraction ── */
            Vertex xc;
            int inside = (xr.cost >= worst->cost);
            if (inside) {
                xc.log_Kp = cen.log_Kp - GAMMA*(cen.log_Kp - worst->log_Kp);
                xc.log_Ki = cen.log_Ki - GAMMA*(cen.log_Ki - worst->log_Ki);
                xc.log_Kd = cen.log_Kd - GAMMA*(cen.log_Kd - worst->log_Kd);
            } else {
                xc.log_Kp = cen.log_Kp + GAMMA*(xr.log_Kp - cen.log_Kp);
                xc.log_Ki = cen.log_Ki + GAMMA*(xr.log_Ki - cen.log_Ki);
                xc.log_Kd = cen.log_Kd + GAMMA*(xr.log_Kd - cen.log_Kd);
            }
            xc.cost = pid_cost_function(xc.log_Kp, xc.log_Ki, xc.log_Kd, plant);

            if (xc.cost < (inside ? worst->cost : xr.cost)) {
                *worst = xc;
            } else {
                /* ── Shrink ── */
                Vertex *best = &simplex.vertices[0];
                for (int i = 1; i < n_vertices; i++) {
                    simplex.vertices[i].log_Kp = best->log_Kp + DELTA*(simplex.vertices[i].log_Kp - best->log_Kp);
                    simplex.vertices[i].log_Ki = best->log_Ki + DELTA*(simplex.vertices[i].log_Ki - best->log_Ki);
                    simplex.vertices[i].log_Kd = best->log_Kd + DELTA*(simplex.vertices[i].log_Kd - best->log_Kd);
                }
                /* Vertices[0] is unchanged — re-evaluate only i=1..n-1 */
                for (int i = 1; i < n_vertices; i++) {
                    simplex.vertices[i].cost = pid_cost_function(
                        simplex.vertices[i].log_Kp,
                        simplex.vertices[i].log_Ki,
                        simplex.vertices[i].log_Kd, plant);
                }
            }
        }
        iteration++;
    }

    /* ── Extract global best result ── */
    sort_simplex(&simplex);
    if (simplex.vertices[0].cost < gbest_cost) {
        gbest_cost = simplex.vertices[0].cost;
        gbest_Kp   = simplex.vertices[0].log_Kp;
        gbest_Ki   = simplex.vertices[0].log_Ki;
        gbest_Kd   = simplex.vertices[0].log_Kd;
    }
    result->Kp         = pow(10.0, gbest_Kp);
    result->Ki         = pow(10.0, gbest_Ki);
    result->Kd         = pow(10.0, gbest_Kd);
    result->final_cost = gbest_cost;
    result->iterations = iteration;

    /* Compute metrics for the optimal parameters */
    double time_arr[N_STEPS], out[N_STEPS];
    simulate_step_response(result->Kp, result->Ki, result->Kd, plant,
                           time_arr, out, N_STEPS);
    double r = 1.0, y_max = out[0], itae = 0.0, settle = 0.0;
    for (int i = 0; i < N_STEPS; i++) {
        if (out[i] > y_max) y_max = out[i];
        itae += time_arr[i] * fabs(r - out[i]) * DT;
    }
    for (int i = N_STEPS-1; i >= 0; i--)
        if (fabs(out[i] - r) > 0.05*r) { settle = time_arr[i]; break; }

    result->overshoot   = (y_max > r) ? (y_max-r)/r*100.0 : 0.0;
    result->settle_time = settle;
    result->itae        = itae / (0.5 * T_SIM * T_SIM * r);

    /* Write cost history */
    FILE *cf = fopen("cost_history.txt", "w");
    if (cf) {
        for (int i = 0; i < iteration; i++)
            fprintf(cf, "%d %f\n", i, cost_hist[i]);
        fclose(cf);
    }

    if (path_file) fclose(path_file);
    free(simplex.vertices);
    free(cost_hist);
}

/* ────────────────────────────────────────────────────────────────────────
 * save_optimization_results
 *   Writes parameters, metrics, and the full optimal step-response time
 *   series.  Python reads this file for visualisation.
 * ──────────────────────────────────────────────────────────────────────── */
void save_optimization_results(OptimizationResult result, PlantSpecs plant,
                                const char *filename) {
    FILE *f = fopen(filename, "w");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); return; }

    fprintf(f, "# PID Auto-Tuning Results (Nelder-Mead, exact dead time)\n");
    fprintf(f, "Kp = %f\n", result.Kp);
    fprintf(f, "Ki = %f\n", result.Ki);
    fprintf(f, "Kd = %f\n", result.Kd);
    fprintf(f, "final_cost = %f\n",  result.final_cost);
    fprintf(f, "overshoot = %f\n",   result.overshoot);
    fprintf(f, "settle_time = %f\n", result.settle_time);
    fprintf(f, "itae = %f\n",        result.itae);
    fprintf(f, "iterations = %d\n",  result.iterations);
    fprintf(f, "plant_K = %f\n",     plant.K);
    fprintf(f, "plant_tau = %f\n",   plant.tau);
    fprintf(f, "plant_theta = %f\n", plant.theta);
    fprintf(f, "# Time(s) Output\n");

    double time_arr[N_STEPS], out[N_STEPS];
    simulate_step_response(result.Kp, result.Ki, result.Kd, plant,
                           time_arr, out, N_STEPS);
    for (int i = 0; i < N_STEPS; i++)
        fprintf(f, "%f %f\n", time_arr[i], out[i]);

    fclose(f);
}
