#ifndef PID_OPTIMIZER_H
#define PID_OPTIMIZER_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifndef PI
#define PI 3.14159265358979323846
#endif

/* ── FOPDT plant: G(s) = K/(tau·s+1) · exp(-theta·s) ── */
typedef struct {
    double K;       /* static gain (e.g. °C / % heater power)  */
    double tau;     /* dominant time constant (s)               */
    double theta;   /* pure dead time (s)                       */
} PlantSpecs;

/* ── Nelder-Mead vertex — all three parameters in log10 space ── */
typedef struct {
    double log_Kp;
    double log_Ki;
    double log_Kd;
    double cost;
} Vertex;

typedef struct {
    Vertex *vertices;
    int n_vertices;
    int n_params;
} Simplex;

typedef struct {
    double Kp;
    double Ki;
    double Kd;
    double final_cost;
    double overshoot;    /* percent, relative to setpoint               */
    double settle_time;  /* seconds to enter ±5 % band and stay         */
    double itae;         /* normalised ITAE = integral(t|e|dt)/(T·r)    */
    int    iterations;
} OptimizationResult;

/* ── Simulation parameters ─────────────────────────────────────────────────
 *  Sized for the TCLab benchmark (tau≈152 s, theta≈18 s).
 *  Exact dead-time is implemented via a circular delay buffer of length
 *  n_delay = round(theta/DT).  MAX_DELAY_STEPS caps the compile-time
 *  stack allocation; it must satisfy  MAX_DELAY_STEPS > theta_max/DT.
 *  With DT=0.5 s and theta_max≈100 s → MAX_DELAY_STEPS = 210.
 * ─────────────────────────────────────────────────────────────────────── */
#define T_SIM            1500.0   /* simulation window (s)               */
#define DT               0.5      /* RK4 integration step (s)            */
#define N_STEPS          3000     /* = T_SIM / DT                        */
#define MAX_DELAY_STEPS  210      /* max buffer length for dead time      */

/* ── Public API ─────────────────────────────────────────────────────────── */
int  read_plant_params(PlantSpecs *plant, const char *filename);

void simulate_step_response(double Kp, double Ki, double Kd,
                             PlantSpecs plant,
                             double *time_arr, double *output, int n_steps);

double pid_cost_function(double log_Kp, double log_Ki, double log_Kd,
                          PlantSpecs plant);

void initialize_simplex(Simplex *simplex, double *param_bounds);
void evaluate_simplex  (Simplex *simplex, PlantSpecs plant);
void sort_simplex      (Simplex *simplex);

void nelder_mead_optimization(OptimizationResult *result, PlantSpecs plant,
                               int max_iterations, double tolerance);

void save_optimization_results(OptimizationResult result, PlantSpecs plant,
                                const char *filename);

#endif /* PID_OPTIMIZER_H */
