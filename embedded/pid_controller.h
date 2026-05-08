/**
 * pid_controller.h  —  Lean PID controller for embedded targets
 *
 * Designed for bare-metal ARM Cortex-M3/M4 (STM32, nRF5x, RP2040, …).
 * Constraints observed:
 *   • No dynamic memory allocation (malloc / new)
 *   • No file I/O, no printf
 *   • No C++ exceptions
 *   • C99-compatible
 *
 * Workflow:
 *   1. Run the PC optimiser (make optimize) to find Kp, Ki, Kd.
 *   2. Paste the optimal values into PID_KP / PID_KI / PID_KD below.
 *   3. Cross-compile:  make arm
 *   4. Link pid_controller.o into your firmware project.
 *
 * Usage (firmware main loop, called every DT seconds):
 *   PIDController pid;
 *   PID_Init(&pid, PID_KP, PID_KI, PID_KD, 100.0f, 100.0f);
 *
 *   // In ISR or timer callback:
 *   float output = PID_Update(&pid, setpoint, measured_value, dt_s);
 *   set_heater_power(output);          // apply to actuator
 */

#ifndef PID_CONTROLLER_H
#define PID_CONTROLLER_H

#ifdef __cplusplus
extern "C" {
#endif

/* ── Default optimal gains (overwrite after running the PC optimiser) ───── */
#ifndef PID_KP
#  define PID_KP  10.0f
#endif
#ifndef PID_KI
#  define PID_KI   0.05f
#endif
#ifndef PID_KD
#  define PID_KD  80.0f
#endif

/* ── Derivative low-pass filter coefficient (N-filter) ────────────────────
 *   Typical range 10–100; higher → less filtering, more noise sensitivity.
 *   Can be overridden at compile time: -DPID_N_FILTER=50.0f                */
#ifndef PID_N_FILTER
#  define PID_N_FILTER  20.0f
#endif

/* ── Controller state (one instance per control loop) ───────────────────── */
typedef struct {
    float kp;               /* proportional gain                          */
    float ki;               /* integral gain                              */
    float kd;               /* derivative gain                            */
    float integral;         /* accumulated integral term                  */
    float prev_measurement; /* previous measurement for D-on-M            */
    float deriv_state;      /* filtered derivative state (N-filter)       */
    float i_limit;          /* anti-windup: integral clamped to ±i_lim    */
    float out_limit;        /* output saturation: clamped to ±out_lim     */
    int   initialized;      /* 0 until first PID_Update call              */
} PIDController;

/* ── API ─────────────────────────────────────────────────────────────────── */

/**
 * PID_Init — initialise (or re-initialise) the controller.
 *   kp, ki, kd  : gains from the PC optimiser
 *   i_limit     : anti-windup limit for the integral term  (e.g. 100.0)
 *   out_limit   : saturation limit for the output           (e.g. 100.0)
 */
void  PID_Init  (PIDController *pid,
                 float kp, float ki, float kd,
                 float i_limit, float out_limit);

/**
 * PID_Update — call once per control interval.
 *   setpoint    : desired value
 *   measurement : current process value
 *   dt          : time since last call (seconds)
 *   returns     : controller output (saturated to ±out_limit)
 */
float PID_Update(PIDController *pid,
                 float setpoint, float measurement, float dt);

/**
 * PID_Reset — zero integral and derivative memory (e.g. after mode switch).
 */
void  PID_Reset (PIDController *pid);

#ifdef __cplusplus
}
#endif

#endif /* PID_CONTROLLER_H */
