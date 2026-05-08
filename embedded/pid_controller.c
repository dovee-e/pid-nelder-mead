/**
 * pid_controller.c  —  Lean PID implementation for embedded targets
 *
 * See pid_controller.h for documentation and integration guide.
 *
 * Features:
 *   • Derivative on measurement (no setpoint kick)
 *   • First-order low-pass filter on derivative (N-filter)
 *   • Anti-windup via conditional integration
 *
 * Cross-compile:
 *   arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 -std=c99 \
 *       -ffunction-sections -fdata-sections \
 *       -c pid_controller.c -o pid_controller.o
 */

#include "pid_controller.h"

/* Inline clamp — avoids pulling in <math.h> fminf/fmaxf */
static float clamp(float v, float lo, float hi) {
    return (v < lo) ? lo : (v > hi) ? hi : v;
}

void PID_Init(PIDController *pid,
              float kp, float ki, float kd,
              float i_limit, float out_limit) {
    pid->kp              = kp;
    pid->ki              = ki;
    pid->kd              = kd;
    pid->i_limit         = i_limit;
    pid->out_limit       = out_limit;
    pid->integral        = 0.0f;
    pid->prev_measurement = 0.0f;
    pid->deriv_state     = 0.0f;
    pid->initialized     = 0;
}

float PID_Update(PIDController *pid,
                 float setpoint, float measurement, float dt) {
    if (dt <= 0.0f) return 0.0f;

    float error = setpoint - measurement;

    /* ── Derivative on measurement with N-filter ──
     *   raw_de = -(measurement - prev_measurement)/dt
     *   filter time constant = 1/N  (1st-order low-pass)
     *   alpha = N*dt / (1 + N*dt) ∈ (0, 1)                              */
    float de = 0.0f;
    if (pid->initialized) {
        float raw_de = -(measurement - pid->prev_measurement) / dt;
        float alpha  = PID_N_FILTER * dt / (1.0f + PID_N_FILTER * dt);
        pid->deriv_state += alpha * (raw_de - pid->deriv_state);
        de = pid->deriv_state;
    }
    pid->prev_measurement = measurement;
    pid->initialized = 1;

    /* ── Proportional + Derivative ── */
    float output = pid->kp * error + pid->kd * de;

    /* ── Integral with anti-windup (clamping) ──
     *   Only accumulate when the output is not saturated.
     *   This prevents integrator wind-up against actuator limits. */
    float candidate = pid->integral + pid->ki * error * dt;
    float pre_sat   = output + candidate;

    if (pre_sat >  pid->out_limit && error > 0.0f) {
        /* Positive saturation: stop integrating upward */
    } else if (pre_sat < -pid->out_limit && error < 0.0f) {
        /* Negative saturation: stop integrating downward */
    } else {
        pid->integral = clamp(candidate, -pid->i_limit, pid->i_limit);
    }

    output += pid->integral;
    return clamp(output, -pid->out_limit, pid->out_limit);
}

void PID_Reset(PIDController *pid) {
    pid->integral          = 0.0f;
    pid->prev_measurement  = 0.0f;
    pid->deriv_state       = 0.0f;
    pid->initialized       = 0;
}
