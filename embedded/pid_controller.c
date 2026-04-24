/**
 * pid_controller.c  —  Lean PID implementation for embedded targets
 *
 * See pid_controller.h for documentation and integration guide.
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
    pid->kp          = kp;
    pid->ki          = ki;
    pid->kd          = kd;
    pid->i_limit     = i_limit;
    pid->out_limit   = out_limit;
    pid->integral    = 0.0f;
    pid->prev_error  = 0.0f;
    pid->initialized = 0;
}

float PID_Update(PIDController *pid,
                 float setpoint, float measurement, float dt) {
    if (dt <= 0.0f) return 0.0f;

    float error = setpoint - measurement;

    /* ── Derivative (backward difference, derivative-on-error) ── */
    float derivative = 0.0f;
    if (pid->initialized) {
        derivative = (error - pid->prev_error) / dt;
    }
    /* On first call: derivative = 0  (no kick from sudden setpoint change) */
    pid->prev_error  = error;
    pid->initialized = 1;

    /* ── Proportional + Derivative ── */
    float output = pid->kp * error + pid->kd * derivative;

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
    pid->integral    = 0.0f;
    pid->prev_error  = 0.0f;
    pid->initialized = 0;
}
