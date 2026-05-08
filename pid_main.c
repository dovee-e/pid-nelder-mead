#include "pid_optimizer.h"

int main(void) {
    printf("=== PID Controller Auto-Tuning  (Nelder-Mead · Exact Dead Time) ===\n\n");

    /* ── 1. Plant parameters ──────────────────────────────────────────────
     *  Priority: read plant_params.txt (written by system_identification.py)
     *  Fallback: TCLab benchmark  (K=0.94 °C/%, tau=152 s, theta=18 s)
     *  Reference: https://github.com/APMonitor/tclab
     * ─────────────────────────────────────────────────────────────────── */
    PlantSpecs plant = {0.94, 152.0, 18.0};   /* TCLab representative defaults */

    if (read_plant_params(&plant, "plant_params.txt")) {
        printf("Plant parameters loaded from plant_params.txt\n");
    } else {
        printf("plant_params.txt not found — using TCLab defaults\n");
        printf("  Run: python system_identification.py  to identify from data\n\n");
    }
    printf("Plant: G(s) = %.4f / (%.1f s + 1)  *  exp(−%.1f s)\n\n",
           plant.K, plant.tau, plant.theta);

    /* ── 2. Ziegler-Nichols baseline (step-response method) ──────────────
     *  Kp = 1.2·tau/(K·theta)
     *  Ti = 2·theta          Ki = Kp/Ti
     *  Td = 0.5·theta        Kd = Kp·Td
     * ─────────────────────────────────────────────────────────────────── */
    double Kp_ZN = 1.2 * plant.tau / (plant.K * plant.theta);
    double Ti_ZN = 2.0 * plant.theta;
    double Td_ZN = 0.5 * plant.theta;
    double Ki_ZN = Kp_ZN / Ti_ZN;
    double Kd_ZN = Kp_ZN * Td_ZN;

    printf("Ziegler-Nichols PID:\n");
    printf("  Kp = %.4f\n  Ki = %.4f  (Ti = %.1f s)\n  Kd = %.4f  (Td = %.1f s)\n\n",
           Kp_ZN, Ki_ZN, Ti_ZN, Kd_ZN, Td_ZN);

    /* Simulate and save ZN response */
    double time_arr[N_STEPS], zn_out[N_STEPS];
    simulate_step_response(Kp_ZN, Ki_ZN, Kd_ZN, plant, time_arr, zn_out, N_STEPS);

    FILE *zf = fopen("zn_response.txt", "w");
    if (zf) {
        fprintf(zf, "# Ziegler-Nichols step response\n");
        fprintf(zf, "Kp_ZN = %f\nKi_ZN = %f\nKd_ZN = %f\n# Data\n",
                Kp_ZN, Ki_ZN, Kd_ZN);
        for (int i = 0; i < N_STEPS; i++)
            fprintf(zf, "%f %f\n", time_arr[i], zn_out[i]);
        fclose(zf);
    }

    /* ZN performance metrics */
    double r = 1.0, y_max_zn = 0.0, itae_zn = 0.0, settle_zn = 0.0;
    for (int i = 0; i < N_STEPS; i++) {
        if (zn_out[i] > y_max_zn) y_max_zn = zn_out[i];
        itae_zn += time_arr[i] * fabs(r - zn_out[i]) * DT;
    }
    for (int i = N_STEPS-1; i >= 0; i--)
        if (fabs(zn_out[i] - r) > 0.05*r) { settle_zn = time_arr[i]; break; }

    double ov_zn = (y_max_zn > r) ? (y_max_zn-r)/r*100.0 : 0.0;
    printf("ZN performance:  overshoot=%.1f%%  settle=%.0fs  ITAE=%.4f\n\n",
           ov_zn, settle_zn, itae_zn/(0.5*T_SIM*T_SIM*r));

    /* ── 3. Nelder-Mead optimisation ────────────────────────────────────── */
    printf("Running Nelder-Mead optimisation...\n");
    OptimizationResult result;
    nelder_mead_optimization(&result, plant, 1000, 1e-8);

    /* ── 4. Print results ───────────────────────────────────────────────── */
    printf("\n=== Optimisation complete ===\n");
    printf("Iterations   : %d\n", result.iterations);
    printf("Optimal PID  : Kp=%.4f   Ki=%.5f   Kd=%.3f\n",
           result.Kp, result.Ki, result.Kd);
    printf("Final cost   : %.6f\n", result.final_cost);
    printf("Overshoot    : %.1f%%\n",  result.overshoot);
    printf("Settling time: %.0f s\n",  result.settle_time);
    printf("ITAE (norm.) : %.4f\n",    result.itae);

    if (ov_zn > 0.0 || settle_zn > 0.0) {
        printf("\nImprovement vs ZN:\n");
        if (ov_zn > 0.0)
            printf("  Overshoot : %.1f%% → %.1f%%  (%.0f%% reduction)\n",
                   ov_zn, result.overshoot,
                   (ov_zn-result.overshoot)/ov_zn*100.0);
        if (settle_zn > 0.0)
            printf("  Settle    : %.0fs → %.0fs    (%.0f%% reduction)\n",
                   settle_zn, result.settle_time,
                   (settle_zn-result.settle_time)/settle_zn*100.0);
    }

    /* ── 5. Save results ────────────────────────────────────────────────── */
    save_optimization_results(result, plant, "optimization_results.txt");

    printf("\nOutput files:\n");
    printf("  optimization_results.txt   parameters + step-response time series\n");
    printf("  zn_response.txt            ZN baseline for comparison\n");
    printf("  cost_history.txt           convergence data\n");
    printf("\nNext step:  python pid_visualize.py\n");

    return 0;
}
