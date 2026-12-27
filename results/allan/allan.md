Allan variance of the IMU at rest (allan.py). White noise has slope -0.50; log10 q is the white-noise density in THETA's units ((m/s^2)^2 s, (rad/s)^2 s).

| dataset | sensor | static s (stretches, longest) | N (tau = 1 s) | slope at 1 s | log10 q: Allan | THETA0 | tuned median [min, max] (runs) | bias instability (tau) |
|---|---|---|---:|---:|---:|---:|---|---|
| inavwhu/playground00 | accel | 68 (2, 43) | 2.55e-04 m/s/sqrt(s) | -0.69 | -7.19 | -5.40 | -5.34 [-9.40, -1.40] (50) | not reached by 14 s |
| inavwhu/playground00 | gyro | 68 (2, 43) | 3.69e-05 rad/sqrt(s) | -0.45 | -8.87 | -8.32 | -8.68 [-12.32, -5.47] (50) | not reached by 14 s |
| inavwhu/street00 | accel | 21 (1, 21) | 3.41e-04 m/s/sqrt(s) | -0.74 | -6.94 | -5.57 | -4.71 [-9.57, -1.57] (50) | not reached by 7 s |
| inavwhu/street00 | gyro | 21 (1, 21) | 3.84e-05 rad/sqrt(s) | -0.62 | -8.83 | -8.84 | -9.87 [-12.84, -4.84] (50) | not reached by 7 s |
| rig/carA | accel | no static stretch of 5 s | | | | -1.59 | | |
| rig/carA | gyro | no static stretch of 5 s | | | | -2.97 | | |
| rig/carB | accel | 7 (1, 7) | 1.42e-01 m/s/sqrt(s) | -0.97 | -1.69 | -2.34 | -1.30 [-6.34, -0.44] (50) | 1.26e-01 (1.6 s) |
| rig/carB | gyro | 7 (1, 7) | 4.35e-03 rad/sqrt(s) | -0.56 | -4.72 | -3.51 | -4.47 [-7.51, -2.92] (50) | not reached by 2 s |
| rig/carC | accel | 6 (1, 6) | 5.67e-02 m/s/sqrt(s) | +0.01 | -2.49 | -3.15 | -1.37 [-6.55, 0.23] (50) | 8.35e-02 (0.7 s) |
| rig/carC | gyro | 6 (1, 6) | 1.10e-02 rad/sqrt(s) | -0.49 | -3.92 | -4.71 | -5.39 [-8.71, -1.72] (50) | not reached by 2 s |
| ppc/nagoya_run1 | accel | 644 (13, 115) | 1.60e-03 m/s/sqrt(s) | -0.95 | -5.59 | -5.63 | -6.43 [-9.63, -2.60] (50) | 4.94e-04 (13.3 s) |
| ppc/nagoya_run1 | gyro | 644 (13, 115) | 9.00e-05 rad/sqrt(s) | -0.68 | -8.09 | -8.26 | -9.97 [-12.26, -5.28] (50) | not reached by 38 s |
| urbannav/odaiba | accel | 394 (8, 98) | 1.87e-03 m/s/sqrt(s) | -0.66 | -5.46 | -2.96 | -0.41 [-1.01, 1.04] (50) | not reached by 33 s |
| urbannav/odaiba | gyro | 394 (8, 98) | 1.05e-04 rad/sqrt(s) | -0.56 | -7.96 | -5.77 | -7.92 [-9.77, -5.25] (50) | 9.37e-05 (10.4 s) |
| cardiffnav/seq04 | accel | no static stretch of 5 s | | | | -2.63 | | |
| cardiffnav/seq04 | gyro | no static stretch of 5 s | | | | -5.16 | | |

The Allan-variance EKF of main.py: THETA0 of the dataset with these values in place:

- inavwhu/playground00: log_q_acc -7.19, log_q_gyro -8.87
- inavwhu/street00: log_q_acc -6.94, log_q_gyro -8.83
- rig/carA: log_q_acc -2.09, log_q_gyro -4.32 (mean of the other drives of this IMU)
- rig/carB: log_q_acc -1.69, log_q_gyro -4.72
- rig/carC: log_q_acc -2.49, log_q_gyro -3.92
- ppc/nagoya_run1: log_q_acc -5.59, log_q_gyro -8.09
- urbannav/odaiba: log_q_acc -5.46, log_q_gyro -7.96
- cardiffnav/seq04: log_q_acc -4.74, log_q_gyro -5.66, log_q_ba -9.38, log_q_bg -8.92 (published values)
