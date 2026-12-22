# KOA FC changes

Every change to the flight controller, in order. Each state folder holds a full parameter dump (`params.params`), shell
reads and bench results taken at that point; the vendor firmware and the factory state are never modified.

| Folder | What it is |
|---|---|
| `vendor/` | Vendor firmware as shipped (PX4 1.16.2, `v1.16.2-1.0.1`) |
| `factory_state/` | Factory state, read on 2026-11-27 before any change |
| `state_2026-12-22_01_before_changes/` | Read on 2026-12-22 before the first change. Differs from the factory state only in the accelerometer calibration (`CAL_ACC0_*`, `CAL_ACC1_*`), done between 11-27 and 12-22 |
| `state_2026-12-22_02_imu250_telem2/` | After change 1 |

## Change 1 (2026-12-22): IMU rate and the companion link on TELEM2

Firmware unchanged (vendor). Set over USB with `tools/fc_params.py`, saved, rebooted.

| Parameter | Before | After | Why |
|---|---|---|---|
| `IMU_INTEG_RATE` | 200 | 250 | IMU output at 250 Hz, as the estimator received it in simulation |
| `MAV_1_CONFIG` | 0 | 102 | Second MAVLink instance on TELEM2, for the Xavier |
| `MAV_1_MODE` | (new) | 8 | External Vision mode: few streams, TIMESYNC enabled |

Created with defaults when the instance was enabled: `MAV_1_FLOW_CTRL` 2, `MAV_1_FORWARD` 0, `MAV_1_RADIO_CTL` 1,
`MAV_1_RATE` 0, `SER_TEL2_BAUD` 921600.

Bench over USB (`scripts/fc/bench_link.py`, HIGHRES_IMU requested at 250 Hz, 120 s):

| | Before | After |
|---|---:|---:|
| Received rate | 170 Hz | 200.5 Hz |
| Intervals over 1.5x nominal | 12,123 | 5,313 |
| Longest gap | 83 ms | 9.6 ms |
| IMU arrival delay median / p95 | 3.0 / 5.2 ms | 2.6 / 4.5 ms |
| ODOMETRY capture time error at PX4 | 0.24 ms | 0.17 ms |

The USB instance runs in Onboard mode with a 100 kB/s cap and a rate multiplier of 0.05 (`mavlink status`), so it
carries many other streams; the TELEM2 instance (External Vision, 46 kB/s, multiplier 1.0) is the one to measure for the
Xavier link.

To undo: set the three parameters back to their "Before" values (or load `state_2026-12-22_01_before_changes/params.params`)
and reboot.
