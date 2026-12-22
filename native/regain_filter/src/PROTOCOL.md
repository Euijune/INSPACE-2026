# REGAIN filter command protocol

The filter reads one command per line on stdin and answers on stdout with lines that start with `A`. Initialization and sensor commands (`I` IMU, `F` frame features, `K` keyframe, `B`, `G`, `E`, ...) keep the GeoVINS v2 format. This document covers the commands and options added for REGAIN.

## Options

Append after the positional arguments:

```text
--regain-inflation none|fut|fut-capped|independent|shared|shared-no-landmarks|shared-vertical|shared-timeout|full|without-m5|without-m5-m2|m1-m4|without-m1
--regain-horizontal-cap-m <positive number>
```

`shared` is REGAIN (global translation inflation). Give `--regain-inflation none` explicitly for the no-inflation baseline; without the option the filter runs the legacy archive mode. The host passes one third of the matcher search radius as the horizontal cap (5 m in all reported runs). `--regain-yaw-cap-rad` is rejected.

Optional diagnostics: `--regain-expansion-events <tsv>`, `--regain-expansion-dump <path>`, `--regain-ladder-dump <path>`, `--regain-vio-dump <path>`, `--regain-covariance-checks <path>`. `--regain-position-process-noise <q m²/s>` (with `--regain-inflation none`) adds q·Δt to the east and north position process noise at every propagation; it is a comparison arm, not part of REGAIN.

## Geographic measurements of a keyframe pose

One command and one answer per line. The host numbers each matching response with a non-negative, increasing 64-bit `packet`. All candidates of a response share the packet number and the keyframe capture time. The host sends eligible candidates in rank order, waits for each decision, stops at the first acceptance, and holds the filter connection for the whole packet.

```text
YB <packet> <clone_t_s> <east_m> <north_m> <yaw_rad> <R00> <R01> <R02> <R10> <R11> <R12> <R20> <R21> <R22>
A YB <packet> <candidate_index> <decision> <nis> <r0> <r1> <r2> <S00> ... <S22> <threshold>
YE <packet>
A YE <packet> <decision> <tested> <gate_rejected> <inflated> <east_north_trace_added_m2> <yaw_variance_added_rad2> <fut_b> <horizontal_cap_reached> <yaw_cap_reached> <fut_cancellations>
```

- Time is the clone time held by the filter (s). Position is the camera centre in map coordinates; yaw is the map-plane heading of the IMU forward axis (east = 0, counter-clockwise positive). The camera position is predicted with the filter's camera–IMU lever arm. `R` and `S` are symmetric 3×3 (east, north, yaw), sent row-major; `R` must be positive definite.
- `A YB` returns the 0-based candidate index and one of `accepted`, `rejected`, `missing_clone`, `invalid`, `sequence_error`. With r = z − h(x) (yaw wrapped to ±π) and S = HPHᵀ + R, a candidate is applied when NIS ≤ 11.34 (χ²₃, 99 %). Rejections and errors leave state and covariance unchanged.
- `YE` is sent once per response, even with no candidates. The packet decision is `accepted`, `all_rejected`, `empty`, `untestable` or `sequence_error`. Inflation is attempted once, only for `all_rejected` (at least one candidate, all rejected by NIS). Re-sending a closed packet never inflates.
- `YE <packet> 0` closes a packet without inflation; hosts use it while the filter catches up after joint initialization.

## Inflation size and cap

Let λ_max be the largest eigenvalue of the current east–north position covariance and c_h the horizontal cap. The scale is b = 1 if λ_max ≥ c_h², otherwise b = min(2, c_h²/λ_max) (b = 2 if λ_max = 0).

- `fut`: P ← bP, symmetrized; cancelled (prior kept, counter incremented) if the smallest eigenvalue falls below −10⁻⁹ × max diagonal.
- `fut-capped`: P ← DPD with D_ii = √b, lowered to max(1, c_h/σ_i) for position elements (current IMU, clones, `GLOBAL_3D` landmarks) that would exceed the cap.
- `independent`: adds q = (b − 1)(P_EE + P_NN)/2 to the east and north variance of each position block separately.
- `shared` (REGAIN): adds q·B·Bᵀ, where B holds the common east/north translation directions of the current pose, every clone and every landmark (identity rows for `GLOBAL_3D`, the inverse-depth Jacobian for `GLOBAL_FULL_INVERSE_DEPTH`; anchor-relative landmarks are unaffected). This keeps relative geometry while letting the global translation move.
- Ablations: `shared-no-landmarks` (poses only), `shared-vertical` (east, north and up), `shared-timeout` (same operator as `shared`, triggered 10 s after joint initialization or the last acceptance instead of by rejection; the host sends `YI` once after catch-up and receives `A YI 1 <filter_time_s>`), and the ladder arms `full`, `without-m5`, `without-m5-m2`, `m1-m4`, `without-m1`.

## Method switching and branching

```text
YM <method>     → A YM <method>      switch the inflation method once (used right after joint initialization)
YS              → A YS <state dump>  write the complete filter state (used to branch replays from a common state)
YC              → A YC 1             covariance checks (with --regain-covariance-checks)
```
