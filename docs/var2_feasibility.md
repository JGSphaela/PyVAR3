# Independent `VAR2` Feasibility Report & EasyEXPERT Parity Protocol

References: GitHub Issues `#2`, `#8`, Keysight E5260/E5270 Programming Guide (`E5260-90010`, Ed. 4), Keysight B1500 Programming Guide (`9018-01851`).

## 1. Executive Summary

- **FLEX has NO native independent nested Cartesian `VAR2` staircase sweep command.**
- `MM 2` secondary sweep parameters (`WSV`/`WSI`) and `MM 16` multi-channel `WNX` channels are **synchronous lockstep axes** that step point-by-point alongside `VAR1` — they are *not* equivalent to holding an outer bias (`VAR2`) constant across an entire inner curve.
- **Safety & scientific rule:** PyVAR3 **never** silently substitutes a synchronous `WNX`/`WSV` sweep for an independent `outer_axes` specification.
- **Canonical execution path:** Host-looped `DV` + standalone `XE` with **unchanged-bias `DV` elision** (`skip_unchanged=True` on curves `> 0` inside an already-energized sweep block).

## 2. Manual Findings: Synchronous vs. Independent Sweeps

| Mechanism | FLEX Command(s) | Behavior | Cartesian `VAR2` Equivalent? |
| --- | --- | --- | --- |
| Primary staircase sweep | `WV` / `WI` (`MM 16`, `XE`) | Single fast hardware inner sweep axis (`1,001` max on E5270B, `10,001` on B1500) | Inner `VAR1` only |
| Synchronous secondary axis | `WSV` / `WSI` (`MM 2`), `WNX` (`MM 16`) | Steps synchronously in lockstep with `VAR1` (e.g., `VAR1' = a·VAR1 + b`) | **No** — cannot hold `VAR2` constant per curve |
| Internal program memory | `ST` / `END` / `DO` / `RU` (2,000 programs / 40,000 cmds) | Stores command blocks locally to remove GPIB command transfer/parse overhead | Possible batching, **not** native nested `VAR2` (see Section 3) |
| Host-loop curve family | `DV` (outer) + `XE` (inner) per curve | Holds `VAR2..VARN` constant across each full hardware `WV` curve | **Yes** — exact EasyEXPERT Cartesian grid |

## 3. Why Program Memory (`ST`/`END`/`DO`) Is Deferred Behind Host-Loop `DV` + `XE`

Batching multiple curves inside `ST`/`END`/`DO` introduces concrete conflicts with PyVAR3's P0 durability and safety contracts:

1. **Output Buffer Cap (`Error 260`):** E5270B holds at most `34,034` output items before overflowing; multi-curve families easily exceed this unless drained curve-by-curve.
2. **4-Entry `ERR?` Queue:** Unread error codes drop after 4 entries, risking silent loss of `227` (auto-abort) or compliance/interlock faults mid-family.
3. **Streaming Durability (`RunStore`):** Flushing raw bytes, SHA-256 checksums, `data.csv`, and `chunks.jsonl` per curve limits crash blast radius to one inner sweep.
4. **Responsive Cancellation & Thermal Integrity:** Graceful stop-after-curve cancellation (`1st SIGINT`) and per-curve bounded-age Model 335 temperature snapshots require control to return to the host between curves.

## 4. Implemented Optimizations (PR 2 of 3)

1. **Named EasyEXPERT Acquisition Presets (`src/pyvar3/experiment/presets.py`):**
   - `fast`: `HSADC` (`AAD ch,0`), `AIT 0,0,1`, `AZ 0` (simultaneous-eligible with fixed negative `RI`/`RV`).
   - `balanced`: `HSADC` (`AAD ch,0`), `AIT 0,2,1` (1 PLC line-noise rejection), `AZ 0` (simultaneous-eligible with fixed negative `RI`/`RV`).
   - `precision`: `HRADC` (`AAD ch,1`), `AIT 1,0,6`, `AZ 1` (sequential per channel).
   - Presets **never** zero out `WAT` settling times or weaken compliance/abort/validity guarantees.
2. **Independent Mixed-ADC `AIT` Configuration:** Per-ADC `hsadc_mode`/`hsadc_n` and `hradc_mode`/`hradc_n` overrides plus per-terminal `adc_type` overrides allow mixing e.g. `HSADC` Drain with `HRADC` Gate without colliding on one `(adc_mode, adc_n)` pair.
3. **Unchanged-Bias `DV` Elision:** On curves `> 0` within an energized sweep block, `SweepEngine` passes `skip_unchanged=True` to `set_constant_biases()`, skipping `DV` writes for slots whose verified `(source_range_code, voltage_v, current_compliance_a, comp_polarity, i_comp_range)` already matches. Direct callers keep default `skip_unchanged=False`.
4. **Per-Stage Timing Telemetry:** Every run records `config_s`, `outer_bias_s`, `acquisition_s`, `readback_parse_s`, `persistence_s`, `thermal_wait_s`, `shutdown_s`, `total_wall_s`, and `dv_commands_elided` in `RunResult.timing_summary` and `status.json`.

## 5. Windows Lab PC EasyEXPERT Parity Protocol (Phase B Hardware Gate)

Offline simulator runs (`is_simulated: true`, `hardware_parity_verified: false`) validate software overhead, preset compilation, timing buckets, and noise/hysteresis reporting, **not** physical throughput parity. On the Windows lab PC with physical E5270B (`GPIB1::16::INSTR`) and sacrificial `1 kΩ` load + reference MOSFET:

1. Run PyVAR3 benchmarks **one confirmed fixture per invocation**, rewiring between fixtures:
   ```powershell
   # Fixture 1: 1 kOhm reference resistor (slots 4, 5)
   pyvar3 benchmark --resource "GPIB1::16::INSTR" --backend e5270b `
     --fixture resistor_1k --confirm-fixture resistor_1k `
     --force-slot 4 --sense-slot 5 --expected-ohms 1000 `
     --repeats 3 --out-dir bench_live_resistor --confirm-sacrificial-load

   # Rewire: disconnect load, leave Probe slot open
   pyvar3 benchmark --resource "GPIB1::16::INSTR" --backend e5270b `
     --fixture open_input --confirm-fixture open_input `
     --force-slot 4 --sense-slot 5 `
     --repeats 3 --out-dir bench_live_open --confirm-sacrificial-load

   # Rewire: connect reference MOSFET (explicitly confirm Gate/Drain/Source/Bulk slots)
   pyvar3 benchmark --resource "GPIB1::16::INSTR" --backend e5270b `
     --fixture mosfet --confirm-fixture mosfet `
     --gate-slot 4 --drain-slot 1 --source-slot 2 --bulk-slot 3 `
     --repeats 3 --out-dir bench_live_mosfet --confirm-sacrificial-load
   ```
   Each repeat preserves its full raw `RunStore` under `<out-dir>/raw_runs/`, retains per-repeat timings in `benchmark_report.json`, excludes invalid/compliance-limited points from noise and hysteresis statistics, and reports `acquisition_points_per_s`, `sweep_active_points_per_s`, and `end_to_end_points_per_s` separately.
2. Capture matched EasyEXPERT datasets on the exact same voltage grid, `AAD`, `AIT`, `AZ`, `RI`/`RV`, `WAT`/`WT`, and measured terminal set across each fixture:
   - `1 kΩ` reference resistor (`resistor_1k`)
   - Open-input / low-current leakage (`open_input_leakage`)
   - MOSFET on-state, subthreshold, forward/reverse double sweep, and `VAR2` family (`mosfet_family_var2_host`)
3. Compare wall-clock throughput (`points_per_s`), repeated-run noise (`std`, `IQR`), forward/reverse hysteresis delta, signed currents, and status flags against tolerances agreed with hardware owners. Target initial throughput: **`>= 90%`** of EasyEXPERT where equivalent hardware configuration is supported.
