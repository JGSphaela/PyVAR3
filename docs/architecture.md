# PyVAR3 v2 Architecture

## Overview

PyVAR3 v2 separates hardware-free experiment compilation, stateful instrument lifecycle management, crash-recoverable storage, and offline protocol simulation cleanly under `src/pyvar3/` with zero mandatory Qt/GUI runtime dependencies.

## Package Layers

```
+-------------------------------------------------------------------+
|                   Optional GUI Layer (pyvar3[gui])                |
|   pyvar3.gui (MainWindow, PlanEditorWidget, LivePlotWidget,       |
|               PlanPreviewDialog, CsvImportDialog, Viewer3DDialog) |
|   Qt-free view-models: plot_data, event_queue, safety_state       |
+-------------------------------------------------------------------+
|                     CLI & Automation Layer                         |
|   pyvar3.cli (validate, run, probe, probe-thermal, benchmark,     |
|               hil-resistor, capture-golden, recover, safe-shutdown)|
|   & pyvar3.hil.bringup                                            |
+-------------------------------------------------------------------+
|                   Experiment & Engine Layer                        |
|   experiment.plan (ExperimentPlan / ProtectionPolicy / Thermal)   |
|   experiment.profiles (MeasurementProfile v1, explicit migration) |
|   experiment.compiler (PlanCompiler -> CompiledExperimentPlan)    |
|   engine.sweep_engine (SweepEngine -> N-D host outer / XE inner)  |
+-------------------------------------------------------------------+
|                  Durability & Storage Layer                        |
|   storage.run_store (RunStore: manifest, status, chunks.jsonl,     |
|                      data.csv, raw/chunk_*.txt SHA-256 + recover) |
|   storage.dataframe (set_* vs meas_*/status_*/valid_*/comp_*)     |
|   storage.exporters (derivative CSV export)                       |
|   storage.legacy_import (explicit-mapping historical CSV import)  |
+-------------------------------------------------------------------+
|                 Instrument & Safety Core                           |
|   instruments.capabilities (E5281B / E5287A / ASU / B1500 tables)  |
|   instruments.flex_commands (E5260-90010 Ed. 4 pure encoders)      |
|   instruments.flex_parser (strict FMT 1/5/11/15/21/25 parser)      |
|   instruments.safety (CancellationToken, ShutdownReport,             |
|                       persistent SafetyLatch)                      |
|   instruments.session (VisaSessionOwner, TimeoutPolicy)            |
|   instruments.base / e5270b / b1500                                |
+-------------------------------------------------------------------+
|             Transport / Offline FLEX Simulator Layer               |
|   sim.transport (PyVISA / MockVisaTransport + FaultInjection)      |
|   sim.flex_emulator (E5270B / B1500 state, error queue, STB, DCL)  |
|   sim.dut_models (ResistorDUT, MosfetDUT, OpenCircuitDUT)          |
+-------------------------------------------------------------------+
```

## Measurement & Safety Lifecycle

1. **Pre-Flight Resource Check:** `SafetyLatch` loads any persisted `UNKNOWN_OUTPUT_STATE` fault for the normalized VISA resource before allowing `SweepEngine.run()` to energize outputs.
2. **Exclusive Session & Live Identity Probe:** `VisaSessionOwner` locks the normalized resource string with finite timeouts (`TimeoutPolicy`). Even when `--inventory` is supplied, `SweepEngine` executes read-only `*IDN?` and `UNT? 1` to confirm the live mainframe family, model, and slot modules match before sending output-enabling commands.
3. **Pre-Energize Compilation (`PlanCompiler`):** Validates terminal slot uniqueness, `E5281B` vs. `E5287A` (+ explicitly verified `E5288A` ASU) range limits, resolved compliance values (even when omitted under `require_explicit_compliance=False`), `Icomp` voltage derating, `>42 V` interlock flags, differential stress across `[0 V, sweep]`, active-ADC `AIT` bounds, buffer cap (`34,034`), and family `WV` step limits (`1,001` on E5270B; `10,001` on B1500).
4. **Streaming Outer / Interruptible Inner Sweep:**
   - Outer axes execute host-side `DV` constant-bias updates; the innermost axis executes hardware `WV` + standalone `XE`.
   - Completion is monitored out-of-band via `read_stb()`, never queued `*OPC?`.
   - Active aborts or poll/shutdown faults trigger `_interrupt_active_operation()` (`AB` with automatic escalation to VISA Device Clear if `Set Ready` cannot be confirmed).
   - Every chunk is fsynced (`raw/chunk_*.txt` → `data.csv` → `chunks.jsonl` → `status.json`) before invoking observer callbacks.
5. **Verified Safe Shutdown:** `verified_safe_shutdown()` interrupts any active `XE`, forces `IN` (0 V), sends bare `CL` (safe even above ±42 V), verifies full-slot `LOP?` (`00` across all 8/2/10 slots), `WZ? 2.00 == 0`, and `ERR? == 0`. Unconfirmed shutdowns persist `UNKNOWN_OUTPUT_STATE` across process restarts until cleared via `pyvar3 safe-shutdown`.

## Exception Hierarchy

```
PyVARError
├── TransportError (DeviceNotConnectedError, ResourceBusyError, CommunicationLostError)
├── InstrumentTimeoutError
├── ProtocolError (InstrumentError)
├── PlanValidationError (SafetyViolationError)
├── MeasurementAbortedError
├── SafetyLatchError
├── ShutdownError
└── StorageError
```

## Hardware Qualification Boundary

Live VISA communication on physical E5270B/B1500 hardware requires Phase B verification on the Windows lab PC (`pyvar3 probe`, `pyvar3 hil-resistor --confirm-sacrificial-load`, `pyvar3 capture-golden`, `pyvar3 benchmark --confirm-sacrificial-load`, and matched reference transistor sweeps against EasyEXPERT). Lake Shore Model 335 thermal acquisition (`src/pyvar3/instruments/model335*.py`, `src/pyvar3/thermal/stabilization.py`, `sim://model335`) is verified offline against simulated thermal dynamics and requires live Model 335 hardware validation before unattended cryogenic sweeps. The optional PySide6/`pyqtgraph` frontend (`pyvar3[gui]`, `pyvar3-gui`) and Plotly 3D viewer (`pyvar3[plot]`) share `PlanCompiler` and `SafetyLatch` with the CLI and are verified offline under `QT_QPA_PLATFORM=offscreen`; the default `pyvar3` wheel remains strictly Qt-free.

See [var2_feasibility.md](var2_feasibility.md) for the EasyEXPERT parity protocol and independent Cartesian `VAR2` analysis.
