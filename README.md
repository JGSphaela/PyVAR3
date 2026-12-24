<img src="src/pyvar3/assets/logo.png" width="300" />

# PyVAR3 (v2 Headless Core & Optional PySide6 GUI)

Multi-parameter sweep measurement tool for semiconductor device characterization beyond vendor 2-variable (`VAR1`/`VAR2`) hardware limits, centered on a Qt-free v2 headless core supporting **Agilent/Keysight E5270B** (`E5281B` MPSMU / `E5287A` HRSMU), **B1500** FLEX analyzers, and **Lake Shore Model 335** controllers — plus an optional PySide6 + `pyqtgraph` desktop workbench (`pyvar3[gui]`).

> [!IMPORTANT] Hardware Qualification Status
> The v2 core (PR `#13`–`#14`) and optional GUI (PR 3) are currently verified **offline** against the `E5260-90010` (Ed. 4)-grounded FLEX simulator (`sim://e5270b`, `sim://b1500`, `sim://e5270b-resistor`) and `sim://model335`. Physical E5270B and Lake Shore Model 335 lab PC qualification (`probe`, `probe-thermal`, sacrificial resistor `hil-resistor`, golden captures, and reference MOSFET checks) remains the live hardware bring-up gate on Windows.

## Features (PR 1–3 — Headless Core, Speed, Thermal Control & Desktop GUI)

- **E5270B & B1500 FLEX Backends** (`CM 0` auto-cal suppression, comma-separated `FL`, standalone `FMT 21,1` / `11,1` / `1` / `5` / `15` / `25`, strict `StatusFlag` bitmask parsing & `199.999E+99` sentinel quarantine)
- **EasyEXPERT Speed Presets & `VAR2` Feasibility (`#2`, `#8`)** — `fast` / `balanced` / `precision` presets (`WAT` settling always preserved), independent `hsadc_*` / `hradc_*` mixed-ADC overrides, unchanged-bias `DV` elision, per-stage `SweepTimingSummary`, `docs/var2_feasibility.md`, and `pyvar3 benchmark` harness
- **Lake Shore Model 335 Thermal Control (`#9`)** — single-owner VISA backend, read-only `probe-thermal`, Kelvin unit & `TLIMIT` validation, zero-I/O cached `ThermalMonitor`, continuous-dwell `ThermalStabilizer` (error + OLS slope + freshness + ramp-done), separate electrical vs. thermal abort policies (`hold_current` default), `sim://model335` emulator, and `"junction_temperature_measured": false` provenance
- **Pre-Energize `PlanCompiler`** — validates module capabilities (`E5281B` `1 nA` min vs. `E5287A` `10 pA` / verified-ASU `1 pA`), `Icomp` derating, `>42 V` interlocks, differential stress, resolved default compliance, ADC `AIT` bounds, and `1,001`/`10,001` step caps *before* sending `CN`
- **Exclusive Session, Active Interrupt & Persistent `SafetyLatch`** — standalone `XE` + out-of-band `read_stb()` polling, `AB` → VISA Device Clear escalation, `IN` → bare `CL` → strict full-slot `LOP?`/`WZ?`/`ERR?` verification, and per-resource `UNKNOWN_OUTPUT_STATE` disk persistence
- **Durable Streaming `RunStore`** — chunked JSONL checkpoints, raw SHA-256 checksums, NTFS-safe atomic writes, explicit separation of commanded `set_*_V` vs. measured `meas_*`, thermal provenance columns, and torn CSV / raw-chunk recovery
- **3-Layer Offline Simulator & HIL Bring-Up CLI** — `probe`, `probe-thermal`, `validate`, `run`, `benchmark`, `hil-resistor`, `capture-golden`, `recover`, and `safe-shutdown`
- **Optional PySide6 + `pyqtgraph` GUI & Versioned Profiles (`#11`)** — `pyvar3-gui` (`pip install -e ".[gui]"`), shared `PlanCompiler`, `MeasurementProfile` v1 with strict validation/explicit migration/atomic save (no reusable output path persisted), bounded non-blocking live plotting with explicit `|I|` log mode, persistent Safety Rail + Emergency Stop, explicit-mapping legacy CSV importer, and optional Plotly 3D viewer (`pyvar3[plot]`)

## Installation

```bash
git clone https://github.com/JGSphaela/PyVAR3.git
cd PyVAR3
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Optional PySide6 + pyqtgraph desktop workbench (and optional Plotly 3D viewer)
pip install -e ".[dev,gui,plot]"
pyvar3-gui
```

Live GPIB/VISA hardware runs on the Windows lab PC require Keysight IO Libraries Suite (or NI-VISA on macOS/Linux). Offline simulator and tests run without Qt or VISA drivers.

## Quick Start (Headless v2 CLI & Python API)

### CLI (Simulator or Live VISA Resource)

```bash
# Validate an ExperimentPlan before energizing any channel
pyvar3 validate examples/plans/e5270b_nmos_idvg.json --backend sim-e5270b --json

# Run a conservative 4-terminal NMOS Id-Vg sweep offline
pyvar3 run examples/plans/e5270b_nmos_idvg.json --resource sim://e5270b --out-dir runs

# Read-only hardware identity & slot probe (Windows Lab PC bring-up step 1)
pyvar3 probe --resource sim://e5270b --backend e5270b --out hw_inventory.json

# Sacrificial resistor HIL validation (formats, compliance flags, in-flight abort + Force/Return check)
pyvar3 hil-resistor --resource sim://e5270b-resistor --force-slot 4 --sense-slot 5 \
  --expected-ohms 1000 --confirm-sacrificial-load --out-dir hil_runs

# Read-only Model 335 identity, sensor unit, loop mapping & TLIMIT probe
pyvar3 probe-thermal --resource sim://model335

# Coupled multi-temperature NMOS Id-Vg sweep offline
pyvar3 run examples/plans/e5270b_nmos_idvg_cryo_thermal.json \
  --resource sim://e5270b --thermal-resource sim://model335-fast --out-dir runs

# Offline speed/noise benchmark across fast/balanced/precision/legacy_v1
pyvar3 benchmark --resource sim://e5270b --backend e5270b --out-dir bench_runs --repeats 2

# Recover or inspect a RunStore directory / clear a latched fault after verified safe shutdown
pyvar3 recover <run_dir> --export-csv recovered.csv
pyvar3 safe-shutdown --resource <VISA_RESOURCE> --backend e5270b
```

Preset E5270B plans live in `examples/plans/`:
- `examples/plans/e5270b_resistor_check.json`
- `examples/plans/e5270b_nmos_idvg.json`
- `examples/plans/e5270b_nmos_idvg_fast_preset.json`
- `examples/plans/e5270b_nmos_idvg_cryo_thermal.json`
- `examples/plans/e5270b_pmos_idvg.json`
- `examples/plans/e5270b_nmos_idvd_vsub.json`

### Python API

```bash
python examples/run_e5270b_headless.py --resource sim://e5270b
```

```python
import json
from pathlib import Path
from pyvar3 import E5270BBackend, ExperimentPlan, RunStore, SweepEngine

plan = ExperimentPlan.from_dict(
    json.loads(Path("examples/plans/e5270b_nmos_idvg.json").read_text(encoding="utf-8"))
)
result = SweepEngine(E5270BBackend("sim://e5270b")).run(plan, "runs")
recovered = RunStore.recover(result.run_dir)
print(result.final_state, len(recovered.dataframe))
```

Note: Deprecated v1 scripts (`src/main.py`, old `src/` modules, and legacy example scripts) were removed during the v2 migration and remain accessible in git history at commit `f51f903`.

## Project Structure

```
src/pyvar3/
├── __init__.py
├── cli.py                       # Qt-free CLI (validate, run, probe, hil-resistor, safe-shutdown, recover)
├── exceptions.py                # Typed safety, protocol, timeout, and storage exceptions
├── assets/logo.png
├── instruments/
│   ├── capabilities.py          # E5281B/E5287A/B1500 capability tables & UNT? parsing
│   ├── flex_commands.py         # E5260-90010 audited FLEX command builders
│   ├── flex_parser.py           # Strict FMT 1/5/11/15/21/25 parser & sentinel quarantine
│   ├── safety.py                # CancellationToken, ShutdownReport & persistent SafetyLatch
│   ├── session.py               # Exclusive VisaSessionOwner & bounded TimeoutPolicy
│   ├── base.py                  # Shared SMUInstrumentBackend lifecycle & verified safe shutdown
│   ├── e5270b.py                # E5270BBackend (FMT 21,1 default)
│   └── b1500.py                 # B1500Backend (FMT 11,1 default)
├── experiment/
│   ├── plan.py                  # Versioned ExperimentPlan & ProtectionPolicy schema
│   └── compiler.py              # Pre-energize safety/hardware compiler & simultaneous check
├── engine/
│   └── sweep_engine.py          # Streaming N-D sweep orchestrator
├── storage/
│   ├── dataframe.py             # Shared chunk DataFrame assembly
│   ├── run_store.py             # Atomic chunks/manifest/raw SHA-256 RunStore & crash recovery
│   └── exporters.py             # Derivative CSV export with provenance header
├── sim/
│   ├── dut_models.py            # ResistorDUT, MosfetDUT, OpenCircuitDUT
│   ├── transport.py             # VisaTransport protocol & FaultInjectionConfig
│   └── flex_emulator.py         # Stateful FLEX protocol emulator
└── hil/
    └── bringup.py               # probe, hil-resistor, capture-golden, verified safe-shutdown

examples/
├── plans/                       # Conservative ±2V / 10mA E5270B ExperimentPlan presets
└── run_e5270b_headless.py       # Minimal headless Python example
tests/                           # Offline protocol, safety, compiler, RunStore & CLI tests
```

## Development

```bash
ruff check src tests examples
pytest tests/ -m "not gui and not hardware" -v --cov=pyvar3 --cov-report=term-missing
```

## Roadmap

- **PR 1 (Merged on `main` — `#4`, `#5`, `#6`, `#7`, `#10`, `#12` offline scope):** Headless P0 core, safety lifecycle, E5270B support, simulator & HIL kit
- **PR 2 (Merged on `main` — `#2`, `#8`, `#9` offline scope):** EasyEXPERT speed presets, mixed-ADC overrides, `VAR2` feasibility report (`docs/var2_feasibility.md`), `pyvar3 benchmark`, Lake Shore Model 335 thermal control & simulator
- **PR 3 (Current — `#11`, `#3` Phases 3–4 offline scope):** Optional PySide6 + `pyqtgraph` desktop GUI (`pyvar3-gui`), versioned `MeasurementProfile` v1, explicit legacy CSV importer, optional Plotly 3D viewer, and offscreen Qt CI job

## License

[GNU General Public License v3.0](LICENSE)
