"""Tests for continuous-dwell thermal stabilization state machine (#9)."""

from __future__ import annotations

import threading
from datetime import datetime, timezone

import pytest

from pyvar3.exceptions import (
    MeasurementAbortedError,
    ThermalFaultError,
    ThermalTimeoutError,
)
from pyvar3.experiment.plan import ThermalStabilizationPolicy
from pyvar3.instruments.model335 import (
    Model335Backend,
    ThermalMonitor,
    ThermalReading,
    ThermalSnapshot,
)
from pyvar3.instruments.model335_commands import (
    HeaterStatus,
    OutputControlMode,
    ThermalReadingStatusFlag,
)
from pyvar3.instruments.safety import CancellationToken
from pyvar3.sim.model335_emulator import Model335Emulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport
from pyvar3.thermal.stabilization import ThermalStabilizer, wait_for_stabilization


def _snap(
    seq: int,
    mono_s: float,
    temp_k: float,
    *,
    rdgst: int = 0,
    alarm_high: bool = False,
    alarm_low: bool = False,
    is_ramping: bool = False,
    heater_status: HeaterStatus = HeaterStatus.NO_ERROR,
    comm_ok: bool = True,
    consec_errs: int = 0,
    control_channel: str | None = "A",
    control_mode: OutputControlMode | None = OutputControlMode.CLOSED_LOOP_PID,
) -> ThermalSnapshot:
    now_utc = datetime.now(timezone.utc).isoformat()
    valid = comm_ok and rdgst == 0
    return ThermalSnapshot(
        captured_utc=now_utc,
        captured_monotonic_s=mono_s,
        sequence_id=seq,
        readings={
            "A": ThermalReading(
                channel="A",
                sensor_label="stage",
                temperature_k=temp_k if valid else float("nan"),
                raw_status_code=rdgst,
                status_flags=ThermalReadingStatusFlag(rdgst & 0xF1),
                is_valid=valid,
                units="K",
                timestamp_utc=now_utc,
                monotonic_s=mono_s,
                sequence_id=seq,
                alarm_high=alarm_high,
                alarm_low=alarm_low,
            )
        },
        control_loop=1,
        control_channel=control_channel,
        setpoint_value=100.0,
        setpoint_units="KELVIN",
        ramp_enabled=is_ramping,
        ramp_rate_k_per_min=10.0,
        is_ramping=is_ramping,
        heater_range=3,
        heater_output_pct=20.0,
        heater_status=heater_status,
        comm_ok=comm_ok,
        consecutive_comm_errors=consec_errs,
        control_mode=control_mode,
    )


def test_stabilizer_requires_continuous_dwell_resets_on_drift_slope_stale_and_alarm() -> None:
    pol = ThermalStabilizationPolicy(
        tolerance_k=0.1,
        max_slope_k_per_min=0.2,
        slope_window_s=10.0,
        min_slope_samples=3,
        min_slope_span_s=2.0,
        dwell_s=4.0,
        timeout_s=60.0,
        max_sample_age_s=2.0,
        require_ramp_complete=True,
        max_consecutive_comm_errors=2,
    )
    stab = ThermalStabilizer(100.0, pol, control_channel="A")

    # Ramp in progress blocks dwell even when right on setpoint.
    res = stab.evaluate(_snap(1, 0.0, 100.0, is_ramping=True), now_s=0.0)
    assert res.stabilized is False and res.reason == "ramp_in_progress"

    # Build steady window; dwell starts at t=2.0.
    assert stab.evaluate(_snap(2, 1.0, 100.0), now_s=1.0).reason == "insufficient_slope_window"
    assert stab.evaluate(_snap(3, 2.0, 100.0), now_s=2.0).reason == "insufficient_slope_window"
    d0 = stab.evaluate(_snap(4, 3.0, 100.0), now_s=3.0)
    assert d0.reason == "dwelling" and d0.dwell_elapsed_s == pytest.approx(0.0)

    # Single excursion at t=5.0 resets dwell to 0!
    exc = stab.evaluate(_snap(5, 5.0, 100.25), now_s=5.0)
    assert exc.reason == "tolerance_exceeded"
    assert exc.dwell_resets == 1

    # Return to setpoint with steep slope -> slope_exceeded resets/blocks dwell.
    s_hi = stab.evaluate(_snap(6, 6.0, 100.0), now_s=6.0)
    assert s_hi.reason in ("slope_exceeded", "dwelling")

    # Stale reading clears window and blocks dwell.
    stale = stab.evaluate(_snap(7, 7.0, 100.0), now_s=12.0)
    assert stale.reason == "stale_sample"

    # Sensor alarm invalidates reading.
    alarm = stab.evaluate(_snap(8, 13.0, 100.0, rdgst=128), now_s=13.0)
    assert alarm.reason.startswith("invalid_sensor_status:")

    # Fresh stable window achieves dwell across 4.0s continuously.
    for seq, t in ((9, 14.0), (10, 15.0), (11, 16.0), (12, 18.0), (13, 20.0)):
        out = stab.evaluate(_snap(seq, t, 100.01), now_s=t)
    assert out.stabilized is True
    assert out.dwell_elapsed_s >= 4.0

    # Heater fault raises immediately.
    with pytest.raises(ThermalFaultError, match="SHORT"):
        stab.evaluate(_snap(14, 21.0, 100.0, heater_status=HeaterStatus.SHORT), now_s=21.0)

    # Comm errors raise once threshold reached.
    with pytest.raises(ThermalFaultError, match="communication lost"):
        stab.evaluate(_snap(15, 22.0, 100.0, comm_ok=False, consec_errs=2), now_s=22.0)


def test_wait_for_stabilization_with_simulated_overshoot_cancel_and_timeout() -> None:
    emu = Model335Emulator(
        initial_temp_k=300.0,
        natural_freq_hz=0.5,
        damping_ratio=0.65,  # underdamped overshoot
        noise_sigma_k=0.01,
        time_scale=250.0,
    )
    backend = Model335Backend(
        "sim://m335-stab",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    monitor = ThermalMonitor(backend, monitor_channels=("A", "B"), poll_interval_s=0.02)
    try:
        backend.connect()
        backend.discover_inventory()
        backend.configure_ramp(1, True, 90.0)
        monitor.start()
        monitor.set_setpoint(1, 250.0)

        pol = ThermalStabilizationPolicy(
            tolerance_k=0.3,
            max_slope_k_per_min=20.0,
            slope_window_s=0.4,
            min_slope_samples=3,
            min_slope_span_s=0.06,
            dwell_s=0.15,
            timeout_s=5.0,
            max_sample_age_s=2.0,
            require_ramp_complete=True,
        )
        rep = wait_for_stabilization(monitor, 250.0, pol, control_channel="A")
        assert rep.stabilized is True
        assert abs(rep.final_error_k) <= 0.3

        # Cancellation during ramp/dwell raises MeasurementAbortedError promptly.
        tok = CancellationToken()
        monitor.set_setpoint(1, 100.0)
        timer = threading.Timer(0.06, lambda: tok.request_stop_after_curve("user cancel"))
        timer.start()
        try:
            with pytest.raises(MeasurementAbortedError):
                wait_for_stabilization(
                    monitor, 100.0, pol, control_channel="A", cancel_token=tok
                )
        finally:
            timer.cancel()

        # Impossible timeout raises ThermalTimeoutError.
        pol_short = ThermalStabilizationPolicy(
            tolerance_k=0.001,
            max_slope_k_per_min=0.001,
            slope_window_s=0.4,
            min_slope_samples=3,
            dwell_s=5.0,
            timeout_s=0.15,
            max_sample_age_s=2.0,
        )
        with pytest.raises(ThermalTimeoutError):
            wait_for_stabilization(monitor, 50.0, pol_short, control_channel="A")
    finally:
        monitor.close()


def test_wait_for_stabilization_surfaces_comm_loss() -> None:
    emu = Model335Emulator(initial_temp_k=300.0, time_scale=200.0)
    faults = FaultInjectionConfig(disconnect_on_cmd_prefix="KRDG?")
    backend = Model335Backend(
        "sim://m335-loss", transport_factory=lambda _r, _t: MockVisaTransport(emu, faults=faults)
    )
    monitor = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)
    try:
        backend.connect()
        monitor.start()
        pol = ThermalStabilizationPolicy(
            tolerance_k=0.5,
            max_slope_k_per_min=5.0,
            slope_window_s=0.4,
            min_slope_samples=3,
            dwell_s=0.1,
            timeout_s=3.0,
            max_sample_age_s=2.0,
            max_consecutive_comm_errors=2,
        )
        with pytest.raises(ThermalFaultError, match="communication lost"):
            wait_for_stabilization(monitor, 300.0, pol, control_channel="A")
    finally:
        monitor.close()


def test_stabilizer_resets_dwell_on_sampling_gap_and_insufficient_window() -> None:
    pol = ThermalStabilizationPolicy(
        tolerance_k=0.1,
        max_slope_k_per_min=0.2,
        slope_window_s=3.0,
        min_slope_samples=3,
        min_slope_span_s=1.0,
        dwell_s=5.0,
        timeout_s=60.0,
        max_sample_age_s=4.0,
        require_ramp_complete=True,
    )
    stab = ThermalStabilizer(100.0, pol, control_channel="A")
    # Build steady window and enter dwell at t=2.0.
    assert stab.evaluate(_snap(1, 0.0, 100.0), now_s=0.0).reason == "insufficient_slope_window"
    assert stab.evaluate(_snap(2, 1.0, 100.0), now_s=1.0).reason == "insufficient_slope_window"
    d0 = stab.evaluate(_snap(3, 2.0, 100.0), now_s=2.0)
    assert d0.reason == "dwelling" and d0.dwell_elapsed_s == pytest.approx(0.0)
    d1 = stab.evaluate(_snap(4, 3.0, 100.0), now_s=3.0)
    assert d1.reason == "dwelling" and d1.dwell_elapsed_s == pytest.approx(1.0)

    # Gap of 3.5 s (<= max_sample_age_s=4.0) evicts earlier slope_window_s=3.0 points,
    # triggering insufficient_slope_window -> MUST reset dwell rather than crediting 3.5 s!
    lost = stab.evaluate(_snap(5, 6.5, 100.0), now_s=6.5)
    assert lost.reason == "insufficient_slope_window"
    assert lost.dwell_elapsed_s == 0.0
    assert lost.dwell_resets == 1

    # Re-enter dwell; then a sampling gap > max_sample_age_s=4.0 must reset dwell & clear window.
    assert stab.evaluate(_snap(6, 7.5, 100.0), now_s=7.5).reason == "insufficient_slope_window"
    d2 = stab.evaluate(_snap(7, 8.5, 100.0), now_s=8.5)
    assert d2.reason == "dwelling" and d2.dwell_elapsed_s == pytest.approx(0.0)
    gap = stab.evaluate(_snap(8, 13.0, 100.0), now_s=13.0)
    assert gap.reason == "sampling_gap"
    assert gap.dwell_elapsed_s == 0.0
    assert gap.dwell_resets == 2
    # Must re-accumulate full window before dwelling again.
    assert stab.evaluate(_snap(9, 14.0, 100.0), now_s=14.0).reason == "insufficient_slope_window"
    assert stab.evaluate(_snap(10, 15.0, 100.0), now_s=15.0).reason == "dwelling"


def test_model335_emulator_remains_stable_across_large_ci_stall() -> None:
    emu = Model335Emulator(
        initial_temp_k=300.0,
        natural_freq_hz=0.8,
        damping_ratio=0.9,
        time_scale=400.0,
    )
    emu.loops[1].setpoint = 120.0
    # Simulate a 0.5 s wall-clock runner stall (dt_sim = 200 s, which previously blew up Euler).
    emu._last_update_s -= 0.5
    reading = emu._current_temp_locked("A")
    assert reading == pytest.approx(120.0, abs=0.05)


def test_wait_for_stabilization_drains_history_and_catches_excursion_gap_and_alarm() -> None:
    import time

    pol = ThermalStabilizationPolicy(
        tolerance_k=0.2,
        max_slope_k_per_min=5.0,
        slope_window_s=2.0,
        min_slope_samples=2,
        min_slope_span_s=0.1,
        dwell_s=0.3,
        timeout_s=1.0,
        max_sample_age_s=2.0,
        require_ramp_complete=False,
    )

    class _FakeMonitor:
        def __init__(self, batches: list[tuple[list[ThermalSnapshot], bool]]) -> None:
            self._batches = list(batches)
            self._latest: ThermalSnapshot | None = None
            self._idx = 0

        def get_latest_snapshot(self) -> ThermalSnapshot | None:
            return self._latest

        def wait_for_fresh_snapshot(self, *, after_sequence_id, timeout_s, wake_event=None):
            if self._idx >= len(self._batches):
                return None
            snaps, _ov = self._batches[self._idx]
            return snaps[-1] if snaps else None

        def get_snapshots_since(self, after_sequence_id: int):
            snaps, ov = self._batches[self._idx]
            self._idx += 1
            return tuple(s for s in snaps if s.sequence_id > after_sequence_id), ov

    t0 = time.monotonic()
    # Batch 1 establishes dwell; Batch 2 hides a 100 -> 105 -> 100 K excursion before latest.
    batch1 = [_snap(1, t0, 100.0), _snap(2, t0 + 0.15, 100.0)]
    batch2 = [
        _snap(3, t0 + 0.25, 105.0),
        _snap(4, t0 + 0.35, 100.0),
        _snap(5, t0 + 0.50, 100.0),
    ]
    reasons: list[str] = []
    mon_exc = _FakeMonitor([(batch1, False), (batch2, False)])
    with pytest.raises(ThermalTimeoutError):
        wait_for_stabilization(
            mon_exc,  # type: ignore[arg-type]
            100.0,
            pol,
            control_channel="A",
            on_sample=lambda _s, st: reasons.append(st.reason),
        )
    assert "tolerance_exceeded" in reasons

    # Ring-buffer overflow and missing sequence gaps reset dwell.
    ov_reasons: list[str] = []
    batch_ov = [_snap(10, t0 + 0.45, 100.0)]
    mon_ov = _FakeMonitor([(batch1, False), (batch_ov, True)])
    with pytest.raises(ThermalTimeoutError) as ov_exc:
        wait_for_stabilization(
            mon_ov,  # type: ignore[arg-type]
            100.0,
            pol,
            control_channel="A",
            on_sample=lambda _s, st: ov_reasons.append(st.reason),
        )
    assert "dwell_resets=1" in str(ov_exc.value)

    # Active ALARMST? alarm resets dwell and fails stabilization with ThermalFaultError.
    mon_alarm = _FakeMonitor([([_snap(1, t0, 100.0, alarm_high=True)], False)])
    with pytest.raises(ThermalFaultError, match="temperature_alarm"):
        wait_for_stabilization(
            mon_alarm,  # type: ignore[arg-type]
            100.0,
            pol,
            control_channel="A",
        )


def test_rereview_stabilizer_fails_on_remapped_control_channel_or_non_pid_mode() -> None:
    pol = ThermalStabilizationPolicy(
        tolerance_k=0.2,
        max_slope_k_per_min=5.0,
        slope_window_s=3.0,
        min_slope_samples=2,
        min_slope_span_s=0.1,
        dwell_s=2.0,
        timeout_s=10.0,
        max_sample_age_s=2.0,
        require_ramp_complete=False,
    )
    for bad_ch in ("B", None):
        stab = ThermalStabilizer(100.0, pol, control_channel="A")
        stab.evaluate(_snap(1, 0.0, 100.0), now_s=0.0)
        d0 = stab.evaluate(_snap(2, 0.5, 100.0), now_s=0.5)
        assert d0.reason == "dwelling"
        with pytest.raises(ThermalFaultError, match="control input changed"):
            stab.evaluate(_snap(3, 1.0, 100.0, control_channel=bad_ch), now_s=1.0)
        assert stab.dwell_resets == 1
        assert stab._dwell_start_s is None
        assert len(stab._window) == 0

    stab_mode = ThermalStabilizer(100.0, pol, control_channel="A")
    stab_mode.evaluate(_snap(1, 0.0, 100.0), now_s=0.0)
    assert stab_mode.evaluate(_snap(2, 0.5, 100.0), now_s=0.5).reason == "dwelling"
    with pytest.raises(ThermalFaultError, match="control mode changed to OPEN_LOOP"):
        stab_mode.evaluate(
            _snap(3, 1.0, 100.0, control_mode=OutputControlMode.OPEN_LOOP), now_s=1.0
        )
    assert stab_mode.dwell_resets == 1
    assert stab_mode._dwell_start_s is None
    assert len(stab_mode._window) == 0


def test_rereview_wait_for_stabilization_rechecks_deadline_and_sample_age_after_mapping_check(
) -> None:
    import time

    class _StubMonitor:
        control_loop = 1

        def __init__(self, *, verify_delay_s: float, feed_continuously: bool = False) -> None:
            self._verify_delay_s = verify_delay_s
            self._feed_continuously = feed_continuously
            self._lock = threading.Lock()
            self._cond = threading.Condition(self._lock)
            self._snaps: list[ThermalSnapshot] = []
            self._seq = 0
            self.verify_calls = 0

        def push(self) -> None:
            with self._cond:
                self._seq += 1
                now_s = time.monotonic()
                self._snaps.append(_snap(self._seq, now_s, 100.0))
                self._cond.notify_all()

        def get_latest_snapshot(self) -> ThermalSnapshot | None:
            with self._lock:
                return self._snaps[-1] if self._snaps else None

        def wait_for_fresh_snapshot(
            self,
            *,
            after_sequence_id: int,
            timeout_s: float,
            wake_event: threading.Event | None = None,
        ) -> ThermalSnapshot | None:
            deadline = time.monotonic() + timeout_s
            with self._cond:
                while True:
                    if self._snaps and self._snaps[-1].sequence_id > after_sequence_id:
                        return self._snaps[-1]
                    if wake_event is not None and wake_event.is_set():
                        return None
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return None
                    self._cond.wait(timeout=min(rem, 0.02))

        def get_snapshots_since(self, after_sequence_id: int) -> tuple[list[ThermalSnapshot], bool]:
            with self._lock:
                return ([s for s in self._snaps if s.sequence_id > after_sequence_id], False)

        def verify_live_control_mapping(
            self,
            loop: int,
            expected_channel: str,
            *,
            require_closed_loop: bool = True,
            timeout_s: float = 10.0,
        ) -> tuple[OutputControlMode, str | None]:
            self.verify_calls += 1
            if self.verify_calls == 1 and self._verify_delay_s > 0.0:
                time.sleep(self._verify_delay_s)
            return (OutputControlMode.CLOSED_LOOP_PID, expected_channel)

    # Case A1: Stub monitor ignores timeout_s; reply arrives past 150 ms deadline -> timeout.
    pol_deadline = ThermalStabilizationPolicy(
        tolerance_k=0.5,
        max_slope_k_per_min=10.0,
        slope_window_s=0.08,
        min_slope_samples=2,
        min_slope_span_s=0.01,
        dwell_s=0.01,
        timeout_s=0.15,
        max_sample_age_s=0.10,
        require_ramp_complete=False,
        max_consecutive_comm_errors=3,
    )
    stub_overrun = _StubMonitor(verify_delay_s=0.22)
    stop_feed = threading.Event()

    def _feed(mon: _StubMonitor, interval_s: float, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            mon.push()
            stop_ev.wait(interval_s)

    feeder = threading.Thread(target=_feed, args=(stub_overrun, 0.01, stop_feed), daemon=True)
    feeder.start()
    try:
        with pytest.raises(ThermalTimeoutError, match="during live control mapping check"):
            wait_for_stabilization(stub_overrun, 100.0, pol_deadline, control_channel="A")
        assert stub_overrun.verify_calls == 1
    finally:
        stop_feed.set()
        feeder.join(timeout=2.0)

    # Case A2: Real ThermalMonitor with slow OUTMODE? readback translates timeout to
    # ThermalTimeoutError without polluting indeterminate_writes.
    emu = Model335Emulator(initial_temp_k=100.0, noise_sigma_k=0.0)
    backend = Model335Backend(
        "sim://m335-verify-deadline",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    backend.connect()
    backend.discover_inventory()
    release_verify = threading.Event()
    orig_verify = backend.verify_live_control_mapping

    def _slow_real_verify(*args, **kwargs):
        release_verify.wait(timeout=0.25)
        return orig_verify(*args, **kwargs)

    backend.verify_live_control_mapping = _slow_real_verify  # type: ignore[method-assign]
    mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.01)
    mon.start()
    try:
        with pytest.raises(ThermalTimeoutError, match="during live control mapping check"):
            wait_for_stabilization(mon, 100.0, pol_deadline, control_channel="A")
        assert mon.indeterminate_writes == ()
    finally:
        release_verify.set()
        backend.verify_live_control_mapping = orig_verify  # type: ignore[method-assign]
        mon.stop(timeout_s=2.0)
        backend.close()

    # Case B: Readback finishes within timeout_s but pushes pre-readback sample past
    # max_sample_age_s -> resets dwell and waits for fresh post-readback samples.
    pol_age = ThermalStabilizationPolicy(
        tolerance_k=0.5,
        max_slope_k_per_min=10.0,
        slope_window_s=0.08,
        min_slope_samples=2,
        min_slope_span_s=0.01,
        dwell_s=0.02,
        timeout_s=1.0,
        max_sample_age_s=0.08,
        require_ramp_complete=False,
        max_consecutive_comm_errors=3,
    )
    stub_stale = _StubMonitor(verify_delay_s=0.12)
    stop_feed2 = threading.Event()
    feeder2 = threading.Thread(target=_feed, args=(stub_stale, 0.01, stop_feed2), daemon=True)
    feeder2.start()
    try:
        rep = wait_for_stabilization(stub_stale, 100.0, pol_age, control_channel="A")
        assert rep.stabilized is True
        assert stub_stale.verify_calls >= 2
        assert rep.dwell_resets >= 1
        assert rep.last_reset_reason is not None
        assert rep.last_reset_reason.startswith("stale_sample_after_mapping_check:")
    finally:
        stop_feed2.set()
        feeder2.join(timeout=2.0)
