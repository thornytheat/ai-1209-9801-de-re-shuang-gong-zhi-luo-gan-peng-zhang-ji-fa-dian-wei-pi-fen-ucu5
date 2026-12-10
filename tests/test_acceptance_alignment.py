"""Acceptance tests for the three production requirements.

1. A runaway-scaling wellhead must not implicate healthy wellheads: healthy
   shards keep calibrating independently of the faulty shard's confidence.
2. Split and whole execution modes (micro-batch size, sharding, arrival
   order) must produce exactly identical results.
3. After version changes (concurrent commits, rollback, retraction), the
   official ledger and per-well contributions stay on the same version.
Plus the calibration-withholding safety path and benchmark non-regression.
"""

from __future__ import annotations

import threading
import unittest

from geothermal_expander.brine_drift_gate import BrineDriftGateService
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.orc_ckpt_ledger import OrcCheckpointLedger, StaleGenerationError
from geothermal_expander.pipeline import ExpanderAlignmentPipeline
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.thermal_parity import ThermalParityProbe
from geothermal_expander.wellhead_slices import WellheadSample

CUTOFF = 20_000


def _sample(
    well_id: str,
    seq: int,
    *,
    conf: float = 4.0,
    silica: float = 0.15,
    enthalpy: float = 742.0,
    target_kw: float = 318.0,
) -> WellheadSample:
    return WellheadSample(
        well_id=well_id,
        timestamp_ms=10_000 + seq,
        sample_seq=seq,
        brine_enthalpy_kj=enthalpy,
        pressure_drop_kpa=418.0,
        mass_flow_kgs=18.5,
        saturation_ratio=0.91,
        rotor_rpm=3000.0,
        isentropic_target_kw=target_kw,
        confidence_score=conf,
        silica_index=silica,
    )


def _lot(prefix: str, count: int, *, conf: float = 4.0, silica: float = 0.15, base: float = 740.0):
    return [
        _sample(f"{prefix}-{i % 4}", 100 * (i + 1), conf=conf + (i % 3) * 0.1,
                silica=silica + (i % 3) * 0.02, enthalpy=base + i * 0.9,
                target_kw=310.0 + i * 1.7)
        for i in range(count)
    ]


class TestFaultyWellDoesNotImplicateHealthy(unittest.TestCase):
    def test_quarantined_well_confidence_spike_never_zeroes_healthy_wells(self) -> None:
        samples = [
            _sample("WH-GOOD-1", 1, conf=4.0, silica=0.15),
            _sample("WH-GOOD-2", 2, conf=4.2, silica=0.18),
            _sample("WH-SCALED", 3, conf=1000.0, silica=1.80),
        ]
        reduction = ScrewShardReducer().reduce_samples(samples)
        moments = EnthalpyNormService().fit_moments(samples)
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        decision = gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=1)

        self.assertEqual(decision.weight_for_well("WH-SCALED"), 0.0)
        self.assertIn("WH-SCALED", decision.quarantined_well_ids)
        healthy_total = (
            decision.weight_for_well("WH-GOOD-1") + decision.weight_for_well("WH-GOOD-2")
        )
        self.assertAlmostEqual(healthy_total, 1.0, places=12)
        self.assertGreater(decision.weight_for_well("WH-GOOD-1"), 0.0)
        self.assertGreater(decision.weight_for_well("WH-GOOD-2"), 0.0)
        self.assertFalse(decision.calibration_withheld)

    def test_pipeline_calibration_proceeds_despite_runaway_well(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            samples = _lot("WH-OK", 6) + [
                _sample("WH-RUNAWAY", 500, conf=999.0, silica=2.4, enthalpy=750.0),
            ]
            result = pipe.commit_wellhead_lot(
                batch_key="runaway-lot", lot_id="rl", window_cutoff_ms=CUTOFF,
                samples=samples, calibration_version=1,
            )
            gate = result["drift_gate"]
            self.assertIn("WH-RUNAWAY", gate["quarantined_well_ids"])
            self.assertEqual(gate["weights"]["WH-RUNAWAY"], 0.0)
            healthy_weights = [
                w for well, w in gate["weights"].items() if well != "WH-RUNAWAY"
            ]
            self.assertTrue(all(w > 0.0 for w in healthy_weights))
            self.assertAlmostEqual(sum(healthy_weights), 1.0, places=9)
            # Calibration is not stalled: gradients were applied and weights moved.
            self.assertGreater(result["gradient_step"]["applied_samples"], 0)
            self.assertNotEqual(
                result["gradient_step"]["updated_weights"],
                result["gradient_step"]["previous_weights"],
            )
        finally:
            pipe.close()

    def test_extreme_negative_confidence_of_faulty_well_keeps_healthy_share(self) -> None:
        samples = [
            _sample("WH-H1", 1, conf=780.5, silica=0.18),
            _sample("WH-H2", 2, conf=779.2, silica=0.21),
            _sample("WH-BAD", 3, conf=-820.0, silica=1.65),
        ]
        reduction = ScrewShardReducer().reduce_samples(samples)
        moments = EnthalpyNormService().fit_moments(samples)
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        decision = gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=1)
        self.assertEqual(decision.weight_for_well("WH-BAD"), 0.0)
        self.assertAlmostEqual(
            decision.weight_for_well("WH-H1") + decision.weight_for_well("WH-H2"),
            1.0,
            places=12,
        )


class TestSplitAndWholeExecutionParity(unittest.TestCase):
    def test_pipeline_micro_batch_size_invariance(self) -> None:
        samples = _lot("WH-MB", 12)
        digests: set[str] = set()
        weights_seen: set[tuple[float, ...]] = set()
        for mb in (1, 2, 7, 1000):
            pipe = ExpanderAlignmentPipeline(db_path=":memory:")
            try:
                pipe.commit_wellhead_lot(
                    batch_key="mb-lot", lot_id="mb", window_cutoff_ms=CUTOFF,
                    samples=samples, calibration_version=1, micro_batch_size=mb,
                )
                state = pipe.current_state()
                digests.add(state["state_digest"])
                weights_seen.add(tuple(state["weights"]))
            finally:
                pipe.close()
        self.assertEqual(len(digests), 1)
        self.assertEqual(len(weights_seen), 1)

    def test_shuffled_arrival_matches_canonical_order(self) -> None:
        samples = _lot("WH-SH", 12)
        shuffled = list(reversed(samples))
        outcomes = []
        for stream in (samples, shuffled):
            pipe = ExpanderAlignmentPipeline(db_path=":memory:")
            try:
                pipe.commit_wellhead_lot(
                    batch_key="sh-lot", lot_id="sh", window_cutoff_ms=CUTOFF,
                    samples=stream, calibration_version=1,
                )
                outcomes.append(pipe.current_state()["state_digest"])
            finally:
                pipe.close()
        self.assertEqual(outcomes[0], outcomes[1])

    def test_six_mode_parity_with_quarantine_and_extreme_confidence(self) -> None:
        samples = _lot("WH-PAR", 9) + [
            _sample("WH-PAR-SCALED", 900, conf=950.0, silica=1.9, enthalpy=755.0),
            _sample("WH-PAR-LOWCONF", 901, conf=-800.0, silica=0.2, enthalpy=741.0),
        ]
        report = ThermalParityProbe().run_parity_matrix(samples, window_cutoff_ms=CUTOFF)
        self.assertTrue(report.all_matched)
        self.assertLessEqual(report.max_weight_drift, 1e-12)
        self.assertLessEqual(report.max_mse_drift, 1e-12)


class TestVersionCoherenceAcrossTransitions(unittest.TestCase):
    def test_failed_commit_does_not_poison_gate_version(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            pipe.commit_wellhead_lot(
                batch_key="k1", lot_id="l1", window_cutoff_ms=CUTOFF,
                samples=_lot("WH-A", 3), calibration_version=1,
            )
            with self.assertRaises(Exception):
                # Same batch_key, different payload, newer calibration version.
                pipe.commit_wellhead_lot(
                    batch_key="k1", lot_id="l1-alt", window_cutoff_ms=CUTOFF,
                    samples=_lot("WH-B", 3), calibration_version=2,
                )
            # The ledger never adopted v2, so v1 commits must keep working.
            result = pipe.commit_wellhead_lot(
                batch_key="k2", lot_id="l2", window_cutoff_ms=CUTOFF,
                samples=_lot("WH-C", 3), calibration_version=1,
            )
            self.assertEqual(result["receipt"]["generation"], 2)
            state = pipe.current_state()
            self.assertEqual(state["calibration_version"], 1)
            self.assertEqual(state["gate_calibration_version"], 1)
        finally:
            pipe.close()

    def test_ledger_rejects_calibration_version_regression(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            ledger.commit_batch(
                batch_key="v2-batch", expected_generation=0, expected_fence_epoch=1,
                calibration_version=2, payload_digest="d1", sample_keys=[],
                samples_payload=[], new_weights=(0.45, 0.35, 0.15, 0.05),
                active_sample_count=0,
            )
            with self.assertRaises(StaleGenerationError):
                ledger.commit_batch(
                    batch_key="v1-batch", expected_generation=1, expected_fence_epoch=1,
                    calibration_version=1, payload_digest="d2", sample_keys=[],
                    samples_payload=[], new_weights=(0.45, 0.35, 0.15, 0.05),
                    active_sample_count=0,
                )
        finally:
            ledger.close()

    def test_rollback_then_recommit_rejoins_current_version(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            lot_b = _lot("WH-B", 3)
            pipe.commit_wellhead_lot(
                batch_key="lot-a", lot_id="a", window_cutoff_ms=CUTOFF,
                samples=_lot("WH-A", 3), calibration_version=1,
            )
            pipe.commit_wellhead_lot(
                batch_key="lot-b", lot_id="b", window_cutoff_ms=CUTOFF,
                samples=lot_b, calibration_version=1,
            )
            self.assertEqual(pipe.current_state()["active_sample_count"], 6)

            rb = pipe.rollback_generation(1, reason="recheck")
            self.assertEqual(rb["state"]["active_sample_count"], 3)
            new_epoch = rb["rollback"]["new_fence_epoch"]

            # Re-submitting the rolled-back lot must re-commit it under the
            # current generation/epoch, not replay the superseded record.
            res = pipe.commit_wellhead_lot(
                batch_key="lot-b", lot_id="b", window_cutoff_ms=CUTOFF,
                samples=lot_b, calibration_version=1,
            )
            self.assertFalse(res["receipt"]["idempotent_replay"])
            self.assertEqual(res["receipt"]["fence_epoch"], new_epoch)
            state = pipe.current_state()
            self.assertEqual(state["generation"], res["receipt"]["generation"])
            self.assertEqual(state["active_sample_count"], 6)
            self.assertEqual(state["reduction"]["sample_count"], 6)
            self.assertEqual(state["gate_fence_epoch"], state["fence_epoch"])
            self.assertEqual(state["stepper_fence_epoch"], state["fence_epoch"])
        finally:
            pipe.close()

    def test_active_sample_count_is_cumulative(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            for idx in range(3):
                pipe.commit_wellhead_lot(
                    batch_key=f"cum-{idx}", lot_id=f"c{idx}", window_cutoff_ms=CUTOFF,
                    samples=_lot(f"WH-C{idx}", 4, base=740.0 + idx * 10), calibration_version=1,
                )
                self.assertEqual(pipe.current_state()["active_sample_count"], 4 * (idx + 1))
        finally:
            pipe.close()

    def test_concurrent_commits_serialize_consistently(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        errors: list[BaseException] = []

        def _commit_lot(idx: int) -> None:
            try:
                pipe.commit_wellhead_lot(
                    batch_key=f"conc-{idx}", lot_id=f"conc-{idx}", window_cutoff_ms=CUTOFF,
                    samples=_lot(f"WH-T{idx}", 4, base=740.0 + idx), calibration_version=1,
                )
            except BaseException as exc:  # noqa: BLE001 - collected for assertion
                errors.append(exc)

        threads = [threading.Thread(target=_commit_lot, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30.0)

        try:
            self.assertEqual(errors, [])
            state = pipe.current_state()
            self.assertEqual(state["generation"], 8)
            self.assertEqual(state["active_sample_count"], 32)
            self.assertEqual(state["reduction"]["sample_count"], 32)
            self.assertEqual(state["gate_fence_epoch"], state["fence_epoch"])
            self.assertEqual(state["stepper_fence_epoch"], state["fence_epoch"])
            self.assertEqual(state["gate_calibration_version"], state["calibration_version"])
        finally:
            pipe.close()

    def test_concurrent_same_generation_exactly_one_wins(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        outcomes: list[str] = []
        lock = threading.Lock()

        def _race(idx: int) -> None:
            try:
                pipe.commit_wellhead_lot(
                    batch_key=f"race-{idx}", lot_id=f"r{idx}", window_cutoff_ms=CUTOFF,
                    samples=_lot(f"WH-R{idx}", 3), calibration_version=1,
                    expected_generation=0, expected_fence_epoch=1,
                )
                with lock:
                    outcomes.append("ok")
            except StaleGenerationError:
                with lock:
                    outcomes.append("stale")

        threads = [threading.Thread(target=_race, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30.0)

        try:
            self.assertEqual(outcomes.count("ok"), 1)
            self.assertEqual(outcomes.count("stale"), 3)
            self.assertEqual(pipe.current_state()["generation"], 1)
        finally:
            pipe.close()


class TestCalibrationWithholding(unittest.TestCase):
    def test_all_quarantined_batch_withholds_calibration_and_keeps_evidence(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            good = pipe.commit_wellhead_lot(
                batch_key="good", lot_id="g", window_cutoff_ms=CUTOFF,
                samples=_lot("WH-G", 4), calibration_version=1,
            )
            self.assertFalse(good["drift_gate"]["calibration_withheld"])
            prev_weights = pipe.current_state()["weights"]
            prev_version = pipe.current_state()["calibration_version"]

            noisy = [
                _sample("WH-X1", 1, conf=5.0, silica=1.9),
                _sample("WH-X2", 2, conf=5.0, silica=1.7),
            ]
            res = pipe.commit_wellhead_lot(
                batch_key="noisy", lot_id="noisy", window_cutoff_ms=CUTOFF,
                samples=noisy, calibration_version=2,
            )
            gate = res["drift_gate"]
            self.assertTrue(gate["calibration_withheld"])
            self.assertEqual(gate["active_shard_count"], 0)
            self.assertEqual(res["gradient_step"]["applied_samples"], 0)

            state = pipe.current_state()
            # Previous calibration version stays in effect; batch is lodged.
            self.assertEqual(state["calibration_version"], prev_version)
            self.assertEqual(state["weights"], prev_weights)
            self.assertEqual(state["active_sample_count"], 6)
            snap_meta = pipe._ledger.current_snapshot().metadata
            self.assertTrue(snap_meta["calibration_withheld"])
            self.assertEqual(snap_meta["requested_calibration_version"], 2)
            self.assertEqual(sorted(snap_meta["quarantined_wells"]), ["WH-X1", "WH-X2"])

            # A later healthy batch carrying v2 still publishes the upgrade.
            res2 = pipe.commit_wellhead_lot(
                batch_key="healthy-2", lot_id="h2", window_cutoff_ms=CUTOFF,
                samples=_lot("WH-H", 4, base=760.0), calibration_version=2,
            )
            self.assertFalse(res2["drift_gate"]["calibration_withheld"])
            self.assertEqual(pipe.current_state()["calibration_version"], 2)
        finally:
            pipe.close()

    def test_first_lot_all_quarantined_keeps_initial_calibration(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            res = pipe.commit_wellhead_lot(
                batch_key="bad-first", lot_id="bf", window_cutoff_ms=CUTOFF,
                samples=[_sample("WH-Q", 1, silica=2.1)], calibration_version=3,
            )
            self.assertTrue(res["drift_gate"]["calibration_withheld"])
            state = pipe.current_state()
            self.assertEqual(state["calibration_version"], 1)
            self.assertEqual(list(state["weights"]), [0.45, 0.35, 0.15, 0.05])
        finally:
            pipe.close()

    def test_empty_lot_is_withheld_without_state_change(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            res = pipe.commit_wellhead_lot(
                batch_key="empty", lot_id="e", window_cutoff_ms=CUTOFF,
                samples=[], calibration_version=1,
            )
            self.assertTrue(res["drift_gate"]["calibration_withheld"])
            self.assertEqual(res["gradient_step"]["applied_samples"], 0)
            self.assertEqual(pipe.current_state()["active_sample_count"], 0)
        finally:
            pipe.close()


class TestRetractionReplayConsistency(unittest.TestCase):
    def test_retraction_matches_pipeline_that_never_saw_the_well(self) -> None:
        lot1 = _lot("WH-A", 4) + _lot("WH-X", 2, base=750.0)
        lot2 = _lot("WH-B", 4, base=760.0) + _lot("WH-X", 2, base=752.0)
        lot3 = _lot("WH-C", 4, base=770.0)

        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            for idx, lot in enumerate((lot1, lot2, lot3)):
                pipe.commit_wellhead_lot(
                    batch_key=f"hist-{idx}", lot_id=f"h{idx}", window_cutoff_ms=CUTOFF,
                    samples=lot, calibration_version=1,
                )
            pipe.retract_wellhead("WH-X-0", reason="late_sensor_fault")
            pipe.retract_wellhead("WH-X-1", reason="late_sensor_fault")
            replayed = pipe.current_state()
        finally:
            pipe.close()

        reference = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            for idx, lot in enumerate((lot1, lot2, lot3)):
                clean = [s for s in lot if not s.well_id.startswith("WH-X")]
                reference.commit_wellhead_lot(
                    batch_key=f"ref-{idx}", lot_id=f"r{idx}", window_cutoff_ms=CUTOFF,
                    samples=clean, calibration_version=1,
                )
            expected = reference.current_state()
        finally:
            reference.close()

        self.assertEqual(replayed["weights"], expected["weights"])
        self.assertEqual(replayed["active_sample_count"], expected["active_sample_count"])
        self.assertEqual(
            replayed["reduction"]["reduction_digest"],
            expected["reduction"]["reduction_digest"],
        )


if __name__ == "__main__":
    unittest.main()
