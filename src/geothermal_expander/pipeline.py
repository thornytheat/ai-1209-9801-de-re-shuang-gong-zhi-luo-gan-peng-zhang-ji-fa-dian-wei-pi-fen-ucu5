"""End-to-end orchestration pipeline composing all 7 geothermal alignment modules."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Sequence

from geothermal_expander.brine_drift_gate import BrineDriftGateService
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.orc_ckpt_ledger import (
    IdempotencyConflictError,
    OrcCheckpointLedger,
    StaleGenerationError,
)
from geothermal_expander.rotor_grad_step import GradientStepConfig, RotorGradientStepper
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.thermal_parity import FaultReplayReport, ThermalParityProbe
from geothermal_expander.wellhead_slices import (
    WellheadSample,
    WellheadSliceService,
    canonical_sample_key,
    parse_wellhead_sample,
)


def load_sample_lot(path: str | Path) -> dict[str, Any]:
    """Load a JSON telemetry lot from disk."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "samples" not in data:
        raise ValueError("sample lot JSON must contain a top-level 'samples' list")
    return data


class ExpanderAlignmentPipeline:
    """Stateful, generation-fenced geothermal screw expander micro-batch pipeline.

    Commits evaluate each lot independently and apply one fenced gradient step
    per lot, so throughput and memory stay bounded by the lot size. Every
    downstream transition (drift gate, reducer, gradient stepper) is applied
    only after the ledger commit succeeds, and a mutex serializes ledger and
    in-memory module transitions so concurrent HTTP commits cannot
    desynchronize them. Retractions deterministically replay the surviving
    commit history, keeping every reachable state reproducible.
    """

    def __init__(
        self,
        *,
        db_path: str | Path = ":memory:",
        initial_weights: Sequence[float] = (0.45, 0.35, 0.15, 0.05),
        step_config: GradientStepConfig | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._initial_weights = tuple(float(w) for w in initial_weights)
        self._step_config = step_config or GradientStepConfig()
        self._slicer = WellheadSliceService()
        self._norm = EnthalpyNormService()
        self._reducer = ScrewShardReducer()
        self._ledger = OrcCheckpointLedger(
            db_path=db_path, initial_weights=self._initial_weights, initial_calibration_version=1
        )
        snap = self._ledger.current_snapshot()
        self._gate = BrineDriftGateService(
            calibration_version=snap.calibration_version, fence_epoch=snap.fence_epoch
        )
        self._stepper = RotorGradientStepper(
            initial_weights=snap.weights,
            generation=snap.generation,
            fence_epoch=snap.fence_epoch,
            config=self._step_config,
        )
        self._rebuild_reducer_from_ledger()

    def close(self) -> None:
        """Close the backing SQLite WAL checkpoint ledger."""
        self._ledger.close()

    def _rebuild_reducer_from_ledger(self) -> list[WellheadSample]:
        """Repopulate the canonical reducer from live ledger payloads; return them."""
        self._reducer.reset()
        samples = [
            parse_wellhead_sample(item)
            for item in self._ledger.list_active_sample_payloads()
        ]
        if samples:
            self._reducer.ingest_samples(samples)
        return samples

    def current_state(self) -> dict[str, Any]:
        """Return synchronized state across ledger, drift gate, reducer, and stepper."""
        with self._lock:
            snap = self._ledger.current_snapshot()
            return {
                "generation": snap.generation,
                "fence_epoch": snap.fence_epoch,
                "calibration_version": snap.calibration_version,
                "status": snap.status,
                "weights": list(snap.weights),
                "active_sample_count": snap.active_sample_count,
                "state_digest": snap.state_digest,
                "gate_fence_epoch": self._gate.fence_epoch,
                "gate_calibration_version": self._gate.calibration_version,
                "stepper_fence_epoch": self._stepper.fence_epoch,
                "stepper_staged_count": self._stepper.staged_count,
                "baseline_silica_ema": round(self._gate.baseline_silica_ema, 8),
                "retracted_keys": sorted(self._ledger.list_retracted_keys()),
                "reduction": self._reducer.reduce_current().to_dict(),
            }

    def commit_wellhead_lot(
        self,
        *,
        batch_key: str,
        lot_id: str,
        window_cutoff_ms: int,
        samples: Sequence[WellheadSample | dict[str, Any]],
        calibration_version: int = 1,
        expected_generation: int | None = None,
        expected_fence_epoch: int | None = None,
        micro_batch_size: int = 2,
    ) -> dict[str, Any]:
        """Slice, normalize, reduce, drift-gate, update weights, and commit atomically.

        The lot is evaluated independently of commit history: the drift gate
        decision is a pure function of the lot's canonical reduction, and one
        fenced gradient step is applied from the current weights. When the
        drift gate withholds calibration (no healthy shard), the batch is
        lodged for audit with the previous weights and calibration version
        preserved. The ledger records the cumulative active sample count so
        the official state always matches the accumulated contributions.
        """
        with self._lock:
            snap = self._ledger.current_snapshot()
            exp_gen = snap.generation if expected_generation is None else expected_generation
            exp_epoch = snap.fence_epoch if expected_fence_epoch is None else expected_fence_epoch
            step_size = max(1, micro_batch_size)

            sliced = self._slicer.slice_lot(samples, lot_id=lot_id, window_cutoff_ms=window_cutoff_ms)
            sample_keys = [canonical_sample_key(s) for s in sliced.active_samples]
            payload_list = [s.to_dict() for s in sliced.active_samples]

            existing = self._ledger.lookup_batch(batch_key)
            if existing is not None:
                if existing.payload_digest != sliced.slice_digest:
                    raise IdempotencyConflictError(
                        f"batch_key {batch_key!r} payload mismatch"
                    )
                if not existing.superseded:
                    return {
                        "receipt": {
                            "batch_key": batch_key,
                            "generation": existing.generation,
                            "fence_epoch": existing.fence_epoch,
                            "payload_digest": existing.payload_digest,
                            "idempotent_replay": True,
                            "active_sample_count": existing.active_sample_count,
                            "state_digest": existing.state_digest,
                        },
                        "state": self.current_state(),
                    }
                # Superseded commits are re-committed below under the current
                # generation/fence epoch so their contribution rejoins the
                # active calibration version.

            if exp_gen != snap.generation or exp_epoch != snap.fence_epoch:
                raise StaleGenerationError(
                    f"expected (gen={exp_gen}, epoch={exp_epoch}), "
                    f"actual (gen={snap.generation}, epoch={snap.fence_epoch})"
                )

            # Per-lot deterministic evaluation; identical under any
            # micro-batch size, shard partitioning, or arrival order.
            lot_reducer = ScrewShardReducer()
            for chunk in self._slicer.partition_micro_batches(sliced, step_size):
                lot_reducer.ingest_samples(chunk)
            reduction = lot_reducer.reduce_current()
            moments = self._norm.fit_moments(sliced.active_samples)
            vectors = self._norm.transform_samples(sliced.active_samples, moments)

            # Side-effect-free gating: live gate state only changes after the
            # ledger commit succeeds.
            gate_dec = self._gate.evaluate_shards(
                reduction, moments, calibration_version=calibration_version,
                fence_epoch=snap.fence_epoch, update_baseline=False,
            )

            withheld = gate_dec.calibration_withheld
            shadow = RotorGradientStepper(
                initial_weights=self._stepper.weights,
                generation=snap.generation,
                fence_epoch=snap.fence_epoch,
                config=self._step_config,
            )
            if not withheld:
                for idx in range(0, len(vectors), step_size):
                    shadow.accumulate_micro_batch(
                        vectors[idx : idx + step_size], gate_dec,
                        generation=snap.generation, fence_epoch=snap.fence_epoch,
                    )
            outcome = shadow.flush_step(
                generation=snap.generation, fence_epoch=snap.fence_epoch
            )

            # Cumulative active count over the accumulated canonical set.
            accumulated_count = self._reducer.leaf_count() + self._reducer.count_absent_keys(
                sample_keys
            )

            receipt = self._ledger.commit_batch(
                batch_key=batch_key, expected_generation=exp_gen, expected_fence_epoch=exp_epoch,
                calibration_version=gate_dec.calibration_version,
                payload_digest=sliced.slice_digest,
                sample_keys=sample_keys, samples_payload=payload_list,
                new_weights=outcome.updated_weights,
                active_sample_count=accumulated_count,
                metadata={
                    "lot_id": lot_id,
                    "quarantined_wells": list(gate_dec.quarantined_well_ids),
                    "calibration_withheld": withheld,
                    "requested_calibration_version": calibration_version,
                },
            )
            if not receipt.idempotent_replay:
                self._reducer.merge_from(lot_reducer)
                self._gate.evaluate_shards(
                    reduction, moments, calibration_version=calibration_version,
                    fence_epoch=snap.fence_epoch, update_baseline=True,
                )
                self._stepper.reset_from_snapshot(self._ledger.current_snapshot())

            return {
                "receipt": {
                    "batch_key": receipt.batch_key,
                    "generation": receipt.generation,
                    "fence_epoch": receipt.fence_epoch,
                    "payload_digest": receipt.payload_digest,
                    "idempotent_replay": receipt.idempotent_replay,
                    "active_sample_count": receipt.active_sample_count,
                    "state_digest": receipt.state_digest,
                },
                "slice_audit": {
                    "total_received": sliced.audit.total_received,
                    "active_count": sliced.audit.active_count,
                    "masked_count": sliced.audit.masked_count,
                    "future_rejected_count": sliced.audit.future_rejected_count,
                },
                "reduction": reduction.to_dict(),
                "drift_gate": gate_dec.to_dict(),
                "gradient_step": outcome.to_dict(),
            }

    def rollback_generation(
        self, target_generation: int, reason: str = "operator_rollback"
    ) -> dict[str, Any]:
        """Roll back ledger and isolate all downstream accumulators and drift gates."""
        with self._lock:
            rb = self._ledger.rollback_to_generation(target_generation, reason=reason)
            snap = self._ledger.current_snapshot()
            restored_samples = self._rebuild_reducer_from_ledger()
            self._gate.reset_fence(
                calibration_version=snap.calibration_version, fence_epoch=snap.fence_epoch
            )
            # Resync the deterministic drift baseline from the restored set.
            if restored_samples:
                reduction = self._reducer.reduce_current()
                moments = self._norm.fit_moments(restored_samples)
                self._gate.evaluate_shards(
                    reduction, moments,
                    calibration_version=snap.calibration_version,
                    fence_epoch=snap.fence_epoch,
                    update_baseline=True,
                )
            self._stepper.reset_from_snapshot(snap)
            return {
                "rollback": {
                    "restored_from_generation": rb.restored_from_generation,
                    "new_generation": rb.new_generation,
                    "new_fence_epoch": rb.new_fence_epoch,
                    "superseded_commits": rb.superseded_commits,
                    "reason": rb.reason,
                },
                "state": self.current_state(),
            }

    def retract_wellhead(
        self, target_key: str, reason: str = "late_wellhead_retraction"
    ) -> dict[str, Any]:
        """Retract a late/faulty wellhead or sample key and deterministically recompute.

        The surviving commit history is replayed in generation order with the
        same per-lot gating and gradient-step semantics used at commit time,
        so the recomputed weights are exactly what the pipeline would have
        produced had the retracted telemetry never been committed.
        """
        with self._lock:
            snap = self._ledger.current_snapshot()
            retracted = self._ledger.list_retracted_keys() | {target_key}
            next_epoch = snap.fence_epoch + 1

            replay_gate = BrineDriftGateService(
                calibration_version=snap.calibration_version, fence_epoch=next_epoch
            )
            replay_weights = self._initial_weights
            survivor_count = 0
            for _batch_key, _gen, payloads in self._ledger.list_active_commit_batches():
                lot_samples = [
                    parse_wellhead_sample(item)
                    for item in payloads
                    if item["well_id"] not in retracted
                    and f"{item['well_id']}:{item['timestamp_ms']}:{item['sample_seq']}" not in retracted
                ]
                if not lot_samples:
                    continue
                survivor_count += len(lot_samples)
                reduction = ScrewShardReducer().reduce_samples(lot_samples)
                moments = self._norm.fit_moments(lot_samples)
                decision = replay_gate.evaluate_shards(
                    reduction, moments,
                    calibration_version=snap.calibration_version,
                    fence_epoch=next_epoch,
                )
                if decision.calibration_withheld:
                    continue
                vectors = self._norm.transform_samples(lot_samples, moments)
                # Mirror the live commit path: fresh shadow from the current
                # replay weights, one fenced flush per lot.
                shadow = RotorGradientStepper(
                    initial_weights=replay_weights, generation=0,
                    fence_epoch=next_epoch, config=self._step_config,
                )
                shadow.accumulate_micro_batch(
                    vectors, decision, generation=0, fence_epoch=next_epoch
                )
                replay_weights = shadow.flush_step(
                    generation=0, fence_epoch=next_epoch
                ).updated_weights

            recomputed_weights = replay_weights
            record = self._ledger.record_retraction(
                target_key=target_key,
                reason=reason,
                recomputed_weights=recomputed_weights,
                recomputed_sample_count=survivor_count,
                calibration_version=snap.calibration_version,
            )
            new_snap = self._ledger.current_snapshot()
            self._gate = replay_gate
            self._stepper.reset_from_snapshot(new_snap)
            self._rebuild_reducer_from_ledger()
            return {
                "retraction": {
                    "retraction_id": record.retraction_id,
                    "target_key": record.target_key,
                    "reason": record.reason,
                    "applied_generation": record.applied_generation,
                    "fence_epoch": record.fence_epoch,
                },
                "state": self.current_state(),
            }

    def run_fault_replay(
        self, samples: Sequence[WellheadSample], *, window_cutoff_ms: int
    ) -> FaultReplayReport:
        """Delegate full parity, fault fencing, and linear memory replay to ThermalParityProbe."""
        return ThermalParityProbe(initial_weights=self._initial_weights).run_fault_replay(
            samples, window_cutoff_ms=window_cutoff_ms
        )
