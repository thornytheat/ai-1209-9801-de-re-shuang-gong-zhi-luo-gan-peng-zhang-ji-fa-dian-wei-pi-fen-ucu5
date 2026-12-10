"""Silica-scaling drift attenuation, extreme-value confidence normalization, and fencing."""

from __future__ import annotations

import math
from typing import Sequence

from geothermal_expander.brine_drift_gate.contracts import (
    DriftGateDecision,
    ShardGateWeight,
    StaleCalibrationError,
)
from geothermal_expander.enthalpy_norm.contracts import EnthalpyMoments
from geothermal_expander.screw_shard_sum.contracts import (
    ShardReductionResult,
    WellheadShardSummary,
)


def stable_confidence_weights(
    scores: Sequence[float],
    *,
    temperature: float = 1.0,
) -> tuple[tuple[float, ...], float]:
    """Compute overflow- and underflow-safe normalized weights via max-shifted log scaling."""
    if not scores:
        return (), 0.0
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite positive float")

    scaled = [float(score) / temperature for score in scores]
    if any(not math.isfinite(val) for val in scaled):
        raise ValueError("confidence scores must be finite")

    peak = max(scaled)
    shifted_exp = [math.exp(val - peak) for val in scaled]
    denom = math.fsum(shifted_exp)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores), peak

    log_norm = peak + math.log(denom)
    weights = tuple(math.exp(val - log_norm) for val in scaled)
    weight_sum = math.fsum(weights)
    if weight_sum <= 0.0:
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores), log_norm
    normalized = tuple(w / weight_sum for w in weights)
    return normalized, log_norm


class BrineDriftGateService:
    """Attenuates silica-scaling outlier shards and enforces calibration version fences.

    Quarantine screening is baseline-independent and runs before any confidence
    weighting. The confidence softmax is computed over non-quarantined shards only,
    so a quarantined wellhead's extreme confidence logit can never suppress healthy
    wellheads. The drift baseline used for attenuation is derived deterministically
    from the healthy shards of the reduction being evaluated, which keeps each
    decision a pure function of that reduction.
    """

    def __init__(
        self,
        *,
        calibration_version: int = 1,
        fence_epoch: int = 1,
        silica_warn_threshold: float = 0.45,
        silica_quarantine_threshold: float = 1.20,
        enthalpy_z_quarantine: float = 4.5,
        confidence_temperature: float = 1.0,
    ) -> None:
        if silica_quarantine_threshold <= silica_warn_threshold:
            raise ValueError("silica_quarantine_threshold must exceed silica_warn_threshold")
        self._calibration_version = calibration_version
        self._fence_epoch = fence_epoch
        self._silica_warn = silica_warn_threshold
        self._silica_quarantine = silica_quarantine_threshold
        self._enthalpy_z_quarantine = enthalpy_z_quarantine
        self._temperature = confidence_temperature
        self._baseline_silica_ema = 0.15

    @property
    def calibration_version(self) -> int:
        """Current accepted calibration version."""
        return self._calibration_version

    @property
    def fence_epoch(self) -> int:
        """Current ledger fence epoch synchronized with this gate."""
        return self._fence_epoch

    @property
    def baseline_silica_ema(self) -> float:
        """Current cross-batch baseline silica scaling index."""
        return self._baseline_silica_ema

    def reset_fence(
        self,
        *,
        calibration_version: int,
        fence_epoch: int,
        baseline_silica_ema: float = 0.15,
    ) -> None:
        """Reset cross-batch drift state after a ledger rollback or retraction."""
        self._calibration_version = calibration_version
        self._fence_epoch = fence_epoch
        self._baseline_silica_ema = baseline_silica_ema

    def _check_fence(self, calibration_version: int, fence_epoch: int) -> int:
        """Validate fencing without mutating gate state; return the publishable version."""
        if fence_epoch != self._fence_epoch:
            raise StaleCalibrationError(
                f"fence epoch mismatch: got {fence_epoch}, active {self._fence_epoch}"
            )
        if calibration_version < self._calibration_version:
            raise StaleCalibrationError(
                f"stale calibration version {calibration_version} < active {self._calibration_version}"
            )
        return max(calibration_version, self._calibration_version)

    def _screen_shard(
        self,
        *,
        silica_index: float,
        shard_mean_enthalpy: float,
        moments: EnthalpyMoments,
    ) -> tuple[bool, str]:
        """Baseline-independent quarantine screening for a single wellhead shard."""
        if silica_index >= self._silica_quarantine:
            return True, "silica_scaling_quarantine"
        if not moments.enthalpy.empty_bucket and not moments.enthalpy.zero_variance_guarded:
            z_dev = abs(shard_mean_enthalpy - moments.enthalpy.mean) / moments.enthalpy.std
            if z_dev >= self._enthalpy_z_quarantine:
                return True, "enthalpy_outlier_quarantine"
        return False, "ok"

    def _attenuation(self, *, silica_index: float, baseline_silica: float) -> float:
        """Smooth exponential damping of moderate drift relative to the batch baseline."""
        excess = max(0.0, silica_index - self._silica_warn)
        drift_delta = max(0.0, silica_index - baseline_silica)
        damping = math.exp(-(2.5 * excess + 0.8 * drift_delta))
        return min(max(damping, 0.05), 1.0)

    def evaluate_shards(
        self,
        reduction: ShardReductionResult,
        moments: EnthalpyMoments,
        *,
        calibration_version: int,
        fence_epoch: int,
        update_baseline: bool = True,
    ) -> DriftGateDecision:
        """Assign drift-attenuated, overflow-safe weights to each wellhead shard.

        With ``update_baseline=False`` this call is side-effect free: the gate's
        calibration version and drift baseline are only adopted when
        ``update_baseline=True`` (i.e. after the ledger commit has succeeded).
        When no healthy shard remains, calibration is withheld: every weight is
        zero and the published calibration version stays at the current one.
        """
        publishable_version = self._check_fence(calibration_version, fence_epoch)
        shards = reduction.shard_summaries
        if not shards:
            return DriftGateDecision(
                calibration_version=self._calibration_version,
                fence_epoch=self._fence_epoch,
                active_shard_count=0,
                quarantined_well_ids=(),
                shard_weights=(),
                confidence_log_norm=0.0,
                baseline_silica_ema=self._baseline_silica_ema,
                calibration_withheld=True,
            )

        # Pass 1: baseline-independent quarantine screening.
        screened: list[tuple[WellheadShardSummary, bool, str]] = []
        healthy_silica: list[float] = []
        for shard in shards:
            quarantined, reason = self._screen_shard(
                silica_index=shard.mean_silica_index,
                shard_mean_enthalpy=float(shard.mean_enthalpy_kj),
                moments=moments,
            )
            screened.append((shard, quarantined, reason))
            if not quarantined:
                healthy_silica.append(shard.mean_silica_index)

        withheld = not healthy_silica
        if healthy_silica:
            # Deterministic baseline: pure function of the evaluated reduction.
            baseline = math.fsum(healthy_silica) / len(healthy_silica)
        else:
            baseline = self._baseline_silica_ema

        # Pass 2: confidence softmax restricted to healthy shards, so a
        # quarantined wellhead's spiking confidence can never zero out the
        # healthy ones (no shared denominator, no underflow collapse).
        healthy_scores = [
            shard.mean_confidence_score for shard, quarantined, _ in screened if not quarantined
        ]
        if healthy_scores:
            norm_probs, log_norm = stable_confidence_weights(
                healthy_scores, temperature=self._temperature
            )
        else:
            norm_probs, log_norm = (), 0.0

        provisional: list[tuple[WellheadShardSummary, float, float, bool, str]] = []
        healthy_idx = 0
        for shard, quarantined, reason in screened:
            if quarantined:
                provisional.append((shard, 0.0, 0.0, True, reason))
            else:
                attenuation = self._attenuation(
                    silica_index=shard.mean_silica_index, baseline_silica=baseline
                )
                provisional.append(
                    (shard, norm_probs[healthy_idx], attenuation, False, reason)
                )
                healthy_idx += 1

        # eff_sum is strictly positive whenever a healthy shard exists: the top
        # softmax probability is >= 1/n and attenuation is floored at 0.05.
        eff_sum = math.fsum(prob * atten for _, prob, atten, quarantined, _ in provisional if not quarantined)

        shard_weights: list[ShardGateWeight] = []
        quarantined_ids: list[str] = []
        for shard, norm_c, atten, quarantined, reason in provisional:
            if quarantined:
                quarantined_ids.append(shard.well_id)
                final_w = 0.0
            else:
                final_w = (norm_c * atten) / eff_sum
            shard_weights.append(
                ShardGateWeight(
                    well_id=shard.well_id,
                    raw_confidence=shard.mean_confidence_score,
                    normalized_confidence=norm_c,
                    silica_index=shard.mean_silica_index,
                    attenuation_factor=atten,
                    effective_weight=final_w,
                    quarantined=quarantined,
                    quarantine_reason=reason,
                )
            )

        decision_version = self._calibration_version if withheld else publishable_version
        if update_baseline:
            if healthy_silica:
                self._baseline_silica_ema = baseline
            if not withheld:
                self._calibration_version = publishable_version

        return DriftGateDecision(
            calibration_version=decision_version,
            fence_epoch=self._fence_epoch,
            active_shard_count=len(shards) - len(quarantined_ids),
            quarantined_well_ids=tuple(sorted(quarantined_ids)),
            shard_weights=tuple(shard_weights),
            confidence_log_norm=log_norm,
            baseline_silica_ema=baseline,
            calibration_withheld=withheld,
        )
