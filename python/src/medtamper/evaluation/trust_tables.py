"""E2 and E6 tables: the decision table applied to frozen test predictions and observed trust.

Every system decision is recomputed per (test sample, trust scenario):

- ``crypto_only``: the decision table with the forensic analysis not run;
- ``full``: the decision table with the run's val-calibrated forensic state;
- ``forensic_only_<method>``: a val-fitted binary threshold on the same volume score,
  ignoring provenance (the E2 baseline).

Forensic outputs are statistical suspicion only; they never establish provenance.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from medtamper.calibration.fit import apply_map
from medtamper.calibration.run import volumes
from medtamper.evaluation.detection import BinaryDetector, auprc
from medtamper.evaluation.intervals import seed_intervals
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import (
    Measure,
    _average,
    _pixel_eligible,
    _scopes,
    _undefined,
)
from medtamper.trust import (
    Action,
    ForensicKind,
    ForensicState,
    PolicyKind,
    PolicyState,
    ProvenanceKind,
    ProvenanceState,
    decide,
)

OBSERVATION_COLUMNS = (
    "sample_id",
    "dataset",
    "subject_id",
    "family",
    "is_clean",
    "scenario",
    "observed_provenance",
    "observed_policy_rule",
    "observed_action",
)
ACCEPTS = (Action.ACCEPT.value, Action.ACCEPT_WITH_ADVISORY.value)
ACTIONS = tuple(action.value for action in Action)
QUEUE_RANK = {"NoSuspicion": 0, "Inconclusive": 1, "Suspicious": 2}
STATES = tuple(QUEUE_RANK)
MODALITY = {"lidc": "ct", "msd": "mri"}
KEEP = (
    "sample_id",
    "dataset",
    "subject_id",
    "family",
    "modality",
    "patient",
    "label",
    "changed_voxels",
    "dice",
    "iou",
    "p_platt",
    "state_platt",
    "queue_priority",
    "scenario",
    "observed_provenance",
    "observed_action",
    "action_crypto_only",
    "action_full",
)


def systems(methods: list[str]) -> tuple[str, ...]:
    """Return the compared systems in reporting order."""
    return ("crypto_only", "full", *(f"forensic_only_{m}" for m in methods))


def validation_scores(frame: pd.DataFrame, calibration: dict[str, Any]) -> pd.DataFrame:
    """Score validation volumes exactly as test volumes: frozen Platt map and frozen top-k."""
    volume_cfg, mapping = calibration["volume"], calibration["slice_calibration"]
    k = volume_cfg["k"]
    if (
        volume_cfg["aggregator"] != "topk_mean"
        or mapping["method"] != "platt"
        or type(k) is not int
        or k < 1
    ):
        raise EvaluationError("Require the frozen Platt map and a positive top-k")
    if frame.empty or "logit" not in frame:
        raise EvaluationError("Validation predictions are empty or lack logits")
    scored = frame.copy()
    # Validation fitting and test scoring both round logits to fp32 before the map.
    scored["p_platt"] = apply_map(scored.logit.to_numpy(dtype=np.float32), mapping)
    return volumes(scored, ["platt"], [k]).rename(columns={f"score_platt_topk_mean_{k}": "p_platt"})


def fit_detectors(validation: pd.DataFrame, methods: list[str], fpr_max: float) -> dict[str, float]:
    """Fit each binary threshold on validation volumes only; test data never enters."""
    return {
        method: BinaryDetector.fit(validation.label, validation.p_platt, method, fpr_max).threshold
        for method in methods
    }


def _policy(rule: Any) -> PolicyState:
    if rule is None or bool(pd.isna(rule)):
        return PolicyState(PolicyKind.COMPLIANT)
    return PolicyState(PolicyKind.VIOLATION, str(rule))


def _examples(values: set[str]) -> str:
    return ", ".join(sorted(values)[:3])


def decision_frame(
    volume: pd.DataFrame, observations: pd.DataFrame, thresholds: dict[str, float]
) -> pd.DataFrame:
    """Join one run's test volumes to observed trust and apply every system per row."""
    absent = set(OBSERVATION_COLUMNS) - set(observations)
    if absent:
        raise EvaluationError(f"Observations lack columns: {', '.join(sorted(absent))}")
    if not observations.dataset.isin(list(MODALITY)).all():
        raise EvaluationError("Observations contain an unknown dataset")
    modalities = set(volume.modality)
    observed = observations.loc[observations.dataset.map(MODALITY).isin(modalities)]
    predicted, recorded = set(volume.sample_id), set(observed.sample_id)
    if predicted != recorded:
        only_p, only_o = predicted - recorded, recorded - predicted
        raise EvaluationError(
            f"Prediction/observation samples differ: {len(only_p)} only in predictions "
            f"({_examples(only_p)}), {len(only_o)} only in observations ({_examples(only_o)})"
        )
    scenarios = sorted(set(observed.scenario))
    counts = observed.groupby(["sample_id", "scenario"]).size()
    if (counts != 1).any() or len(counts) != len(predicted) * len(scenarios):
        full = pd.MultiIndex.from_product([sorted(predicted), scenarios])
        gaps = [f"{s}/{c}" for s, c in full.difference(counts.index)[:3]]
        repeats = [f"{s}/{c}" for s, c in counts.index[counts != 1][:3]]
        raise EvaluationError(
            "Each sample needs every scenario exactly once: "
            f"missing {', '.join(gaps) or 'none'}; repeated {', '.join(repeats) or 'none'}"
        )
    joined = observed.merge(
        volume, on="sample_id", how="inner", suffixes=("_observed", ""), validate="many_to_one"
    )
    for column in ("dataset", "subject_id", "family"):
        differs = joined[f"{column}_observed"] != joined[column]
        if differs.any():
            raise EvaluationError(
                f"Observation {column} disagrees with predictions: "
                f"{_examples(set(joined.loc[differs, 'sample_id']))}"
            )
    clean = joined.is_clean.astype(bool) != (joined.family == "clean")
    if clean.any():
        raise EvaluationError(
            f"Observation is_clean disagrees with family: {_examples(set(joined.sample_id[clean]))}"
        )
    if not joined.state_platt.isin(STATES).all():
        raise EvaluationError("Unknown forensic state in predictions")
    crypto, full = [], []
    for provenance, rule, state, score in zip(
        joined.observed_provenance,
        joined.observed_policy_rule,
        joined.state_platt,
        joined.p_platt,
        strict=True,
    ):
        p, policy = ProvenanceState(ProvenanceKind(provenance)), _policy(rule)
        crypto.append(decide(p, policy, ForensicState(ForensicKind.NOT_RUN)).action.value)
        forensic = ForensicState(ForensicKind(str(state)), score=float(score))
        full.append(decide(p, policy, forensic).action.value)
    joined["action_crypto_only"], joined["action_full"] = crypto, full
    mirror = joined.action_crypto_only != joined.observed_action
    if mirror.any():
        rows = joined.loc[mirror, ["sample_id", "scenario"]].head(3).itertuples(index=False)
        raise EvaluationError(
            "Decision mirror disagrees with the verifier's observed action: "
            + ", ".join(f"{s}/{c}" for s, c in rows)
        )
    joined["queue_priority"] = joined.state_platt.map(QUEUE_RANK) + joined.p_platt
    frame = joined[list(KEEP)].copy()
    for method, threshold in sorted(thresholds.items()):
        frame[f"decision_forensic_only_{method}"] = BinaryDetector(threshold).decisions(
            frame.p_platt.to_numpy(dtype=float)
        )
    return frame.sort_values(["scenario", "sample_id"], kind="stable").reset_index(drop=True)


def _accepted(frame: pd.DataFrame, system: str, *, advisory: bool = True) -> pd.Series:
    """Rows a system lets through; forensic-only 'authentic' has no advisory to attach."""
    if system.startswith("forensic_only_"):
        return frame[f"decision_{system}"] == "authentic"
    allowed = ACCEPTS if advisory else (Action.ACCEPT.value,)
    return frame[f"action_{system}"].isin(allowed)


def _rate(flags: Callable[[pd.DataFrame], pd.Series]) -> Callable[[pd.DataFrame], dict[str, Any]]:
    def statistic(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return _undefined("no eligible samples")
        return {"value": float(flags(frame).to_numpy(dtype=bool).mean()), "reason": None}

    return statistic


def _queue_auprc(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty or frame.label.nunique() < 2:
        return _undefined("class empty")
    return auprc(frame.label, frame.queue_priority)


def _no_localization(frame: pd.DataFrame) -> dict[str, Any]:
    return _undefined("no localization without provenance")


def trust_measures(
    decisions: pd.DataFrame,
    cfg: dict[str, Any],
    compared: tuple[str, ...],
    identity: tuple[str, ...] | None = None,
) -> list[Measure]:
    """Build E2 and E6 measures; the Measure method field carries the system name."""
    trust = cfg["trust"]
    missing, signed = trust["missing_scenario"], trust["signed_after_tamper_scenario"]
    if missing not in set(decisions.scenario) or signed not in set(decisions.scenario):
        raise EvaluationError("Configured trust scenarios are absent from the observations")
    if trust["post_sign_scenario"] not in set(decisions.scenario):
        raise EvaluationError("Configured post-sign scenario is absent from the observations")
    result: list[Measure] = []

    def add(
        metric: str,
        family: str,
        stratum: str,
        modality: str,
        system: str,
        frame: pd.DataFrame,
        statistic: Callable[[pd.DataFrame], dict[str, Any]],
    ) -> None:
        measure = Measure(metric, family, stratum, modality, system, frame, statistic)
        if identity is None or measure.identity() == identity:
            result.append(measure)

    for modality, group in decisions.groupby("modality", sort=True):
        modality = str(modality)
        stripped = group.loc[group.scenario == missing]
        for family, stratum, frame in _scopes(stripped, cfg):
            if identity is not None and (identity[1], identity[2], identity[3]) != (
                family,
                stratum,
                modality,
            ):
                continue
            tampered, clean = frame.loc[frame.label == 1], frame.loc[frame.label == 0]
            for system in compared:
                add(
                    "e2_false_authenticity",
                    family,
                    stratum,
                    modality,
                    system,
                    tampered,
                    _rate(lambda f, s=system: _accepted(f, s)),
                )
                if system.startswith("forensic_only_"):
                    add(
                        "e2_clean_flag_rate",
                        family,
                        stratum,
                        modality,
                        system,
                        clean,
                        _rate(lambda f, s=system: f[f"decision_{s}"] == "tampered"),
                    )
            add(
                "e2_review_rate",
                family,
                stratum,
                modality,
                "full",
                frame,
                _rate(lambda f: f.action_full == Action.REVIEW_REQUIRED.value),
            )
            add("e2_queue_auprc", family, stratum, modality, "full", frame, _queue_auprc)
        for scenario, part in group.groupby("scenario", sort=True):
            scenario = str(scenario)
            if identity is not None and (identity[1], identity[2], identity[3]) != (
                "overall",
                scenario,
                modality,
            ):
                continue
            tampered, clean = part.loc[part.label == 1], part.loc[part.label == 0]
            for system in compared:
                add(
                    "e6_tampered_accept_rate",
                    "overall",
                    scenario,
                    modality,
                    system,
                    tampered,
                    _rate(lambda f, s=system: _accepted(f, s)),
                )
                add(
                    "e6_unsafe_accept_rate",
                    "overall",
                    scenario,
                    modality,
                    system,
                    tampered,
                    _rate(lambda f, s=system: _accepted(f, s, advisory=False)),
                )
                add(
                    "e6_clean_disruption_rate",
                    "overall",
                    scenario,
                    modality,
                    system,
                    clean,
                    _rate(lambda f, s=system: ~_accepted(f, s)),
                )
            if scenario == signed:
                for cohort, rows in (("tampered", tampered), ("clean", clean)):
                    add(
                        f"e6_advisory_rate_{cohort}",
                        "overall",
                        scenario,
                        modality,
                        "full",
                        rows,
                        _rate(lambda f: f.action_full == Action.ACCEPT_WITH_ADVISORY.value),
                    )
            if scenario == missing:
                eligible = _pixel_eligible(tampered)
                for system in compared:
                    for column in ("dice", "iou"):
                        add(
                            f"e6_{column}",
                            "overall",
                            scenario,
                            modality,
                            system,
                            eligible,
                            _no_localization
                            if system == "crypto_only"
                            else (lambda f, c=column: _average(f, c)),
                        )
    return result


def triage_counts(decisions: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Tampered and clean counts per forensic state under missing provenance (no CI)."""
    missing = decisions.loc[decisions.scenario == cfg["trust"]["missing_scenario"]]
    rows = []
    for modality, group in missing.groupby("modality", sort=True):
        for family, stratum, frame in _scopes(group, cfg):
            for cohort, label in (("tampered", 1), ("clean", 0)):
                rows_cohort = frame.loc[frame.label == label]
                for state in STATES:
                    rows.append(
                        {
                            "modality": str(modality),
                            "family": family,
                            "stratum": stratum,
                            "cohort": cohort,
                            "forensic_state": state,
                            "n": int((rows_cohort.state_platt == state).sum()),
                            "n_cohort": len(rows_cohort),
                        }
                    )
    return pd.DataFrame(rows)


def action_counts(decisions: pd.DataFrame, compared: tuple[str, ...]) -> pd.DataFrame:
    """Action (or binary decision) distribution per scenario, system and cohort (no CI)."""
    rows = []
    for (modality, scenario), group in decisions.groupby(["modality", "scenario"], sort=True):
        for system in compared:
            forensic = system.startswith("forensic_only_")
            column = f"decision_{system}" if forensic else f"action_{system}"
            outcomes = ("authentic", "tampered") if forensic else ACTIONS
            for cohort, label in (("tampered", 1), ("clean", 0)):
                part = group.loc[group.label == label, column]
                for outcome in outcomes:
                    rows.append(
                        {
                            "modality": str(modality),
                            "scenario": str(scenario),
                            "system": system,
                            "cohort": cohort,
                            "outcome": outcome,
                            "n": int((part == outcome).sum()),
                            "n_cohort": len(part),
                        }
                    )
    return pd.DataFrame(rows)


def _trust_builder(decisions: pd.DataFrame, cfg: dict[str, Any]) -> list[Measure]:
    """Module-level builder so worker processes can rebuild measures by reference."""
    return trust_measures(decisions, cfg, systems(cfg["trust"]["detector_methods"]))


def _row(identity: tuple[str, ...], cfg: dict[str, Any]) -> dict[str, Any]:
    metric, family, stratum, modality, system = identity
    e2 = metric.startswith("e2_")
    return {
        "experiment": "E2" if e2 else "E6",
        "metric": metric,
        "family": family,
        "stratum": stratum if e2 else "all",
        "scenario": cfg["trust"]["missing_scenario"] if e2 else stratum,
        "modality": modality,
        "system": system,
    }


def build_trust_tables(
    decisions: dict[tuple[str, int], pd.DataFrame],
    thresholds: dict[tuple[str, int], dict[str, float]],
    cfg: dict[str, Any],
    *,
    workers: int = 1,
) -> dict[str, pd.DataFrame]:
    """Evaluate seeds and seed summaries in a fixed order; workers never change values."""
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    compared = systems(cfg["trust"]["detector_methods"])
    for job, frame in decisions.items():
        expected = {f"decision_forensic_only_{m}" for m in cfg["trust"]["detector_methods"]}
        if not expected <= set(frame) or set(thresholds.get(job, {})) != set(
            cfg["trust"]["detector_methods"]
        ):
            raise EvaluationError(f"Detector thresholds or decisions missing for {job}")
    table = seed_intervals(
        decisions, _trust_builder, cfg, lambda identity: _row(identity, cfg), workers=workers
    )
    detector = table.loc[table.experiment == "E2"].reset_index(drop=True)
    e6 = table.loc[table.experiment == "E6"].reset_index(drop=True)
    triage = pd.concat(
        [
            triage_counts(decisions[job], cfg).assign(run=job[0], training_seed=job[1])
            for job in sorted(decisions)
        ],
        ignore_index=True,
    )
    actions = pd.concat(
        [
            action_counts(decisions[job], compared).assign(run=job[0], training_seed=job[1])
            for job in sorted(decisions)
        ],
        ignore_index=True,
    )
    threshold_rows = pd.DataFrame(
        [
            {"run": job[0], "training_seed": job[1], "method": method, "threshold": value}
            for job in sorted(thresholds)
            for method, value in sorted(thresholds[job].items())
        ]
    )
    return {
        "e2_detector": detector,
        "e2_triage": triage,
        "e2_thresholds": threshold_rows,
        "e6_systems": e6,
        "e6_actions": actions,
    }
