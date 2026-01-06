from __future__ import annotations
import json
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Callable,
    Set,
    Iterator,
)
import hashlib
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from .types import (
    ListingData,
    ListingLabel,
    ClassificationResult,
    LabeledSample,
    UserFeedback,
    FeedbackType,
    ActiveLearningCycle,
    TrainingMetrics,
    ScamCategory,
)
from .config import (
    ActiveLearningConfig,
    TrainingConfig,
    PathConfig,
    get_config,
)
from .dataset_builder import DatasetBuilder, ExtractedFeatures
from .fine_tuner import FineTuner

logger = logging.getLogger(__name__)


@dataclass
class FeedbackBatch:
    feedback_items: List[UserFeedback]
    collection_period_start: datetime
    collection_period_end: datetime

    @property
    def size(self) -> int:
        return len(self.feedback_items)

    def by_type(self) -> Dict[FeedbackType, List[UserFeedback]]:
        result: Dict[FeedbackType, List[UserFeedback]] = defaultdict(list)
        for item in self.feedback_items:
            result[item.feedback_type].append(item)
        return dict(result)

    def false_positive_rate(self) -> float:
        if not self.feedback_items:
            return 0.0
        fp_count = sum(
            1
            for f in self.feedback_items
            if f.feedback_type == FeedbackType.FALSE_POSITIVE
        )
        return fp_count / len(self.feedback_items)


class FeedbackCollector:
    def __init__(self, storage_path: Path):
        self.storage_path = storage_path
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self._buffer: List[UserFeedback] = []
        self._lock = threading.Lock()

    def add_feedback(self, feedback: UserFeedback) -> None:
        with self._lock:
            self._buffer.append(feedback)

            if len(self._buffer) >= 100:
                self._flush_to_disk()

    def _flush_to_disk(self) -> None:
        if not self._buffer:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.storage_path / f"feedback_{timestamp}.jsonl"

        with open(path, "w") as f:
            for item in self._buffer:
                record = {
                    "listing_id": item.listing_id,
                    "user_id": item.user_id,
                    "feedback_type": item.feedback_type.value,
                    "original_prediction": item.original_prediction.value,
                    "corrected_label": item.corrected_label.value
                    if item.corrected_label
                    else None,
                    "comment": item.comment,
                    "timestamp": item.timestamp.isoformat(),
                    "user_trust_score": item.user_trust_score,
                    "is_verified": item.is_verified,
                }
                f.write(json.dumps(record) + "\n")

        self._buffer = []
        logger.debug(f"Flushed feedback to {path}")

    def collect_period(
        self,
        start: datetime,
        end: datetime,
    ) -> FeedbackBatch:
        with self._lock:
            self._flush_to_disk()

        feedback_items = []

        for path in self.storage_path.glob("feedback_*.jsonl"):
            with open(path) as f:
                for line in f:
                    record = json.loads(line)
                    timestamp = datetime.fromisoformat(record["timestamp"])

                    if start <= timestamp <= end:
                        feedback = UserFeedback(
                            listing_id=record["listing_id"],
                            user_id=record["user_id"],
                            feedback_type=FeedbackType(record["feedback_type"]),
                            original_prediction=ListingLabel(
                                record["original_prediction"]
                            ),
                            corrected_label=ListingLabel(record["corrected_label"])
                            if record.get("corrected_label")
                            else None,
                            comment=record.get("comment"),
                            timestamp=timestamp,
                            user_trust_score=record.get("user_trust_score", 1.0),
                            is_verified=record.get("is_verified", False),
                        )
                        feedback_items.append(feedback)

        return FeedbackBatch(
            feedback_items=feedback_items,
            collection_period_start=start,
            collection_period_end=end,
        )


class SampleSelector:
    def __init__(self, config: ActiveLearningConfig):
        self.config = config

    def select_samples(
        self,
        predictions: List[ClassificationResult],
        feedback: FeedbackBatch,
        max_samples: int,
    ) -> List[Tuple[str, float]]:
        selected = []

        uncertainty_count = int(max_samples * self.config.uncertainty_sampling_ratio)
        diversity_count = int(max_samples * self.config.diversity_sampling_ratio)
        random_count = max_samples - uncertainty_count - diversity_count

        uncertainty_samples = self._uncertainty_sampling(predictions, uncertainty_count)
        selected.extend(uncertainty_samples)

        error_samples = self._error_sampling(feedback)
        selected.extend(error_samples)

        selected_ids = set(s[0] for s in selected)
        remaining_predictions = [
            p for p in predictions if p.listing_id not in selected_ids
        ]
        diversity_samples = self._diversity_sampling(
            remaining_predictions, diversity_count
        )
        selected.extend(diversity_samples)

        selected_ids = set(s[0] for s in selected)
        remaining = [p for p in predictions if p.listing_id not in selected_ids]
        if remaining and random_count > 0:
            random_samples = random.sample(remaining, min(random_count, len(remaining)))
            selected.extend([(p.listing_id, 0.5) for p in random_samples])

        logger.info(
            f"Selected {len(selected)} samples: "
            f"{len(uncertainty_samples)} uncertainty, "
            f"{len(error_samples)} errors, "
            f"{len(diversity_samples)} diversity, "
            f"{random_count} random"
        )

        return selected[:max_samples]

    def _uncertainty_sampling(
        self,
        predictions: List[ClassificationResult],
        count: int,
    ) -> List[Tuple[str, float]]:
        sorted_preds = sorted(predictions, key=lambda p: p.confidence)

        return [
            (p.listing_id, 1.0 - p.confidence)  # Higher score for lower confidence
            for p in sorted_preds[:count]
        ]

    def _error_sampling(
        self,
        feedback: FeedbackBatch,
    ) -> List[Tuple[str, float]]:
        error_samples = []

        for fb in feedback.feedback_items:
            if fb.feedback_type in (
                FeedbackType.FALSE_POSITIVE,
                FeedbackType.FALSE_NEGATIVE,
            ):
                score = 1.0 if fb.is_verified else fb.user_trust_score
                error_samples.append((fb.listing_id, score))

        return error_samples

    def _diversity_sampling(
        self,
        predictions: List[ClassificationResult],
        count: int,
    ) -> List[Tuple[str, float]]:
        if not predictions:
            return []

        by_category: Dict[str, List[ClassificationResult]] = defaultdict(list)

        for pred in predictions:
            categories = tuple(
                sorted(set(s.category.value for s in pred.signals.signals))
            )
            category_key = "|".join(categories) if categories else "none"
            by_category[category_key].append(pred)

        samples_per_category = max(1, count // len(by_category))
        selected = []

        for category, preds in by_category.items():
            category_samples = random.sample(
                preds, min(samples_per_category, len(preds))
            )
            for p in category_samples:
                selected.append((p.listing_id, 0.7))

        return selected[:count]


class ModelRetrainer:
    def __init__(
        self,
        training_config: TrainingConfig,
        paths: PathConfig,
    ):
        self.training_config = training_config
        self.paths = paths
        self.fine_tuner = FineTuner(
            config=TrainingConfig.for_active_learning(),
            paths=paths,
        )
        self.dataset_builder = DatasetBuilder(
            config=training_config,
            paths=paths,
        )

    def retrain(
        self,
        new_samples: List[LabeledSample],
        existing_dataset_path: Optional[Path] = None,
    ) -> Tuple[TrainingMetrics, Path]:
        logger.info(f"Starting retraining with {len(new_samples)} new samples")

        if existing_dataset_path and existing_dataset_path.exists():
            self.dataset_builder.load_from_file(existing_dataset_path)

        self.dataset_builder.add_samples(new_samples)

        features = self.dataset_builder.build(
            balance=True,
            augment=True,
        )

        latest_checkpoint = self.paths.get_latest_checkpoint()
        if latest_checkpoint:
            self.fine_tuner.load_checkpoint(latest_checkpoint)
        else:
            self.fine_tuner.initialize_model()

        state = self.fine_tuner.train(
            train_features=features[DatasetSplit.TRAIN],
            val_features=features[DatasetSplit.VALIDATION],
        )

        best_checkpoint = self.paths.checkpoint_dir / "best_model.pt"

        final_metrics = state.training_history[-1] if state.training_history else None

        return final_metrics, best_checkpoint


class ModelValidator:
    def __init__(
        self,
        performance_threshold: float = 0.02,
        degradation_threshold: float = 0.05,
    ):
        self.performance_threshold = performance_threshold
        self.degradation_threshold = degradation_threshold

    def validate(
        self,
        new_metrics: TrainingMetrics,
        previous_metrics: Optional[TrainingMetrics],
    ) -> Tuple[bool, str]:
        if previous_metrics is None:
            return True, "No previous model to compare"

        accuracy_improvement = new_metrics.accuracy - previous_metrics.accuracy
        f1_improvement = new_metrics.f1_score - previous_metrics.f1_score

        if accuracy_improvement >= self.performance_threshold:
            return True, f"Accuracy improved by {accuracy_improvement:.4f}"

        if f1_improvement >= self.performance_threshold:
            return True, f"F1 improved by {f1_improvement:.4f}"

        if accuracy_improvement < -self.degradation_threshold:
            return False, f"Accuracy degraded by {-accuracy_improvement:.4f}"

        if f1_improvement < -self.degradation_threshold:
            return False, f"F1 degraded by {-f1_improvement:.4f}"

        if accuracy_improvement > 0 or f1_improvement > 0:
            return True, "Marginal improvement detected"

        return False, "No improvement detected"


class ModelDeployer:
    def __init__(self, paths: PathConfig):
        self.paths = paths

    def deploy(
        self,
        checkpoint_path: Path,
        version: str,
    ) -> Path:
        deploy_dir = self.paths.finetuned_model_dir / version
        deploy_dir.mkdir(parents=True, exist_ok=True)

        import shutil

        deployed_path = deploy_dir / "model.pt"
        shutil.copy(checkpoint_path, deployed_path)

        latest_link = self.paths.finetuned_model_dir / "latest"
        if latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(version)

        metadata_path = deploy_dir / "deployment.json"
        with open(metadata_path, "w") as f:
            json.dump(
                {
                    "version": version,
                    "deployed_at": datetime.now().isoformat(),
                    "source_checkpoint": str(checkpoint_path),
                },
                f,
                indent=2,
            )

        logger.info(f"Deployed model version {version} to {deploy_dir}")
        return deployed_path


class ActiveLearningScheduler:
    def __init__(
        self,
        config: Optional[ActiveLearningConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        paths: Optional[PathConfig] = None,
    ):
        full_config = get_config()

        self.config = config or full_config.active_learning
        self.training_config = training_config or full_config.training
        self.paths = paths or full_config.paths

        self.feedback_collector = FeedbackCollector(self.paths.feedback_dir)
        self.sample_selector = SampleSelector(self.config)
        self.model_retrainer = ModelRetrainer(self.training_config, self.paths)
        self.model_validator = ModelValidator(
            performance_threshold=self.config.retrain_threshold,
            degradation_threshold=self.config.performance_degradation_threshold,
        )
        self.model_deployer = ModelDeployer(self.paths)

        self._running = False
        self._last_cycle: Optional[ActiveLearningCycle] = None
        self._cycle_history: List[ActiveLearningCycle] = []

    def add_feedback(self, feedback: UserFeedback) -> None:
        self.feedback_collector.add_feedback(feedback)

    def run_weekly_job(self) -> Optional[ActiveLearningCycle]:
        cycle_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        start_time = datetime.now()

        logger.info(f"Starting active learning cycle {cycle_id}")

        try:
            end_time = datetime.now()
            start_collection = end_time - timedelta(days=7)

            feedback_batch = self.feedback_collector.collect_period(
                start_collection,
                end_time,
            )

            logger.info(f"Collected {feedback_batch.size} feedback items")

            if feedback_batch.size < self.config.min_feedback_samples:
                logger.info(
                    f"Insufficient feedback ({feedback_batch.size} < "
                    f"{self.config.min_feedback_samples}), skipping cycle"
                )
                return None

            recent_predictions = self._load_recent_predictions()

            selected_samples = self.sample_selector.select_samples(
                predictions=recent_predictions,
                feedback=feedback_batch,
                max_samples=self.config.max_samples_per_cycle,
            )

            labeled_samples = self._create_labeled_samples(
                selected_samples,
                feedback_batch,
            )

            logger.info(f"Created {len(labeled_samples)} labeled samples")

            previous_metrics = self._load_previous_metrics()

            new_metrics, checkpoint_path = self.model_retrainer.retrain(
                new_samples=labeled_samples,
                existing_dataset_path=self.paths.labeled_data_path,
            )

            should_deploy, reason = self.model_validator.validate(
                new_metrics,
                previous_metrics,
            )

            logger.info(f"Validation result: {should_deploy} - {reason}")

            new_version = f"v{len(self._cycle_history) + 2}_active_learning"

            if should_deploy:
                self.model_deployer.deploy(checkpoint_path, new_version)
            elif self.config.enable_automatic_rollback:
                logger.warning("Skipping deployment due to validation failure")

            cycle = ActiveLearningCycle(
                cycle_id=cycle_id,
                start_time=start_time,
                end_time=datetime.now(),
                feedback_count=feedback_batch.size,
                new_patterns_discovered=self._count_new_patterns(feedback_batch),
                edge_cases_collected=len(
                    [
                        s
                        for s in selected_samples
                        if s[1] > 0.8  # High uncertainty score
                    ]
                ),
                model_version_before=self._get_current_version(),
                model_version_after=new_version
                if should_deploy
                else self._get_current_version(),
                accuracy_before=previous_metrics.accuracy if previous_metrics else 0.0,
                accuracy_after=new_metrics.accuracy if new_metrics else 0.0,
                false_positive_reduction=self._calculate_fp_reduction(
                    feedback_batch,
                    new_metrics,
                ),
                false_negative_reduction=0.0,  # TODO: Calculate
            )

            self._last_cycle = cycle
            self._cycle_history.append(cycle)
            self._save_cycle_record(cycle)

            logger.info(
                f"Active learning cycle complete. "
                f"Accuracy: {cycle.accuracy_before:.4f} -> {cycle.accuracy_after:.4f}"
            )

            return cycle

        except Exception as e:
            logger.error(f"Active learning cycle failed: {e}", exc_info=True)
            return None

    def _load_recent_predictions(self) -> List[ClassificationResult]:
        return []

    def _create_labeled_samples(
        self,
        selected: List[Tuple[str, float]],
        feedback: FeedbackBatch,
    ) -> List[LabeledSample]:
        samples = []

        feedback_by_listing = {fb.listing_id: fb for fb in feedback.feedback_items}

        for listing_id, score in selected:
            fb = feedback_by_listing.get(listing_id)

            if fb and fb.corrected_label:
                sample = LabeledSample(
                    listing=ListingData(id=listing_id),  # Would load full listing
                    label=fb.corrected_label,
                    label_source="user_feedback",
                    labeler_confidence=fb.user_trust_score,
                )
                samples.append(sample)

        return samples

    def _load_previous_metrics(self) -> Optional[TrainingMetrics]:
        metrics_path = self.paths.metrics_dir / "latest_metrics.json"

        if metrics_path.exists():
            with open(metrics_path) as f:
                data = json.load(f)
                return TrainingMetrics(
                    epoch=data.get("epoch", 0),
                    train_loss=data.get("train_loss", 0.0),
                    val_loss=data.get("val_loss", 0.0),
                    accuracy=data.get("accuracy", 0.0),
                    precision=data.get("precision", 0.0),
                    recall=data.get("recall", 0.0),
                    f1_score=data.get("f1_score", 0.0),
                    auc_roc=data.get("auc_roc", 0.0),
                )

        return None

    def _count_new_patterns(self, feedback: FeedbackBatch) -> int:
        unique_comments = set(
            fb.comment
            for fb in feedback.feedback_items
            if fb.comment and len(fb.comment) > 20
        )
        return len(unique_comments)

    def _get_current_version(self) -> str:
        latest_link = self.paths.finetuned_model_dir / "latest"
        if latest_link.exists() and latest_link.is_symlink():
            return latest_link.resolve().name
        return "v1_initial_finetune"

    def _calculate_fp_reduction(
        self,
        feedback: FeedbackBatch,
        new_metrics: Optional[TrainingMetrics],
    ) -> float:
        if not new_metrics or not new_metrics.class_metrics:
            return 0.0

        scam_metrics = new_metrics.class_metrics.get("scam", {})
        new_precision = scam_metrics.get("precision", 0.0)

        fp_rate = feedback.false_positive_rate()

        return fp_rate * new_precision

    def _save_cycle_record(self, cycle: ActiveLearningCycle) -> None:
        records_path = self.paths.active_learning_dir / "cycle_history.jsonl"

        with open(records_path, "a") as f:
            record = {
                "cycle_id": cycle.cycle_id,
                "start_time": cycle.start_time.isoformat(),
                "end_time": cycle.end_time.isoformat() if cycle.end_time else None,
                "feedback_count": cycle.feedback_count,
                "new_patterns_discovered": cycle.new_patterns_discovered,
                "edge_cases_collected": cycle.edge_cases_collected,
                "model_version_before": cycle.model_version_before,
                "model_version_after": cycle.model_version_after,
                "accuracy_before": cycle.accuracy_before,
                "accuracy_after": cycle.accuracy_after,
                "false_positive_reduction": cycle.false_positive_reduction,
            }
            f.write(json.dumps(record) + "\n")

    @property
    def statistics(self) -> Dict[str, Any]:
        return {
            "total_cycles": len(self._cycle_history),
            "last_cycle": self._last_cycle.cycle_id if self._last_cycle else None,
            "cumulative_accuracy_improvement": sum(
                c.accuracy_after - c.accuracy_before for c in self._cycle_history
            ),
            "total_feedback_processed": sum(
                c.feedback_count for c in self._cycle_history
            ),
        }
