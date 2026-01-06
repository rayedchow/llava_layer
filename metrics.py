from __future__ import annotations
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Set,
)
import math
from .types import (
    ListingLabel,
    ClassificationResult,
    LabeledSample,
    TrainingMetrics,
    ConfidenceLevel,
    ScamCategory,
)
from .config import PathConfig, get_config

logger = logging.getLogger(__name__)


@dataclass
class ConfusionMatrix:
    num_classes: int
    class_names: List[str]
    matrix: List[List[int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.matrix:
            self.matrix = [[0] * self.num_classes for _ in range(self.num_classes)]

    def add(self, true_label: int, predicted_label: int) -> None:
        self.matrix[true_label][predicted_label] += 1

    def add_batch(self, true_labels: List[int], predicted_labels: List[int]) -> None:
        for true, pred in zip(true_labels, predicted_labels):
            self.add(true, pred)

    @property
    def total(self) -> int:
        return sum(sum(row) for row in self.matrix)

    def true_positives(self, class_idx: int) -> int:
        return self.matrix[class_idx][class_idx]

    def false_positives(self, class_idx: int) -> int:
        return sum(
            self.matrix[i][class_idx] for i in range(self.num_classes) if i != class_idx
        )

    def false_negatives(self, class_idx: int) -> int:
        return sum(
            self.matrix[class_idx][i] for i in range(self.num_classes) if i != class_idx
        )

    def true_negatives(self, class_idx: int) -> int:
        return sum(
            self.matrix[i][j]
            for i in range(self.num_classes)
            for j in range(self.num_classes)
            if i != class_idx and j != class_idx
        )

    def precision(self, class_idx: int) -> float:
        tp = self.true_positives(class_idx)
        fp = self.false_positives(class_idx)
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    def recall(self, class_idx: int) -> float:
        tp = self.true_positives(class_idx)
        fn = self.false_negatives(class_idx)
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0

    def f1_score(self, class_idx: int) -> float:
        p = self.precision(class_idx)
        r = self.recall(class_idx)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def specificity(self, class_idx: int) -> float:
        tn = self.true_negatives(class_idx)
        fp = self.false_positives(class_idx)
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0

    @property
    def accuracy(self) -> float:
        correct = sum(self.matrix[i][i] for i in range(self.num_classes))
        return correct / self.total if self.total > 0 else 0.0

    @property
    def macro_precision(self) -> float:
        return (
            sum(self.precision(i) for i in range(self.num_classes)) / self.num_classes
        )

    @property
    def macro_recall(self) -> float:
        return sum(self.recall(i) for i in range(self.num_classes)) / self.num_classes

    @property
    def macro_f1(self) -> float:
        return sum(self.f1_score(i) for i in range(self.num_classes)) / self.num_classes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "matrix": self.matrix,
            "class_names": self.class_names,
            "accuracy": self.accuracy,
            "per_class": {
                name: {
                    "precision": self.precision(i),
                    "recall": self.recall(i),
                    "f1": self.f1_score(i),
                    "specificity": self.specificity(i),
                    "support": sum(self.matrix[i]),
                }
                for i, name in enumerate(self.class_names)
            },
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
        }

    def to_string(self) -> str:
        lines = ["Confusion Matrix:"]

        header = "      " + " ".join(f"{n:>10}" for n in self.class_names)
        lines.append(header)

        for i, name in enumerate(self.class_names):
            row = f"{name:>6}" + " ".join(f"{v:>10}" for v in self.matrix[i])
            lines.append(row)

        return "\n".join(lines)


@dataclass
class CalibrationBin:
    lower: float
    upper: float
    predictions: List[Tuple[float, int]]  # (confidence, correct)

    @property
    def count(self) -> int:
        return len(self.predictions)

    @property
    def mean_confidence(self) -> float:
        if not self.predictions:
            return 0.0
        return sum(p[0] for p in self.predictions) / len(self.predictions)

    @property
    def accuracy(self) -> float:
        if not self.predictions:
            return 0.0
        return sum(p[1] for p in self.predictions) / len(self.predictions)

    @property
    def calibration_error(self) -> float:
        return abs(self.mean_confidence - self.accuracy)


class CalibrationAnalyzer:
    def __init__(self, num_bins: int = 10):
        self.num_bins = num_bins
        self.bins: List[CalibrationBin] = []
        self._initialize_bins()

    def _initialize_bins(self) -> None:
        self.bins = []
        bin_width = 1.0 / self.num_bins
        for i in range(self.num_bins):
            lower = i * bin_width
            upper = (i + 1) * bin_width
            self.bins.append(CalibrationBin(lower, upper, []))

    def add_prediction(self, confidence: float, correct: bool) -> None:
        bin_idx = min(int(confidence * self.num_bins), self.num_bins - 1)
        self.bins[bin_idx].predictions.append((confidence, int(correct)))

    def add_batch(self, confidences: List[float], correct: List[bool]) -> None:
        for conf, corr in zip(confidences, correct):
            self.add_prediction(conf, corr)

    @property
    def expected_calibration_error(self) -> float:
        total = sum(b.count for b in self.bins)
        if total == 0:
            return 0.0

        ece = sum((b.count / total) * b.calibration_error for b in self.bins)
        return ece

    @property
    def maximum_calibration_error(self) -> float:
        if not any(b.count > 0 for b in self.bins):
            return 0.0
        return max(b.calibration_error for b in self.bins if b.count > 0)

    def reliability_diagram(self) -> Dict[str, List[float]]:
        return {
            "confidence": [b.mean_confidence for b in self.bins if b.count > 0],
            "accuracy": [b.accuracy for b in self.bins if b.count > 0],
            "count": [b.count for b in self.bins if b.count > 0],
        }


@dataclass
class ThresholdPoint:
    threshold: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float


class ThresholdAnalyzer:
    def __init__(self, positive_class: int = 1):
        self.positive_class = positive_class
        self.predictions: List[Tuple[float, int]] = []  # (score, true_label)

    def add_prediction(self, score: float, true_label: int) -> None:
        self.predictions.append((score, true_label))

    def add_batch(self, scores: List[float], true_labels: List[int]) -> None:
        for score, label in zip(scores, true_labels):
            self.add_prediction(score, label)

    def evaluate_threshold(self, threshold: float) -> ThresholdPoint:
        tp = fp = tn = fn = 0

        for score, true_label in self.predictions:
            predicted_positive = score >= threshold
            actually_positive = true_label == self.positive_class

            if predicted_positive and actually_positive:
                tp += 1
            elif predicted_positive and not actually_positive:
                fp += 1
            elif not predicted_positive and actually_positive:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

        return ThresholdPoint(
            threshold=threshold,
            precision=precision,
            recall=recall,
            f1=f1,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
        )

    def sweep_thresholds(self, num_points: int = 100) -> List[ThresholdPoint]:
        thresholds = [i / num_points for i in range(num_points + 1)]
        return [self.evaluate_threshold(t) for t in thresholds]

    def find_optimal_threshold(
        self, metric: str = "f1"
    ) -> Tuple[float, ThresholdPoint]:
        points = self.sweep_thresholds()

        best_point = max(points, key=lambda p: getattr(p, metric))
        return best_point.threshold, best_point

    def precision_recall_curve(self) -> Dict[str, List[float]]:
        points = self.sweep_thresholds()
        return {
            "precision": [p.precision for p in points],
            "recall": [p.recall for p in points],
            "thresholds": [p.threshold for p in points],
        }

    def roc_curve(self) -> Dict[str, List[float]]:
        points = self.sweep_thresholds()
        return {
            "fpr": [p.false_positive_rate for p in points],
            "tpr": [p.recall for p in points],  # TPR = Recall
            "thresholds": [p.threshold for p in points],
        }

    def auc_roc(self) -> float:
        roc = self.roc_curve()
        fpr = roc["fpr"]
        tpr = roc["tpr"]

        auc = 0.0
        for i in range(1, len(fpr)):
            auc += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2

        return abs(auc)


class EvaluationMetrics:
    LABEL_TO_IDX = {
        ListingLabel.LEGITIMATE: 0,
        ListingLabel.SCAM: 1,
        ListingLabel.SKETCHY: 2,
    }

    CLASS_NAMES = ["safe", "scam", "sketchy"]

    def __init__(self):
        self.confusion = ConfusionMatrix(
            num_classes=3,
            class_names=self.CLASS_NAMES,
        )
        self.calibration = CalibrationAnalyzer()
        self.threshold_analyzer = ThresholdAnalyzer(positive_class=1)  # Scam

        self._predictions: List[Tuple[ClassificationResult, ListingLabel]] = []
        self._signal_stats: Dict[ScamCategory, Dict[str, int]] = defaultdict(
            lambda: {"tp": 0, "fp": 0, "fn": 0}
        )

    def add_prediction(
        self, result: ClassificationResult, true_label: ListingLabel
    ) -> None:
        self._predictions.append((result, true_label))

        pred_idx = self.LABEL_TO_IDX.get(result.label, 2)
        true_idx = self.LABEL_TO_IDX.get(true_label, 2)
        self.confusion.add(true_idx, pred_idx)

        correct = result.label == true_label
        self.calibration.add_prediction(result.confidence, correct)

        self.threshold_analyzer.add_prediction(
            result.scam_probability,
            1 if true_label == ListingLabel.SCAM else 0,
        )

    def add_batch(
        self, results: List[ClassificationResult], true_labels: List[ListingLabel]
    ) -> None:
        for result, label in zip(results, true_labels):
            self.add_prediction(result, label)

    def evaluate_signals(
        self,
        results: List[ClassificationResult],
        true_labels: List[ListingLabel],
        scam_categories: List[List[ScamCategory]],
    ) -> Dict[ScamCategory, Dict[str, float]]:
        for result, true_label, true_categories in zip(
            results, true_labels, scam_categories
        ):
            predicted_categories = set(s.category for s in result.signals.signals)
            true_category_set = set(true_categories)

            for category in ScamCategory:
                predicted = category in predicted_categories
                actual = category in true_category_set

                if predicted and actual:
                    self._signal_stats[category]["tp"] += 1
                elif predicted and not actual:
                    self._signal_stats[category]["fp"] += 1
                elif not predicted and actual:
                    self._signal_stats[category]["fn"] += 1

        signal_metrics = {}
        for category, stats in self._signal_stats.items():
            tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            )

            signal_metrics[category] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": tp + fn,
            }

        return signal_metrics

    def compute_all(self) -> Dict[str, Any]:
        if not self._predictions:
            return {"error": "No predictions added"}

        confusion_dict = self.confusion.to_dict()

        optimal_threshold, optimal_point = (
            self.threshold_analyzer.find_optimal_threshold()
        )

        ece = self.calibration.expected_calibration_error

        return {
            "count": len(self._predictions),
            "confusion_matrix": confusion_dict,
            "accuracy": self.confusion.accuracy,
            "macro_precision": self.confusion.macro_precision,
            "macro_recall": self.confusion.macro_recall,
            "macro_f1": self.confusion.macro_f1,
            "per_class": confusion_dict["per_class"],
            "calibration": {
                "expected_calibration_error": ece,
                "maximum_calibration_error": self.calibration.maximum_calibration_error,
                "reliability_diagram": self.calibration.reliability_diagram(),
            },
            "threshold_analysis": {
                "optimal_threshold": optimal_threshold,
                "optimal_f1": optimal_point.f1,
                "optimal_precision": optimal_point.precision,
                "optimal_recall": optimal_point.recall,
                "auc_roc": self.threshold_analyzer.auc_roc(),
            },
        }

    def generate_report(self) -> str:
        metrics = self.compute_all()

        if "error" in metrics:
            return metrics["error"]

        lines = [
            "=" * 60,
            "SCAM DETECTION EVALUATION REPORT",
            "=" * 60,
            "",
            f"Total predictions: {metrics['count']}",
            "",
            "OVERALL METRICS",
            "-" * 40,
            f"Accuracy:         {metrics['accuracy']:.4f}",
            f"Macro Precision:  {metrics['macro_precision']:.4f}",
            f"Macro Recall:     {metrics['macro_recall']:.4f}",
            f"Macro F1:         {metrics['macro_f1']:.4f}",
            "",
            "PER-CLASS METRICS",
            "-" * 40,
        ]

        for name, class_metrics in metrics["per_class"].items():
            lines.append(
                f"{name:>10}: P={class_metrics['precision']:.3f}, "
                f"R={class_metrics['recall']:.3f}, "
                f"F1={class_metrics['f1']:.3f}, "
                f"Support={class_metrics['support']}"
            )

        lines.extend(
            [
                "",
                "THRESHOLD ANALYSIS (Scam Detection)",
                "-" * 40,
                f"Optimal threshold: {metrics['threshold_analysis']['optimal_threshold']:.3f}",
                f"At optimal: F1={metrics['threshold_analysis']['optimal_f1']:.4f}",
                f"AUC-ROC: {metrics['threshold_analysis']['auc_roc']:.4f}",
                "",
                "CALIBRATION",
                "-" * 40,
                f"Expected Calibration Error: {metrics['calibration']['expected_calibration_error']:.4f}",
                "",
                self.confusion.to_string(),
                "",
                "=" * 60,
            ]
        )

        return "\n".join(lines)

    def save(self, output_path: Path) -> None:
        metrics = self.compute_all()

        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        logger.info(f"Saved metrics to {output_path}")

    @classmethod
    def load(cls, input_path: Path) -> Dict[str, Any]:
        with open(input_path) as f:
            return json.load(f)
