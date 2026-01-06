from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum, auto
from typing import (
    TypeVar,
    Generic,
    Optional,
    List,
    Dict,
    Any,
    Tuple,
    Union,
    Callable,
    Protocol,
    runtime_checkable,
)
from uuid import UUID, uuid4
import hashlib


class ConfidenceLevel(Enum):
    VERY_LOW = 0.0
    LOW = 0.25
    MEDIUM = 0.5
    HIGH = 0.75
    VERY_HIGH = 0.9
    CERTAIN = 0.95

    @classmethod
    def from_score(cls, score: float) -> "ConfidenceLevel":
        if score >= 0.95:
            return cls.CERTAIN
        elif score >= 0.9:
            return cls.VERY_HIGH
        elif score >= 0.75:
            return cls.HIGH
        elif score >= 0.5:
            return cls.MEDIUM
        elif score >= 0.25:
            return cls.LOW
        return cls.VERY_LOW


class ListingLabel(Enum):
    LEGITIMATE = "legitimate"
    SCAM = "scam"
    SKETCHY = "sketchy"  # Suspicious but not confirmed scam
    UNKNOWN = "unknown"

    @property
    def is_negative(self) -> bool:
        return self in (ListingLabel.SCAM, ListingLabel.SKETCHY)


class ScamCategory(Enum):
    WIRE_TRANSFER = "wire_transfer_request"
    OVERSEAS_LANDLORD = "overseas_landlord"
    NO_VIEWING = "no_in_person_viewing"
    TOO_GOOD_PRICE = "unrealistic_pricing"
    MISSING_PHOTOS = "no_property_photos"
    PRESSURE_TACTICS = "urgency_pressure"
    NO_LEASE = "no_lease_offered"
    UPFRONT_FEES = "excessive_upfront_fees"
    IDENTITY_THEFT = "personal_info_request"
    DUPLICATE_LISTING = "stolen_listing_photos"
    FAKE_VERIFICATION = "fake_verification_service"
    DEPOSIT_SCAM = "deposit_before_viewing"

    @classmethod
    def high_risk_categories(cls) -> List["ScamCategory"]:
        return [
            cls.WIRE_TRANSFER,
            cls.DEPOSIT_SCAM,
            cls.IDENTITY_THEFT,
            cls.OVERSEAS_LANDLORD,
        ]


class DatasetSplit(Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    HOLDOUT = "holdout"


class FeedbackType(Enum):
    CONFIRMED_SCAM = "confirmed_scam"
    FALSE_POSITIVE = "false_positive"
    FALSE_NEGATIVE = "false_negative"
    CONFIRMED_SAFE = "confirmed_safe"
    UNCERTAIN = "uncertain"


class ModelVersion(Enum):
    BASELINE = "v0_llava_bootstrap"
    V1 = "v1_initial_finetune"
    V2 = "v2_active_learning_1"
    V3 = "v3_active_learning_2"
    LATEST = "latest"


@dataclass(frozen=True)
class ScamSignal:
    category: ScamCategory
    description: str
    confidence: float  # 0.0 to 1.0
    source: str  # "text", "image", "metadata", "behavioral"
    evidence: str  # Specific text/feature that triggered this signal
    weight: float = 1.0  # Importance weight for ensemble

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")

    @property
    def weighted_score(self) -> float:
        return self.confidence * self.weight

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.value,
            "description": self.description,
            "confidence": self.confidence,
            "source": self.source,
            "evidence": self.evidence,
            "weight": self.weight,
        }


@dataclass
class ScamSignalCollection:
    signals: List[ScamSignal] = field(default_factory=list)

    def add(self, signal: ScamSignal) -> None:
        self.signals.append(signal)

    @property
    def total_score(self) -> float:
        if not self.signals:
            return 0.0
        return sum(s.weighted_score for s in self.signals)

    @property
    def max_confidence(self) -> float:
        if not self.signals:
            return 0.0
        return max(s.confidence for s in self.signals)

    @property
    def high_risk_count(self) -> int:
        high_risk = ScamCategory.high_risk_categories()
        return sum(1 for s in self.signals if s.category in high_risk)

    def by_category(self) -> Dict[ScamCategory, List[ScamSignal]]:
        result: Dict[ScamCategory, List[ScamSignal]] = {}
        for signal in self.signals:
            if signal.category not in result:
                result[signal.category] = []
            result[signal.category].append(signal)
        return result

    def by_source(self) -> Dict[str, List[ScamSignal]]:
        result: Dict[str, List[ScamSignal]] = {}
        for signal in self.signals:
            if signal.source not in result:
                result[signal.source] = []
            result[signal.source].append(signal)
        return result


@dataclass
class ListingImage:
    url: str
    local_path: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    hash: Optional[str] = None  # For duplicate detection
    is_stock_photo: Optional[bool] = None
    reverse_search_matches: int = 0

    def compute_hash(self, image_bytes: bytes) -> str:
        self.hash = hashlib.sha256(image_bytes).hexdigest()[:16]
        return self.hash


@dataclass
class ListingMetadata:
    source_platform: str  # "craigslist", "facebook", "dormspam"
    post_timestamp: Optional[datetime] = None
    poster_account_age_days: Optional[int] = None
    poster_previous_listings: int = 0
    poster_verified: bool = False
    response_time_hours: Optional[float] = None
    price_vs_market_ratio: Optional[float] = None  # 1.0 = market rate
    days_until_available: Optional[int] = None


@dataclass
class ListingData:
    id: str = field(default_factory=lambda: str(uuid4()))
    title: str = ""
    description: str = ""
    price: Optional[float] = None
    location: str = ""
    contact_method: str = ""
    contact_info: str = ""
    images: List[ListingImage] = field(default_factory=list)
    metadata: Optional[ListingMetadata] = None
    raw_html: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def full_text(self) -> str:
        parts = [self.title, self.description, self.location]
        return " ".join(p for p in parts if p)

    @property
    def has_images(self) -> bool:
        return len(self.images) > 0

    @property
    def text_length(self) -> int:
        return len(self.full_text)

    def content_hash(self) -> str:
        content = f"{self.title}|{self.description}|{self.price}|{self.location}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClassificationResult:
    listing_id: str
    label: ListingLabel
    confidence: float
    confidence_level: ConfidenceLevel
    scam_probability: float  # Raw model output
    signals: ScamSignalCollection
    model_version: str
    inference_time_ms: float
    timestamp: datetime = field(default_factory=datetime.utcnow)

    top_signals: List[ScamSignal] = field(default_factory=list)
    explanation: str = ""

    def __post_init__(self) -> None:
        self.confidence_level = ConfidenceLevel.from_score(self.confidence)
        self._generate_explanation()

    def _generate_explanation(self) -> None:
        if self.label == ListingLabel.LEGITIMATE:
            self.explanation = "No significant scam indicators detected."
        elif self.label == ListingLabel.SCAM:
            if self.top_signals:
                reasons = [s.description for s in self.top_signals[:3]]
                self.explanation = f"High-risk listing: {'; '.join(reasons)}"
            else:
                self.explanation = "Multiple scam indicators detected."
        else:
            self.explanation = (
                "Some suspicious patterns detected, manual review recommended."
            )

    @property
    def is_actionable(self) -> bool:
        return self.confidence >= ConfidenceLevel.HIGH.value

    @property
    def needs_review(self) -> bool:
        return self.label == ListingLabel.SKETCHY or (
            self.label in (ListingLabel.SCAM, ListingLabel.LEGITIMATE)
            and self.confidence < ConfidenceLevel.HIGH.value
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "listing_id": self.listing_id,
            "label": self.label.value,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level.name,
            "scam_probability": self.scam_probability,
            "signals": [s.to_dict() for s in self.signals.signals],
            "model_version": self.model_version,
            "inference_time_ms": self.inference_time_ms,
            "timestamp": self.timestamp.isoformat(),
            "explanation": self.explanation,
        }


@dataclass
class LabeledSample:
    listing: ListingData
    label: ListingLabel
    label_source: str  # "llava", "human", "active_learning"
    labeler_confidence: float
    timestamp: datetime = field(default_factory=datetime.utcnow)

    annotator_id: Optional[str] = None
    annotation_notes: Optional[str] = None
    scam_categories: List[ScamCategory] = field(default_factory=list)


@dataclass
class TrainingBatch:
    samples: List[LabeledSample]
    batch_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def size(self) -> int:
        return len(self.samples)

    def label_distribution(self) -> Dict[ListingLabel, int]:
        dist: Dict[ListingLabel, int] = {}
        for sample in self.samples:
            dist[sample.label] = dist.get(sample.label, 0) + 1
        return dist


@dataclass
class TrainingMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_roc: float

    class_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    confusion_matrix: Optional[List[List[int]]] = None

    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UserFeedback:
    listing_id: str
    user_id: str
    feedback_type: FeedbackType
    original_prediction: ListingLabel
    corrected_label: Optional[ListingLabel]
    comment: Optional[str]
    timestamp: datetime = field(default_factory=datetime.utcnow)

    user_trust_score: float = 1.0  # Established users have higher trust
    is_verified: bool = False  # Human-verified feedback


@dataclass
class ActiveLearningCycle:
    cycle_id: str
    start_time: datetime
    end_time: Optional[datetime]

    feedback_count: int
    new_patterns_discovered: int
    edge_cases_collected: int

    model_version_before: str
    model_version_after: str
    accuracy_before: float
    accuracy_after: float

    false_positive_reduction: float
    false_negative_reduction: float
    new_scam_categories: List[ScamCategory] = field(default_factory=list)


@runtime_checkable
class Classifier(Protocol):
    def classify(self, listing: ListingData) -> ClassificationResult: ...

    def classify_batch(
        self, listings: List[ListingData]
    ) -> List[ClassificationResult]: ...


@runtime_checkable
class FeatureExtractor(Protocol):
    def extract(self, listing: ListingData) -> Dict[str, Any]: ...


@runtime_checkable
class ModelSerializer(Protocol):
    def save(self, model: Any, path: str) -> None: ...

    def load(self, path: str) -> Any: ...


T = TypeVar("T")


@dataclass
class Result(Generic[T]):
    success: bool
    value: Optional[T] = None
    error: Optional[str] = None

    @classmethod
    def ok(cls, value: T) -> "Result[T]":
        return cls(success=True, value=value)

    @classmethod
    def fail(cls, error: str) -> "Result[T]":
        return cls(success=False, error=error)

    def unwrap(self) -> T:
        if not self.success or self.value is None:
            raise ValueError(f"Cannot unwrap failed result: {self.error}")
        return self.value


@dataclass
class PaginatedResponse(Generic[T]):
    items: List[T]
    total: int
    page: int
    page_size: int
    has_next: bool
    has_previous: bool
