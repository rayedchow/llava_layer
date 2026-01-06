from __future__ import annotations
import json
import logging
import re
import time
import hashlib
from collections import OrderedDict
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
)
from concurrent.futures import ThreadPoolExecutor
import threading
import torch
import torch.nn.functional as F
from .types import (
    ListingData,
    ListingLabel,
    ClassificationResult,
    ScamCategory,
    ScamSignal,
    ScamSignalCollection,
    ConfidenceLevel,
    Result,
)
from .config import DetectionConfig, PathConfig, get_config

logger = logging.getLogger(__name__)


class LRUCache:
    def __init__(self, max_size: int = 10000, ttl_hours: int = 24):
        self.max_size = max_size
        self.ttl = timedelta(hours=ttl_hours)
        self._cache: OrderedDict[str, Tuple[ClassificationResult, datetime]] = (
            OrderedDict()
        )
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[ClassificationResult]:
        with self._lock:
            if key not in self._cache:
                return None

            result, timestamp = self._cache[key]

            if datetime.now() - timestamp > self.ttl:
                del self._cache[key]
                return None

            self._cache.move_to_end(key)
            return result

    def put(self, key: str, result: ClassificationResult) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.max_size:
                    self._cache.popitem(last=False)

            self._cache[key] = (result, datetime.now())

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)


class RuleBasedDetector:
    SCAM_PATTERNS: Dict[ScamCategory, List[Tuple[str, float]]] = {
        ScamCategory.WIRE_TRANSFER: [
            (r"wire\s*(transfer|money|funds)", 0.9),
            (r"western\s*union", 0.95),
            (r"moneygram", 0.95),
            (r"send\s*(money|payment)\s*(first|before)", 0.85),
            (r"(zelle|venmo|cashapp)\s*only", 0.7),
        ],
        ScamCategory.OVERSEAS_LANDLORD: [
            (
                r"(i\'?m|i\s*am|currently)\s*(overseas|abroad|out\s*of\s*(the\s*)?country)",
                0.85,
            ),
            (r"(mission|missionary)\s*(trip|work)", 0.8),
            (r"(work|business|medical)\s*(trip|emergency)\s*(overseas|abroad)", 0.75),
        ],
        ScamCategory.NO_VIEWING: [
            (
                r"(can\'?t|cannot|won\'?t|unable\s*to)\s*(show|meet|do\s*a?\s*viewing)",
                0.8,
            ),
            (r"(mail|send|ship)\s*(you\s*)?(the\s*)?keys?", 0.9),
            (r"no\s*(in[\s-]person\s*)?(viewing|showing|tour)", 0.75),
        ],
        ScamCategory.TOO_GOOD_PRICE: [
            (r"\$[1-5]00\s*/?(\s*month|mo\b)", 0.7),  # Suspiciously cheap
            (r"(reduced|discounted|below\s*market)\s*(price|rent)", 0.5),
        ],
        ScamCategory.PRESSURE_TACTICS: [
            (
                r"(act|decide|respond|apply)\s*(fast|quick(ly)?|now|today|immediately|asap)",
                0.7,
            ),
            (r"(many|several|other)\s*(interested|applicants|people)", 0.6),
            (r"(won\'?t|will\s*not)\s*(last|be\s*available)\s*(long)?", 0.6),
            (r"first\s*(come|one|person)\s*(first\s*serve)?", 0.5),
        ],
        ScamCategory.DEPOSIT_SCAM: [
            (
                r"(deposit|fee|payment)\s*(before|without)\s*(viewing|seeing|meeting)",
                0.9,
            ),
            (r"(send|pay)\s*(deposit|first\s*month)\s*(first|now|today)", 0.85),
            (r"(hold|reserve)\s*(the\s*)?(place|apartment|room)\s*(fee)?", 0.6),
        ],
        ScamCategory.IDENTITY_THEFT: [
            (r"(ssn|social\s*security\s*(number)?)", 0.95),
            (r"(bank\s*account|credit\s*card)\s*(number|details|info)", 0.9),
            (r"(copy|scan|photo)\s*(of\s*)?(your\s*)?(id|license|passport)", 0.7),
        ],
        ScamCategory.MISSING_PHOTOS: [
            (r"(no\s*)?photo(s|graph)?s?\s*(available|yet|coming)", 0.5),
        ],
    }

    LEGITIMATE_PATTERNS: List[Tuple[str, float]] = [
        (r"(open\s*house|showing|tour)\s*(on|this|next|every)", -0.3),
        (r"(lease|contract)\s*(signing|available)", -0.2),
        (r"(broker|realtor|agent|property\s*manager)", -0.3),
        (r"(verified|licensed|registered)", -0.2),
        (r"(video\s*tour|virtual\s*showing)", -0.15),
    ]

    def __init__(self, config: DetectionConfig):
        self.config = config
        self._compiled_patterns: Dict[ScamCategory, List[Tuple[re.Pattern, float]]] = {}
        self._compiled_legitimate: List[Tuple[re.Pattern, float]] = []
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        for category, patterns in self.SCAM_PATTERNS.items():
            self._compiled_patterns[category] = [
                (re.compile(p, re.IGNORECASE), weight) for p, weight in patterns
            ]

        self._compiled_legitimate = [
            (re.compile(p, re.IGNORECASE), weight)
            for p, weight in self.LEGITIMATE_PATTERNS
        ]

    def detect(self, listing: ListingData) -> ScamSignalCollection:
        signals = ScamSignalCollection()
        text = listing.full_text

        for category, patterns in self._compiled_patterns.items():
            for pattern, base_weight in patterns:
                match = pattern.search(text)
                if match:
                    config_weight = self.config.signal_weights.get(category.value, 1.0)

                    signal = ScamSignal(
                        category=category,
                        description=f"Pattern match: {category.value}",
                        confidence=min(1.0, base_weight * config_weight),
                        source="rule_based",
                        evidence=match.group()[:100],
                        weight=config_weight,
                    )
                    signals.add(signal)

        structural_signals = self._check_structural_signals(listing)
        for signal in structural_signals:
            signals.add(signal)

        return signals

    def _check_structural_signals(self, listing: ListingData) -> List[ScamSignal]:
        signals = []

        if not listing.has_images:
            signals.append(
                ScamSignal(
                    category=ScamCategory.MISSING_PHOTOS,
                    description="Listing has no photos",
                    confidence=0.5,
                    source="structural",
                    evidence="No images provided",
                    weight=self.config.signal_weights.get("no_property_photos", 1.5),
                )
            )

        if listing.text_length < 50:
            signals.append(
                ScamSignal(
                    category=ScamCategory.MISSING_PHOTOS,  # Reuse for missing info
                    description="Suspiciously short description",
                    confidence=0.4,
                    source="structural",
                    evidence=f"Description only {listing.text_length} characters",
                    weight=1.0,
                )
            )

        if listing.price is not None:
            if listing.price < 300:
                signals.append(
                    ScamSignal(
                        category=ScamCategory.TOO_GOOD_PRICE,
                        description="Unrealistically low price",
                        confidence=0.8,
                        source="structural",
                        evidence=f"${listing.price}/month",
                        weight=self.config.signal_weights.get(
                            "unrealistic_pricing", 2.0
                        ),
                    )
                )
            elif listing.price < 600 and "cambridge" in listing.location.lower():
                signals.append(
                    ScamSignal(
                        category=ScamCategory.TOO_GOOD_PRICE,
                        description="Price below market rate for Cambridge",
                        confidence=0.7,
                        source="structural",
                        evidence=f"${listing.price}/month in Cambridge",
                        weight=self.config.signal_weights.get(
                            "unrealistic_pricing", 2.0
                        ),
                    )
                )

        return signals

    def calculate_scam_probability(self, signals: ScamSignalCollection) -> float:
        if not signals.signals:
            return 0.0

        total_score = signals.total_score

        high_risk_bonus = signals.high_risk_count * 0.15

        probability = min(1.0, (total_score / 5.0) + high_risk_bonus)

        return probability


class TextModelClassifier:
    def __init__(self, model_path: Path, device: str = "cpu"):
        self.model_path = model_path
        self.device = torch.device(device)
        self._model = None
        self._tokenizer = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return

        try:
            from transformers import AutoTokenizer
            from .fine_tuner import ScamDetectionModel

            tokenizer_path = self.model_path.parent
            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

            checkpoint = torch.load(self.model_path, map_location=self.device)

            from transformers import AutoModel

            config_path = self.model_path.parent / "config.json"

            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                base_model_name = config.get("base_model", "microsoft/deberta-v3-base")
            else:
                base_model_name = "microsoft/deberta-v3-base"

            base_model = AutoModel.from_pretrained(base_model_name)
            self._model = ScamDetectionModel(base_model, num_labels=3)
            self._model.load_state_dict(checkpoint)
            self._model.to(self.device)
            self._model.eval()

            self._loaded = True
            logger.info(f"Loaded text model from {self.model_path}")

        except Exception as e:
            logger.warning(f"Failed to load text model: {e}")
            self._create_mock_model()

    def _create_mock_model(self) -> None:
        class MockTokenizer:
            def __call__(self, text, **kwargs):
                return {
                    "input_ids": torch.randint(0, 1000, (1, 128)),
                    "attention_mask": torch.ones(1, 128),
                }

        class MockModel:
            def eval(self):
                return self

            def to(self, device):
                return self

            def predict(self, input_ids, attention_mask):
                probs = F.softmax(torch.randn(input_ids.shape[0], 3), dim=-1)
                preds = torch.argmax(probs, dim=-1)
                return preds, probs

        self._tokenizer = MockTokenizer()
        self._model = MockModel()
        self._loaded = True
        logger.warning("Using mock text model")

    def classify(self, listing: ListingData) -> Tuple[ListingLabel, float, List[float]]:
        if not self._loaded:
            self.load()

        text = f"{listing.title} [SEP] {listing.description[:1500]}"
        inputs = self._tokenizer(
            text,
            truncation=True,
            max_length=512,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            preds, probs = self._model.predict(input_ids, attention_mask)

        pred_label = preds[0].item()
        class_probs = probs[0].tolist()
        confidence = max(class_probs)

        label_map = {
            0: ListingLabel.LEGITIMATE,
            1: ListingLabel.SCAM,
            2: ListingLabel.SKETCHY,
        }

        return label_map[pred_label], confidence, class_probs


class ScamDetector:
    LABEL_NAMES = ["safe", "scam", "sketchy"]

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        paths: Optional[PathConfig] = None,
    ):
        full_config = get_config()
        self.config = config or full_config.detection
        self.paths = paths or full_config.paths

        self.rule_detector = RuleBasedDetector(self.config)

        model_path = self.paths.finetuned_model_dir / "latest" / "model.pt"
        self.text_classifier = TextModelClassifier(
            model_path=model_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        self.cache = (
            LRUCache(
                max_size=self.config.cache_max_size,
                ttl_hours=self.config.cache_ttl_hours,
            )
            if self.config.enable_cache
            else None
        )

        self._stats = {
            "total_classifications": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "errors": 0,
            "total_inference_time_ms": 0.0,
        }

    def classify(
        self,
        listing: ListingData,
        use_cache: bool = True,
    ) -> ClassificationResult:
        start_time = time.time()

        cache_key = listing.content_hash()
        if use_cache and self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                self._stats["cache_hits"] += 1
                return cached
            self._stats["cache_misses"] += 1

        try:
            result = self._classify_internal(listing)

            if self.cache:
                self.cache.put(cache_key, result)

            self._stats["total_classifications"] += 1
            self._stats["total_inference_time_ms"] += result.inference_time_ms

            if self.config.log_low_confidence:
                if result.confidence < self.config.low_confidence_threshold:
                    logger.info(
                        f"Low confidence prediction for {listing.id}: "
                        f"{result.label.value} ({result.confidence:.2f})"
                    )

            return result

        except Exception as e:
            self._stats["errors"] += 1
            logger.error(f"Classification error for {listing.id}: {e}")

            return self._create_fallback_result(listing, str(e))

    def _classify_internal(self, listing: ListingData) -> ClassificationResult:
        start_time = time.time()

        signals = ScamSignalCollection()
        component_scores: Dict[str, Tuple[ListingLabel, float]] = {}

        if self.config.use_rule_based:
            rule_signals = self.rule_detector.detect(listing)
            for signal in rule_signals.signals:
                signals.add(signal)

            rule_prob = self.rule_detector.calculate_scam_probability(rule_signals)
            if rule_prob > 0.7:
                component_scores["rules"] = (ListingLabel.SCAM, rule_prob)
            elif rule_prob > 0.4:
                component_scores["rules"] = (ListingLabel.SKETCHY, rule_prob)
            else:
                component_scores["rules"] = (ListingLabel.LEGITIMATE, 1 - rule_prob)

        if self.config.use_text_model:
            try:
                text_label, text_conf, text_probs = self.text_classifier.classify(
                    listing
                )
                component_scores["text_model"] = (text_label, text_conf)

                if text_label in (ListingLabel.SCAM, ListingLabel.SKETCHY):
                    signals.add(
                        ScamSignal(
                            category=ScamCategory.PRESSURE_TACTICS,  # Generic
                            description="Model detected scam patterns",
                            confidence=text_conf,
                            source="text_model",
                            evidence="Neural network classification",
                            weight=1.0,
                        )
                    )
            except Exception as e:
                logger.warning(f"Text model failed, using rules only: {e}")

        final_label, final_confidence = self._ensemble_score(component_scores)

        if final_label == ListingLabel.SCAM:
            scam_prob = final_confidence
        elif final_label == ListingLabel.SKETCHY:
            scam_prob = 0.3 + final_confidence * 0.4
        else:
            scam_prob = (1 - final_confidence) * 0.3

        inference_time = (time.time() - start_time) * 1000

        return ClassificationResult(
            listing_id=listing.id,
            label=final_label,
            confidence=final_confidence,
            confidence_level=ConfidenceLevel.from_score(final_confidence),
            scam_probability=scam_prob,
            signals=signals,
            model_version=self._get_model_version(),
            inference_time_ms=inference_time,
            top_signals=sorted(
                signals.signals, key=lambda s: s.weighted_score, reverse=True
            )[:3],
        )

    def _ensemble_score(
        self, component_scores: Dict[str, Tuple[ListingLabel, float]]
    ) -> Tuple[ListingLabel, float]:
        if not component_scores:
            return ListingLabel.UNKNOWN, 0.0

        weights = {
            "text_model": self.config.text_model_weight,
            "image_model": self.config.image_model_weight,
            "rules": self.config.rule_based_weight,
        }

        label_scores: Dict[ListingLabel, float] = {}

        for component, (label, confidence) in component_scores.items():
            weight = weights.get(component, 0.5)
            label_scores[label] = label_scores.get(label, 0) + confidence * weight

        best_label = max(label_scores.items(), key=lambda x: x[1])

        total_weight = sum(weights.get(c, 0.5) for c in component_scores.keys())
        confidence = min(1.0, best_label[1] / total_weight)

        return best_label[0], confidence

    def _create_fallback_result(
        self, listing: ListingData, error: str
    ) -> ClassificationResult:
        return ClassificationResult(
            listing_id=listing.id,
            label=ListingLabel.SKETCHY,  # Err on side of caution
            confidence=0.3,
            confidence_level=ConfidenceLevel.LOW,
            scam_probability=0.5,
            signals=ScamSignalCollection(),
            model_version="fallback",
            inference_time_ms=0,
            explanation=f"Classification failed: {error}. Marked for review.",
        )

    def _get_model_version(self) -> str:
        latest_link = self.paths.finetuned_model_dir / "latest"
        if latest_link.exists() and latest_link.is_symlink():
            return latest_link.resolve().name
        return "v1_initial"

    def classify_batch(
        self,
        listings: List[ListingData],
        max_workers: int = 4,
    ) -> List[ClassificationResult]:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(self.classify, listings))
        return results

    @property
    def statistics(self) -> Dict[str, Any]:
        avg_time = (
            self._stats["total_inference_time_ms"]
            / self._stats["total_classifications"]
            if self._stats["total_classifications"] > 0
            else 0
        )

        cache_hit_rate = (
            self._stats["cache_hits"]
            / (self._stats["cache_hits"] + self._stats["cache_misses"])
            if (self._stats["cache_hits"] + self._stats["cache_misses"]) > 0
            else 0
        )

        return {
            **self._stats,
            "average_inference_time_ms": avg_time,
            "cache_hit_rate": cache_hit_rate,
            "cache_size": self.cache.size if self.cache else 0,
            "model_version": self._get_model_version(),
        }
