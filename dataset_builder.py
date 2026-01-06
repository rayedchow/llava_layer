from __future__ import annotations
import json
import logging
import random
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
    Iterator,
    Callable,
    Union,
)
import hashlib
from .types import (
    ListingData,
    ListingLabel,
    LabeledSample,
    TrainingBatch,
    DatasetSplit,
    ScamCategory,
)
from .config import TrainingConfig, PathConfig, get_config

logger = logging.getLogger(__name__)


class TextAugmenter:
    SYNONYMS: Dict[str, List[str]] = {
        "wire transfer": ["bank transfer", "money transfer", "Western Union"],
        "deposit": ["security deposit", "holding fee", "reservation fee"],
        "overseas": ["abroad", "out of country", "international"],
        "urgent": ["immediately", "ASAP", "right away", "today"],
        "available": ["ready", "vacant", "for rent", "open"],
        "landlord": ["owner", "property manager", "lessor"],
        "apartment": ["unit", "flat", "place", "space"],
    }

    def __init__(self, augmentation_factor: int = 2):
        self.augmentation_factor = augmentation_factor

    def augment(self, sample: LabeledSample) -> List[LabeledSample]:
        augmented = [sample]  # Include original
        if self.augmentation_factor <= 1:
            return augmented
        text = sample.listing.description
        for i in range(self.augmentation_factor - 1):
            new_text = text
            if random.random() < 0.5:
                new_text = self._synonym_replace(new_text)
            if random.random() < 0.3:
                new_text = self._word_dropout(new_text, dropout_rate=0.1)
            if random.random() < 0.2:
                new_text = self._random_case(new_text)
            aug_listing = ListingData(
                id=f"{sample.listing.id}_aug{i}",
                title=sample.listing.title,
                description=new_text,
                price=sample.listing.price,
                location=sample.listing.location,
                contact_method=sample.listing.contact_method,
                contact_info=sample.listing.contact_info,
                images=sample.listing.images,
                metadata=sample.listing.metadata,
            )
            aug_sample = LabeledSample(
                listing=aug_listing,
                label=sample.label,
                label_source=f"{sample.label_source}_augmented",
                labeler_confidence=sample.labeler_confidence * 0.95,
                scam_categories=sample.scam_categories,
            )
            augmented.append(aug_sample)
        return augmented

    def _synonym_replace(self, text: str) -> str:
        result = text
        for word, synonyms in self.SYNONYMS.items():
            if word.lower() in result.lower():
                replacement = random.choice(synonyms)
                import re

                result = re.sub(
                    re.escape(word), replacement, result, count=1, flags=re.IGNORECASE
                )
        return result

    def _word_dropout(self, text: str, dropout_rate: float = 0.1) -> str:
        words = text.split()
        kept = [w for w in words if random.random() > dropout_rate]
        return " ".join(kept) if kept else text

    def _random_case(self, text: str) -> str:
        chars = list(text)
        for i in range(len(chars)):
            if random.random() < 0.05:
                chars[i] = chars[i].swapcase()
        return "".join(chars)


@dataclass
class ExtractedFeatures:
    text: str
    title: str
    text_length: int
    word_count: int
    avg_word_length: float
    uppercase_ratio: float
    punctuation_ratio: float
    has_price: bool
    has_location: bool
    has_contact: bool
    has_images: bool
    image_count: int
    signal_count: int
    signal_categories: List[str]
    max_signal_weight: float
    label: int  # 0=safe, 1=scam, 2=sketchy
    label_str: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "title": self.title,
            "text_length": self.text_length,
            "word_count": self.word_count,
            "avg_word_length": self.avg_word_length,
            "uppercase_ratio": self.uppercase_ratio,
            "punctuation_ratio": self.punctuation_ratio,
            "has_price": int(self.has_price),
            "has_location": int(self.has_location),
            "has_contact": int(self.has_contact),
            "has_images": int(self.has_images),
            "image_count": self.image_count,
            "signal_count": self.signal_count,
            "max_signal_weight": self.max_signal_weight,
            "label": self.label,
            "label_str": self.label_str,
        }


class FeatureExtractor:
    LABEL_TO_INT = {
        ListingLabel.LEGITIMATE: 0,
        ListingLabel.SCAM: 1,
        ListingLabel.SKETCHY: 2,
        ListingLabel.UNKNOWN: 2,  # Treat unknown as sketchy
    }

    def extract(self, sample: LabeledSample) -> ExtractedFeatures:
        listing = sample.listing
        text = listing.full_text
        words = text.split()
        word_count = len(words)
        avg_word_length = sum(len(w) for w in words) / word_count if words else 0
        uppercase_chars = sum(1 for c in text if c.isupper())
        uppercase_ratio = uppercase_chars / len(text) if text else 0
        punct_chars = sum(1 for c in text if c in "!?.,;:'\"")
        punct_ratio = punct_chars / len(text) if text else 0
        return ExtractedFeatures(
            text=text[:2000],  # Truncate for model
            title=listing.title[:200] if listing.title else "",
            text_length=len(text),
            word_count=word_count,
            avg_word_length=avg_word_length,
            uppercase_ratio=uppercase_ratio,
            punctuation_ratio=punct_ratio,
            has_price=listing.price is not None,
            has_location=bool(listing.location),
            has_contact=bool(listing.contact_method or listing.contact_info),
            has_images=listing.has_images,
            image_count=len(listing.images),
            signal_count=len(sample.scam_categories),
            signal_categories=[c.value for c in sample.scam_categories],
            max_signal_weight=0.0,  # Computed during classification
            label=self.LABEL_TO_INT.get(sample.label, 2),
            label_str=sample.label.value,
        )

    def extract_batch(self, samples: List[LabeledSample]) -> List[ExtractedFeatures]:
        return [self.extract(s) for s in samples]


class DatasetSplitter:
    def __init__(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        stratify: bool = True,
        random_seed: int = 42,
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.stratify = stratify
        self.random_seed = random_seed
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    def split(
        self, samples: List[LabeledSample]
    ) -> Dict[DatasetSplit, List[LabeledSample]]:
        random.seed(self.random_seed)
        if self.stratify:
            return self._stratified_split(samples)
        else:
            return self._random_split(samples)

    def _stratified_split(
        self, samples: List[LabeledSample]
    ) -> Dict[DatasetSplit, List[LabeledSample]]:
        by_label: Dict[ListingLabel, List[LabeledSample]] = defaultdict(list)
        for sample in samples:
            by_label[sample.label].append(sample)
        splits = {
            DatasetSplit.TRAIN: [],
            DatasetSplit.VALIDATION: [],
            DatasetSplit.TEST: [],
        }
        for label, label_samples in by_label.items():
            random.shuffle(label_samples)
            n = len(label_samples)
            train_end = int(n * self.train_ratio)
            val_end = train_end + int(n * self.val_ratio)
            splits[DatasetSplit.TRAIN].extend(label_samples[:train_end])
            splits[DatasetSplit.VALIDATION].extend(label_samples[train_end:val_end])
            splits[DatasetSplit.TEST].extend(label_samples[val_end:])
        for split_samples in splits.values():
            random.shuffle(split_samples)
        return splits

    def _random_split(
        self, samples: List[LabeledSample]
    ) -> Dict[DatasetSplit, List[LabeledSample]]:
        shuffled = samples.copy()
        random.shuffle(shuffled)
        n = len(shuffled)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)
        return {
            DatasetSplit.TRAIN: shuffled[:train_end],
            DatasetSplit.VALIDATION: shuffled[train_end:val_end],
            DatasetSplit.TEST: shuffled[val_end:],
        }


class ClassBalancer:
    def __init__(
        self,
        strategy: str = "oversample",  # "oversample", "undersample", "hybrid"
        target_ratio: Optional[Dict[ListingLabel, float]] = None,
    ):
        self.strategy = strategy
        self.target_ratio = target_ratio or {
            ListingLabel.LEGITIMATE: 0.4,
            ListingLabel.SCAM: 0.35,
            ListingLabel.SKETCHY: 0.25,
        }

    def balance(
        self,
        samples: List[LabeledSample],
        augmenter: Optional[TextAugmenter] = None,
    ) -> List[LabeledSample]:
        counts = Counter(s.label for s in samples)
        total = len(samples)
        logger.info(f"Original distribution: {dict(counts)}")
        if self.strategy == "oversample":
            return self._oversample(samples, counts, augmenter)
        elif self.strategy == "undersample":
            return self._undersample(samples, counts)
        else:  # hybrid
            return self._hybrid(samples, counts, augmenter)

    def _oversample(
        self,
        samples: List[LabeledSample],
        counts: Counter,
        augmenter: Optional[TextAugmenter],
    ) -> List[LabeledSample]:
        max_count = max(counts.values())
        balanced = []
        by_label = defaultdict(list)
        for s in samples:
            by_label[s.label].append(s)
        for label, label_samples in by_label.items():
            balanced.extend(label_samples)
            needed = max_count - len(label_samples)
            if needed > 0:
                if augmenter:
                    while len(balanced) - sum(counts.values()) < needed:
                        original = random.choice(label_samples)
                        augmented = augmenter.augment(original)
                        balanced.extend(augmented[1:])  # Skip original
                else:
                    extras = random.choices(label_samples, k=needed)
                    balanced.extend(extras)
        random.shuffle(balanced)
        logger.info(f"Oversampled to {len(balanced)} samples")
        return balanced

    def _undersample(
        self,
        samples: List[LabeledSample],
        counts: Counter,
    ) -> List[LabeledSample]:
        min_count = min(counts.values())
        balanced = []
        by_label = defaultdict(list)
        for s in samples:
            by_label[s.label].append(s)
        for label, label_samples in by_label.items():
            sampled = random.sample(label_samples, min_count)
            balanced.extend(sampled)
        random.shuffle(balanced)
        logger.info(f"Undersampled to {len(balanced)} samples")
        return balanced

    def _hybrid(
        self,
        samples: List[LabeledSample],
        counts: Counter,
        augmenter: Optional[TextAugmenter],
    ) -> List[LabeledSample]:
        median_count = sorted(counts.values())[len(counts) // 2]
        balanced = []
        by_label = defaultdict(list)
        for s in samples:
            by_label[s.label].append(s)
        for label, label_samples in by_label.items():
            current_count = len(label_samples)
            if current_count > median_count * 1.5:
                sampled = random.sample(label_samples, median_count)
                balanced.extend(sampled)
            elif current_count < median_count * 0.75:
                balanced.extend(label_samples)
                needed = median_count - current_count
                if augmenter:
                    for _ in range(needed):
                        original = random.choice(label_samples)
                        augmented = augmenter.augment(original)
                        if len(augmented) > 1:
                            balanced.append(augmented[1])
                else:
                    extras = random.choices(label_samples, k=needed)
                    balanced.extend(extras)
            else:
                balanced.extend(label_samples)
        random.shuffle(balanced)
        logger.info(f"Hybrid balanced to {len(balanced)} samples")
        return balanced


class DatasetBuilder:
    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        paths: Optional[PathConfig] = None,
    ):
        self.config = config or get_config().training
        self.paths = paths or get_config().paths
        self.augmenter = TextAugmenter(augmentation_factor=2)
        self.feature_extractor = FeatureExtractor()
        self.splitter = DatasetSplitter(
            train_ratio=self.config.train_split_ratio,
            val_ratio=self.config.val_split_ratio,
            test_ratio=self.config.test_split_ratio,
            stratify=self.config.stratify_by_label,
        )
        self.balancer = ClassBalancer(strategy="hybrid")
        self._samples: List[LabeledSample] = []
        self._splits: Dict[DatasetSplit, List[LabeledSample]] = {}
        self._features: Dict[DatasetSplit, List[ExtractedFeatures]] = {}

    def add_samples(self, samples: List[LabeledSample]) -> int:
        self._samples.extend(samples)
        logger.info(f"Added {len(samples)} samples, total: {len(self._samples)}")
        return len(self._samples)

    def load_from_file(self, path: Path) -> int:
        samples = []
        with open(path) as f:
            for line in f:
                data = json.loads(line)
                listing = ListingData(
                    id=data.get("id", ""),
                    title=data.get("title", ""),
                    description=data.get("description", ""),
                    price=data.get("price"),
                    location=data.get("location", ""),
                    contact_method=data.get("contact_method", ""),
                )
                sample = LabeledSample(
                    listing=listing,
                    label=ListingLabel(data.get("label", "unknown")),
                    label_source=data.get("source", "file"),
                    labeler_confidence=data.get("confidence", 1.0),
                )
                samples.append(sample)
        return self.add_samples(samples)

    def build(
        self,
        balance: bool = True,
        augment: bool = True,
    ) -> Dict[DatasetSplit, List[ExtractedFeatures]]:
        if not self._samples:
            raise ValueError(
                "No samples loaded. Call add_samples or load_from_file first."
            )
        logger.info(f"Building dataset from {len(self._samples)} samples")
        samples = self._samples.copy()
        if balance:
            augmenter = self.augmenter if augment else None
            samples = self.balancer.balance(samples, augmenter)
        self._splits = self.splitter.split(samples)
        if augment and not balance:
            augmented_train = []
            for sample in self._splits[DatasetSplit.TRAIN]:
                augmented_train.extend(self.augmenter.augment(sample))
            self._splits[DatasetSplit.TRAIN] = augmented_train
        self._features = {}
        for split, split_samples in self._splits.items():
            self._features[split] = self.feature_extractor.extract_batch(split_samples)
        for split, features in self._features.items():
            label_counts = Counter(f.label for f in features)
            logger.info(
                f"{split.value}: {len(features)} samples, "
                f"distribution: {dict(label_counts)}"
            )
        return self._features

    def export_huggingface(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for split, features in self._features.items():
            output_path = output_dir / f"{split.value}.jsonl"
            with open(output_path, "w") as f:
                for feat in features:
                    record = {
                        "text": feat.text,
                        "label": feat.label,
                    }
                    f.write(json.dumps(record) + "\n")
            logger.info(f"Exported {len(features)} samples to {output_path}")

    def export_pytorch(self, output_path: Path) -> None:
        import torch

        data = {
            split.value: {
                "texts": [f.text for f in features],
                "labels": torch.tensor([f.label for f in features]),
                "metadata": [f.to_dict() for f in features],
            }
            for split, features in self._features.items()
        }
        torch.save(data, output_path)
        logger.info(f"Exported PyTorch dataset to {output_path}")

    def export_csv(self, output_dir: Path) -> None:
        import csv

        output_dir.mkdir(parents=True, exist_ok=True)
        for split, features in self._features.items():
            output_path = output_dir / f"{split.value}.csv"
            with open(output_path, "w", newline="") as f:
                if features:
                    writer = csv.DictWriter(f, fieldnames=features[0].to_dict().keys())
                    writer.writeheader()
                    for feat in features:
                        writer.writerow(feat.to_dict())
            logger.info(f"Exported {len(features)} samples to {output_path}")

    @property
    def statistics(self) -> Dict[str, Any]:
        stats = {
            "total_samples": len(self._samples),
            "splits": {},
        }
        for split, features in self._features.items():
            label_counts = Counter(f.label for f in features)
            stats["splits"][split.value] = {
                "count": len(features),
                "label_distribution": dict(label_counts),
                "avg_text_length": sum(f.text_length for f in features) / len(features)
                if features
                else 0,
            }
        return stats
