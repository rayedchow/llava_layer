from __future__ import annotations
import re
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import (
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    Iterator,
    Callable,
    Any,
)
import hashlib
from .types import ScamCategory, ScamSignal
from .config import DormspamConfig, get_config

logger = logging.getLogger(__name__)


@dataclass
class RawSurveyResponse:
    response_id: str
    timestamp: datetime
    scam_description: str
    red_flags_noted: List[str]
    platform: str  # craigslist, facebook, etc.
    outcome: str  # "avoided", "lost_money", "reported"
    loss_amount: Optional[float] = None
    additional_notes: Optional[str] = None


@dataclass
class ExtractedPattern:
    pattern_id: str
    text: str
    regex: Optional[str]
    category: ScamCategory
    frequency: int
    severity_score: float  # 0-1, based on outcomes
    source_responses: List[str]  # Response IDs
    example_contexts: List[str]

    @property
    def weight(self) -> float:
        return min(1.0, (self.frequency / 10) * self.severity_score)


@dataclass
class PatternCluster:
    cluster_id: str
    representative_pattern: str
    patterns: List[ExtractedPattern]
    category: ScamCategory
    combined_frequency: int
    mean_severity: float

    def merge(self, other: "PatternCluster") -> "PatternCluster":
        return PatternCluster(
            cluster_id=self.cluster_id,
            representative_pattern=self.representative_pattern,
            patterns=self.patterns + other.patterns,
            category=self.category,
            combined_frequency=self.combined_frequency + other.combined_frequency,
            mean_severity=(self.mean_severity + other.mean_severity) / 2,
        )


class TextNormalizer:
    TERM_MAPPINGS: Dict[str, str] = {
        "wire transfer": "wire_transfer",
        "western union": "wire_transfer",
        "moneygram": "wire_transfer",
        "bank transfer": "wire_transfer",
        "zelle": "digital_payment",
        "venmo": "digital_payment",
        "cashapp": "digital_payment",
        "cash app": "digital_payment",
        "overseas": "foreign_location",
        "abroad": "foreign_location",
        "out of country": "foreign_location",
        "out of the country": "foreign_location",
        "can't meet": "no_meeting",
        "cannot meet": "no_meeting",
        "unable to meet": "no_meeting",
        "won't be able to show": "no_meeting",
        "deposit": "upfront_payment",
        "security deposit": "upfront_payment",
        "holding fee": "upfront_payment",
        "application fee": "upfront_payment",
    }

    STOPWORDS: Set[str] = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "must",
        "shall",
        "can",
        "need",
        "dare",
        "ought",
        "used",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "again",
        "further",
        "then",
        "once",
    }

    def __init__(self, use_stemming: bool = True, remove_stopwords: bool = True):
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords

    def normalize(self, text: str) -> str:
        text = text.lower()

        for term, replacement in self.TERM_MAPPINGS.items():
            text = text.replace(term, replacement)

        text = re.sub(r"[^\w\s]", " ", text)

        text = re.sub(r"\s+", " ", text).strip()

        if self.remove_stopwords:
            words = text.split()
            words = [w for w in words if w not in self.STOPWORDS]
            text = " ".join(words)

        return text

    def extract_ngrams(self, text: str, n_range: Tuple[int, int] = (2, 5)) -> List[str]:
        words = text.split()
        ngrams = []

        for n in range(n_range[0], n_range[1] + 1):
            for i in range(len(words) - n + 1):
                ngram = " ".join(words[i : i + n])
                ngrams.append(ngram)

        return ngrams


class PatternMatcher:
    REGEX_PATTERNS: Dict[ScamCategory, List[str]] = {
        ScamCategory.WIRE_TRANSFER: [
            r"wire\s*(transfer|money|funds)",
            r"western\s*union",
            r"moneygram",
            r"send\s*(money|payment)\s*first",
        ],
        ScamCategory.OVERSEAS_LANDLORD: [
            r"(i\'?m|currently|living)\s*(overseas|abroad|out\s*of)",
            r"(work|mission|missionary)\s*(trip|abroad|overseas)",
            r"cannot\s*(show|meet|be\s*there)",
        ],
        ScamCategory.NO_VIEWING: [
            r"(can\'?t|cannot|won\'?t)\s*(show|meet|view)",
            r"no\s*(viewing|showing|tour)",
            r"(keys?|access)\s*(mail|send|ship)",
        ],
        ScamCategory.TOO_GOOD_PRICE: [
            r"(price|rent)\s*(negotiable|flexible|reduced)",
            r"(urgent|must)\s*(rent|lease|move)",
            r"(below|under)\s*market",
        ],
        ScamCategory.PRESSURE_TACTICS: [
            r"(act|decide|respond)\s*(fast|quick|now|today)",
            r"(many|other|several)\s*(interested|applicants)",
            r"(won\'?t|will\s*not)\s*(last|be\s*available)",
            r"first\s*(come|one|person)",
        ],
        ScamCategory.UPFRONT_FEES: [
            r"(deposit|fee|payment)\s*before\s*(viewing|seeing|meeting)",
            r"(send|pay|transfer)\s*(deposit|fee)\s*first",
            r"hold\s*(apartment|room|place)\s*(fee|deposit)",
        ],
        ScamCategory.IDENTITY_THEFT: [
            r"(ssn|social\s*security|passport)",
            r"(bank|credit\s*card)\s*(number|details|info)",
            r"(copy|scan)\s*(id|license|passport)",
        ],
    }

    def __init__(self):
        self._compiled_patterns: Dict[ScamCategory, List[re.Pattern]] = {}
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        for category, patterns in self.REGEX_PATTERNS.items():
            self._compiled_patterns[category] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def find_matches(self, text: str) -> List[Tuple[ScamCategory, str, str]]:
        matches = []

        for category, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    matches.append((category, pattern.pattern, match.group()))

        return matches

    def score_text(self, text: str) -> Dict[ScamCategory, float]:
        scores: Dict[ScamCategory, float] = defaultdict(float)
        matches = self.find_matches(text)

        for category, _, _ in matches:
            scores[category] += 0.25  # Each match adds to score

        for category in scores:
            scores[category] = min(1.0, scores[category])

        return dict(scores)


class SurveyDataLoader:
    def __init__(self, data_path: Optional[Path] = None):
        self.data_path = data_path

    def load_from_json(self, path: Path) -> List[RawSurveyResponse]:
        with open(path) as f:
            data = json.load(f)

        responses = []
        for item in data:
            response = RawSurveyResponse(
                response_id=item.get(
                    "id",
                    hashlib.md5(item.get("description", "").encode()).hexdigest()[:8],
                ),
                timestamp=datetime.fromisoformat(
                    item.get("timestamp", datetime.now().isoformat())
                ),
                scam_description=item.get("description", ""),
                red_flags_noted=item.get("red_flags", []),
                platform=item.get("platform", "unknown"),
                outcome=item.get("outcome", "unknown"),
                loss_amount=item.get("loss_amount"),
                additional_notes=item.get("notes"),
            )
            responses.append(response)

        return responses

    def load_from_csv(self, path: Path) -> List[RawSurveyResponse]:
        import csv

        responses = []
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                response = RawSurveyResponse(
                    response_id=row.get("id", ""),
                    timestamp=datetime.now(),
                    scam_description=row.get("description", ""),
                    red_flags_noted=row.get("red_flags", "").split(";"),
                    platform=row.get("platform", "unknown"),
                    outcome=row.get("outcome", "unknown"),
                )
                responses.append(response)

        return responses

    def generate_synthetic_data(self, count: int = 100) -> List[RawSurveyResponse]:
        import random

        scam_templates = [
            {
                "description": "Landlord said they're overseas on a mission trip and can't show the apartment. Asked for deposit via wire transfer.",
                "red_flags": ["overseas landlord", "wire transfer", "no viewing"],
                "platform": "craigslist",
                "outcome": "avoided",
            },
            {
                "description": "Price was way below market rate. When I asked to see the place, they said just send first month and deposit to hold it.",
                "red_flags": ["too cheap", "pay before viewing"],
                "platform": "facebook",
                "outcome": "avoided",
            },
            {
                "description": "They wanted my SSN and bank details for a 'background check' before I could even view the apartment.",
                "red_flags": ["personal info request", "no viewing"],
                "platform": "craigslist",
                "outcome": "avoided",
            },
            {
                "description": "Said they had many interested applicants and I needed to decide today. Pressure to send deposit immediately.",
                "red_flags": ["pressure tactics", "urgency", "deposit before viewing"],
                "platform": "dormspam",
                "outcome": "avoided",
            },
            {
                "description": "Photos looked like stock photos. Reverse image search showed same listing in 5 different cities.",
                "red_flags": ["stolen photos", "duplicate listing"],
                "platform": "craigslist",
                "outcome": "reported",
            },
        ]

        responses = []
        for i in range(count):
            template = random.choice(scam_templates)
            response = RawSurveyResponse(
                response_id=f"synth_{i:04d}",
                timestamp=datetime.now(),
                scam_description=template["description"],
                red_flags_noted=template["red_flags"],
                platform=template["platform"],
                outcome=template["outcome"],
            )
            responses.append(response)

        return responses


class DormspamAggregator:
    def __init__(self, config: Optional[DormspamConfig] = None):
        self.config = config or get_config().dormspam
        self.normalizer = TextNormalizer(
            use_stemming=self.config.use_stemming,
            remove_stopwords=self.config.remove_stopwords,
        )
        self.matcher = PatternMatcher()
        self.loader = SurveyDataLoader()

        self._responses: List[RawSurveyResponse] = []
        self._patterns: List[ExtractedPattern] = []
        self._clusters: List[PatternCluster] = []

    def load_responses(
        self,
        source: Optional[Path] = None,
        use_synthetic: bool = False,
        synthetic_count: int = 100,
    ) -> int:
        if use_synthetic:
            self._responses = self.loader.generate_synthetic_data(synthetic_count)
            logger.info(f"Generated {len(self._responses)} synthetic responses")
        elif source:
            if source.suffix == ".json":
                self._responses = self.loader.load_from_json(source)
            elif source.suffix == ".csv":
                self._responses = self.loader.load_from_csv(source)
            else:
                raise ValueError(f"Unsupported file format: {source.suffix}")
            logger.info(f"Loaded {len(self._responses)} responses from {source}")
        else:
            logger.warning("No data source specified")
            return 0

        return len(self._responses)

    def extract_patterns(self) -> List[ExtractedPattern]:
        if not self._responses:
            raise ValueError("No responses loaded. Call load_responses first.")

        pattern_counts: Dict[str, int] = Counter()
        pattern_contexts: Dict[str, List[str]] = defaultdict(list)
        pattern_sources: Dict[str, List[str]] = defaultdict(list)
        pattern_categories: Dict[str, ScamCategory] = {}
        pattern_severities: Dict[str, List[float]] = defaultdict(list)

        severity_map = {
            "avoided": 0.5,
            "reported": 0.7,
            "lost_money": 1.0,
            "unknown": 0.6,
        }

        for response in self._responses:
            normalized = self.normalizer.normalize(response.scam_description)

            ngrams = self.normalizer.extract_ngrams(normalized)

            for flag in response.red_flags_noted:
                normalized_flag = self.normalizer.normalize(flag)
                if normalized_flag:
                    ngrams.append(normalized_flag)

            matches = self.matcher.find_matches(response.scam_description)

            for category, pattern_text, matched in matches:
                pattern_counts[pattern_text] += 1
                pattern_contexts[pattern_text].append(matched)
                pattern_sources[pattern_text].append(response.response_id)
                pattern_categories[pattern_text] = category
                pattern_severities[pattern_text].append(
                    severity_map.get(response.outcome, 0.6)
                )

            for ngram in ngrams:
                if len(ngram) >= self.config.min_pattern_length:
                    pattern_counts[ngram] += 1
                    pattern_contexts[ngram].append(response.scam_description[:100])
                    pattern_sources[ngram].append(response.response_id)

        self._patterns = []
        for pattern_text, count in pattern_counts.most_common(self.config.max_patterns):
            if count >= self.config.min_pattern_frequency:
                category = pattern_categories.get(pattern_text)
                if not category:
                    category = self._infer_category(pattern_text)

                severities = pattern_severities.get(pattern_text, [0.6])
                mean_severity = sum(severities) / len(severities) if severities else 0.6

                pattern = ExtractedPattern(
                    pattern_id=hashlib.md5(pattern_text.encode()).hexdigest()[:8],
                    text=pattern_text,
                    regex=self._text_to_regex(pattern_text),
                    category=category,
                    frequency=count,
                    severity_score=mean_severity,
                    source_responses=pattern_sources[pattern_text][:10],
                    example_contexts=pattern_contexts[pattern_text][:5],
                )
                self._patterns.append(pattern)

        logger.info(f"Extracted {len(self._patterns)} patterns")
        return self._patterns

    def _infer_category(self, text: str) -> ScamCategory:
        text_lower = text.lower()

        if any(kw in text_lower for kw in ["wire", "transfer", "western", "moneygram"]):
            return ScamCategory.WIRE_TRANSFER
        elif any(kw in text_lower for kw in ["overseas", "abroad", "mission"]):
            return ScamCategory.OVERSEAS_LANDLORD
        elif any(kw in text_lower for kw in ["meet", "show", "viewing"]):
            return ScamCategory.NO_VIEWING
        elif any(kw in text_lower for kw in ["cheap", "price", "below"]):
            return ScamCategory.TOO_GOOD_PRICE
        elif any(kw in text_lower for kw in ["urgent", "fast", "today", "now"]):
            return ScamCategory.PRESSURE_TACTICS
        elif any(kw in text_lower for kw in ["deposit", "fee", "upfront"]):
            return ScamCategory.UPFRONT_FEES
        elif any(kw in text_lower for kw in ["ssn", "passport", "bank"]):
            return ScamCategory.IDENTITY_THEFT

        return ScamCategory.PRESSURE_TACTICS

    def _text_to_regex(self, text: str) -> str:
        escaped = re.escape(text)
        pattern = escaped.replace(r"\ ", r"\s+")
        return pattern

    def cluster_patterns(
        self, similarity_threshold: Optional[float] = None
    ) -> List[PatternCluster]:
        if not self._patterns:
            raise ValueError("No patterns extracted. Call extract_patterns first.")

        threshold = similarity_threshold or self.config.similarity_threshold

        clusters_by_category: Dict[ScamCategory, List[ExtractedPattern]] = defaultdict(
            list
        )

        for pattern in self._patterns:
            clusters_by_category[pattern.category].append(pattern)

        self._clusters = []
        for category, patterns in clusters_by_category.items():
            if len(patterns) >= self.config.cluster_min_size:
                representative = max(patterns, key=lambda p: p.frequency)

                cluster = PatternCluster(
                    cluster_id=f"cluster_{category.value}",
                    representative_pattern=representative.text,
                    patterns=patterns,
                    category=category,
                    combined_frequency=sum(p.frequency for p in patterns),
                    mean_severity=sum(p.severity_score for p in patterns)
                    / len(patterns),
                )
                self._clusters.append(cluster)

        logger.info(f"Created {len(self._clusters)} pattern clusters")
        return self._clusters

    def generate_scam_signals(self) -> List[ScamSignal]:
        signals = []

        for cluster in self._clusters:
            signal = ScamSignal(
                category=cluster.category,
                description=f"Pattern: {cluster.representative_pattern}",
                confidence=cluster.mean_severity,
                source="dormspam_aggregation",
                evidence=cluster.representative_pattern,
                weight=min(3.0, 1.0 + cluster.combined_frequency / 20),
            )
            signals.append(signal)

        logger.info(f"Generated {len(signals)} scam signals")
        return signals

    def export_patterns(self, output_path: Path) -> None:
        data = {
            "generated_at": datetime.now().isoformat(),
            "total_responses": len(self._responses),
            "total_patterns": len(self._patterns),
            "total_clusters": len(self._clusters),
            "patterns": [
                {
                    "id": p.pattern_id,
                    "text": p.text,
                    "regex": p.regex,
                    "category": p.category.value,
                    "frequency": p.frequency,
                    "severity": p.severity_score,
                    "weight": p.weight,
                    "examples": p.example_contexts[:3],
                }
                for p in self._patterns
            ],
            "clusters": [
                {
                    "id": c.cluster_id,
                    "category": c.category.value,
                    "representative": c.representative_pattern,
                    "pattern_count": len(c.patterns),
                    "combined_frequency": c.combined_frequency,
                    "mean_severity": c.mean_severity,
                }
                for c in self._clusters
            ],
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Exported patterns to {output_path}")

    def run_pipeline(
        self,
        source: Optional[Path] = None,
        use_synthetic: bool = True,
        output_path: Optional[Path] = None,
    ) -> List[ScamSignal]:
        logger.info("Starting dormspam aggregation pipeline")

        self.load_responses(source=source, use_synthetic=use_synthetic)

        self.extract_patterns()

        self.cluster_patterns()

        signals = self.generate_scam_signals()

        if output_path:
            self.export_patterns(output_path)

        logger.info("Aggregation pipeline complete")
        return signals

    @property
    def statistics(self) -> Dict[str, Any]:
        return {
            "total_responses": len(self._responses),
            "total_patterns": len(self._patterns),
            "total_clusters": len(self._clusters),
            "patterns_by_category": {
                cat.value: len([p for p in self._patterns if p.category == cat])
                for cat in ScamCategory
            },
            "top_patterns": [
                {"text": p.text, "frequency": p.frequency}
                for p in sorted(self._patterns, key=lambda x: -x.frequency)[:10]
            ],
        }
