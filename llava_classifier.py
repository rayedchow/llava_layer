from __future__ import annotations
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
    Iterator,
    Callable,
)
from queue import Queue
import threading
import torch
from PIL import Image
from .types import (
    ListingData,
    ListingLabel,
    ClassificationResult,
    ScamCategory,
    ScamSignal,
    ScamSignalCollection,
    ConfidenceLevel,
    LabeledSample,
)
from .config import LLaVAConfig, get_config, PathConfig

logger = logging.getLogger(__name__)


class LLaVAModelLoader:
    def __init__(self, config: LLaVAConfig, paths: PathConfig):
        self.config = config
        self.paths = paths
        self._model = None
        self._tokenizer = None
        self._image_processor = None
        self._device = None

    def load(self) -> Tuple[Any, Any, Any]:
        logger.info(f"Loading LLaVA model from {self.paths.llava_model_path}")

        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                BitsAndBytesConfig,
            )
            from llava.model import LlavaLlamaForCausalLM
            from llava.mm_utils import (
                get_model_name_from_path,
                process_images,
                tokenizer_image_token,
            )

            model_path = str(self.paths.llava_model_path)
            model_name = get_model_name_from_path(model_path)

            if self.config.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            elif self.config.load_in_8bit:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            else:
                quantization_config = None

            self._tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                use_fast=False,
            )

            self._model = LlavaLlamaForCausalLM.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                torch_dtype=getattr(torch, self.config.dtype),
                device_map="auto",
                low_cpu_mem_usage=True,
            )

            vision_tower = self._model.get_vision_tower()
            if not vision_tower.is_loaded:
                vision_tower.load_model()
            self._image_processor = vision_tower.image_processor

            self._device = self._model.device
            logger.info(f"Model loaded on device: {self._device}")

            return self._model, self._tokenizer, self._image_processor

        except ImportError as e:
            logger.warning(f"LLaVA not installed, using mock model: {e}")
            return self._create_mock_model()

    def _create_mock_model(self) -> Tuple[Any, Any, Any]:
        class MockModel:
            device = torch.device("cpu")

            def generate(self, **kwargs):
                mock_response = json.dumps(
                    {
                        "classification": "SKETCHY",
                        "confidence": 0.75,
                        "signals": [
                            {
                                "category": "pressure_tactics",
                                "description": "Urgency language detected",
                                "evidence": "must decide today",
                            }
                        ],
                        "reasoning": "Mock classification for testing",
                    }
                )
                return torch.tensor([[ord(c) for c in mock_response]])

        class MockTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": torch.tensor([[1, 2, 3]])}

            def decode(self, ids, **kwargs):
                return json.dumps(
                    {
                        "classification": "SKETCHY",
                        "confidence": 0.75,
                        "signals": [],
                        "reasoning": "Mock",
                    }
                )

            def batch_decode(self, ids, **kwargs):
                return [self.decode(i) for i in ids]

        class MockImageProcessor:
            def __call__(self, images, **kwargs):
                return {"pixel_values": torch.zeros(1, 3, 336, 336)}

        logger.warning("Using mock LLaVA model - classifications will be simulated")
        return MockModel(), MockTokenizer(), MockImageProcessor()


class PromptBuilder:
    def __init__(self, config: LLaVAConfig):
        self.config = config

    def build_classification_prompt(
        self,
        listing: ListingData,
        include_images: bool = True,
    ) -> str:
        price_str = f"${listing.price:,.0f}/month" if listing.price else "Not specified"

        prompt = self.config.classification_prompt.format(
            title=listing.title or "No title",
            price=price_str,
            location=listing.location or "Not specified",
            description=listing.description[:1000]
            if listing.description
            else "No description",
            contact_method=listing.contact_method or "Not specified",
        )

        if include_images and listing.images:
            prompt += f"\n\n[{len(listing.images)} image(s) attached for analysis]"

        return prompt

    def build_detailed_analysis_prompt(self, listing: ListingData) -> str:
        return f

    def build_comparison_prompt(
        self, listing: ListingData, similar_scams: List[str]
    ) -> str:
        scam_patterns = "\n".join(f"- {s}" for s in similar_scams[:5])

        return f


class ResponseParser:
    LABEL_MAPPING = {
        "safe": ListingLabel.LEGITIMATE,
        "legitimate": ListingLabel.LEGITIMATE,
        "legit": ListingLabel.LEGITIMATE,
        "scam": ListingLabel.SCAM,
        "fraud": ListingLabel.SCAM,
        "fraudulent": ListingLabel.SCAM,
        "sketchy": ListingLabel.SKETCHY,
        "suspicious": ListingLabel.SKETCHY,
        "uncertain": ListingLabel.SKETCHY,
        "unknown": ListingLabel.UNKNOWN,
    }

    CATEGORY_MAPPING = {
        "wire_transfer": ScamCategory.WIRE_TRANSFER,
        "wire_transfer_request": ScamCategory.WIRE_TRANSFER,
        "overseas_landlord": ScamCategory.OVERSEAS_LANDLORD,
        "overseas": ScamCategory.OVERSEAS_LANDLORD,
        "no_viewing": ScamCategory.NO_VIEWING,
        "no_in_person_viewing": ScamCategory.NO_VIEWING,
        "unrealistic_pricing": ScamCategory.TOO_GOOD_PRICE,
        "too_cheap": ScamCategory.TOO_GOOD_PRICE,
        "pressure_tactics": ScamCategory.PRESSURE_TACTICS,
        "urgency": ScamCategory.PRESSURE_TACTICS,
        "upfront_fees": ScamCategory.UPFRONT_FEES,
        "deposit_before_viewing": ScamCategory.DEPOSIT_SCAM,
        "identity_theft": ScamCategory.IDENTITY_THEFT,
        "personal_info_request": ScamCategory.IDENTITY_THEFT,
        "missing_photos": ScamCategory.MISSING_PHOTOS,
        "no_photos": ScamCategory.MISSING_PHOTOS,
    }

    def parse_response(
        self, response_text: str, listing_id: str
    ) -> ClassificationResult:
        json_data = self._extract_json(response_text)

        if json_data:
            return self._parse_json_response(json_data, listing_id)
        else:
            return self._parse_text_response(response_text, listing_id)

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        json_patterns = [
            r"\{[\s\S]*\}",  # Match anything between braces
            r"```json\s*([\s\S]*?)\s*```",  # Markdown code block
            r"```\s*([\s\S]*?)\s*```",  # Generic code block
        ]

        for pattern in json_patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    json_str = match.group(1) if "```" in pattern else match.group(0)
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    continue

        return None

    def _parse_json_response(
        self, data: Dict[str, Any], listing_id: str
    ) -> ClassificationResult:
        raw_label = data.get("classification", "unknown").lower()
        label = self.LABEL_MAPPING.get(raw_label, ListingLabel.UNKNOWN)

        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        signals = ScamSignalCollection()
        for signal_data in data.get("signals", []):
            category_str = signal_data.get("category", "pressure_tactics")
            category = self.CATEGORY_MAPPING.get(
                category_str.lower(), ScamCategory.PRESSURE_TACTICS
            )

            signal = ScamSignal(
                category=category,
                description=signal_data.get("description", ""),
                confidence=float(signal_data.get("severity", 0.5)),
                source="llava",
                evidence=signal_data.get("evidence", ""),
                weight=1.0,
            )
            signals.add(signal)

        scam_prob = (
            confidence
            if label == ListingLabel.SCAM
            else (
                confidence * 0.6 if label == ListingLabel.SKETCHY else 1.0 - confidence
            )
        )

        return ClassificationResult(
            listing_id=listing_id,
            label=label,
            confidence=confidence,
            confidence_level=ConfidenceLevel.from_score(confidence),
            scam_probability=scam_prob,
            signals=signals,
            model_version="llava-v1.6-mistral-7b",
            inference_time_ms=0,  # Will be set by caller
            top_signals=signals.signals[:3],
            explanation=data.get("reasoning", ""),
        )

    def _parse_text_response(self, text: str, listing_id: str) -> ClassificationResult:
        text_lower = text.lower()

        if any(kw in text_lower for kw in ["scam", "fraud", "fake", "avoid"]):
            label = ListingLabel.SCAM
            confidence = 0.7
        elif any(
            kw in text_lower for kw in ["suspicious", "sketchy", "careful", "caution"]
        ):
            label = ListingLabel.SKETCHY
            confidence = 0.6
        elif any(kw in text_lower for kw in ["safe", "legitimate", "appears valid"]):
            label = ListingLabel.LEGITIMATE
            confidence = 0.7
        else:
            label = ListingLabel.UNKNOWN
            confidence = 0.3

        return ClassificationResult(
            listing_id=listing_id,
            label=label,
            confidence=confidence,
            confidence_level=ConfidenceLevel.from_score(confidence),
            scam_probability=confidence
            if label == ListingLabel.SCAM
            else 1 - confidence,
            signals=ScamSignalCollection(),
            model_version="llava-v1.6-mistral-7b",
            inference_time_ms=0,
            explanation=text[:200],
        )


class LLaVAClassifier:
    def __init__(
        self,
        config: Optional[LLaVAConfig] = None,
        paths: Optional[PathConfig] = None,
    ):
        self.config = config or get_config().llava
        self.paths = paths or get_config().paths

        self.prompt_builder = PromptBuilder(self.config)
        self.response_parser = ResponseParser()

        self._model = None
        self._tokenizer = None
        self._image_processor = None
        self._model_loaded = False

        self._lock = threading.Lock()

        self._inference_count = 0
        self._total_inference_time = 0.0

    def _ensure_model_loaded(self) -> None:
        if not self._model_loaded:
            with self._lock:
                if not self._model_loaded:
                    loader = LLaVAModelLoader(self.config, self.paths)
                    self._model, self._tokenizer, self._image_processor = loader.load()
                    self._model_loaded = True

    def classify(
        self,
        listing: ListingData,
        include_images: bool = True,
    ) -> ClassificationResult:
        self._ensure_model_loaded()

        start_time = time.time()

        try:
            prompt = self.prompt_builder.build_classification_prompt(
                listing,
                include_images=include_images,
            )

            inputs = self._prepare_inputs(listing, prompt, include_images)

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    num_beams=self.config.num_beams,
                    do_sample=self.config.temperature > 0,
                )

            response_text = self._tokenizer.decode(
                output_ids[0], skip_special_tokens=True
            )

            result = self.response_parser.parse_response(response_text, listing.id)

            inference_time = (time.time() - start_time) * 1000
            result.inference_time_ms = inference_time

            self._inference_count += 1
            self._total_inference_time += inference_time

            logger.debug(
                f"Classified listing {listing.id}: {result.label.value} "
                f"(confidence: {result.confidence:.2f}, time: {inference_time:.1f}ms)"
            )

            return result

        except Exception as e:
            logger.error(f"Classification failed for listing {listing.id}: {e}")
            return ClassificationResult(
                listing_id=listing.id,
                label=ListingLabel.UNKNOWN,
                confidence=0.0,
                confidence_level=ConfidenceLevel.VERY_LOW,
                scam_probability=0.5,
                signals=ScamSignalCollection(),
                model_version="llava-v1.6-mistral-7b",
                inference_time_ms=(time.time() - start_time) * 1000,
                explanation=f"Classification error: {str(e)}",
            )

    def _prepare_inputs(
        self,
        listing: ListingData,
        prompt: str,
        include_images: bool,
    ) -> Dict[str, torch.Tensor]:
        input_ids = self._tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).input_ids.to(self._model.device)

        inputs = {"input_ids": input_ids}

        if include_images and listing.images:
            images = self._load_images(listing.images[:4])  # Max 4 images
            if images:
                image_tensors = self._image_processor(
                    images,
                    return_tensors="pt",
                )["pixel_values"].to(self._model.device)
                inputs["images"] = image_tensors

        return inputs

    def _load_images(self, image_refs: List) -> List[Image.Image]:
        images = []

        for img_ref in image_refs:
            try:
                if hasattr(img_ref, "local_path") and img_ref.local_path:
                    img = Image.open(img_ref.local_path).convert("RGB")
                elif hasattr(img_ref, "url") and img_ref.url:
                    import requests
                    from io import BytesIO

                    response = requests.get(img_ref.url, timeout=10)
                    img = Image.open(BytesIO(response.content)).convert("RGB")
                else:
                    continue

                if max(img.size) > self.config.image_size:
                    img.thumbnail(
                        (self.config.image_size, self.config.image_size),
                        Image.Resampling.LANCZOS,
                    )

                images.append(img)

            except Exception as e:
                logger.warning(f"Failed to load image: {e}")
                continue

        return images

    def classify_batch(
        self,
        listings: List[ListingData],
        include_images: bool = True,
        max_workers: int = 4,
    ) -> List[ClassificationResult]:
        results = []

        if torch.cuda.is_available():
            for listing in listings:
                result = self.classify(listing, include_images)
                results.append(result)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(self.classify, listing, include_images): i
                    for i, listing in enumerate(listings)
                }

                results = [None] * len(listings)

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        logger.error(f"Batch classification error: {e}")
                        results[idx] = ClassificationResult(
                            listing_id=listings[idx].id,
                            label=ListingLabel.UNKNOWN,
                            confidence=0.0,
                            confidence_level=ConfidenceLevel.VERY_LOW,
                            scam_probability=0.5,
                            signals=ScamSignalCollection(),
                            model_version="llava-v1.6-mistral-7b",
                            inference_time_ms=0,
                        )

        return results

    def bootstrap_dataset(
        self,
        listings: List[ListingData],
        min_confidence: float = 0.6,
        include_images: bool = True,
    ) -> List[LabeledSample]:
        logger.info(f"Bootstrapping dataset with {len(listings)} listings")

        samples = []
        results = self.classify_batch(listings, include_images)

        for listing, result in zip(listings, results):
            if (
                result.confidence >= min_confidence
                and result.label != ListingLabel.UNKNOWN
            ):
                sample = LabeledSample(
                    listing=listing,
                    label=result.label,
                    label_source="llava",
                    labeler_confidence=result.confidence,
                    scam_categories=[s.category for s in result.signals.signals],
                )
                samples.append(sample)
            else:
                logger.debug(
                    f"Excluding listing {listing.id}: "
                    f"confidence {result.confidence:.2f} < {min_confidence}"
                )

        logger.info(
            f"Bootstrapped {len(samples)} samples "
            f"({len(samples) / len(listings) * 100:.1f}% of input)"
        )

        return samples

    @property
    def statistics(self) -> Dict[str, Any]:
        avg_time = (
            self._total_inference_time / self._inference_count
            if self._inference_count > 0
            else 0
        )
        return {
            "model_loaded": self._model_loaded,
            "inference_count": self._inference_count,
            "total_inference_time_ms": self._total_inference_time,
            "average_inference_time_ms": avg_time,
            "model_version": self.config.model_name,
        }
