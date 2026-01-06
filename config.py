
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
def _get_env_int(key: str, default: int) -> int:
    
    val = os.environ.get(key)
    return int(val) if val else default
def _get_env_float(key: str, default: float) -> float:
    
    val = os.environ.get(key)
    return float(val) if val else default
def _get_env_bool(key: str, default: bool) -> bool:
    
    val = os.environ.get(key)
    if val is None:
        return default
    return val.lower() in ("true", "1", "yes")
def _get_env_str(key: str, default: str) -> str:
    
    return os.environ.get(key, default)
@dataclass
class PathConfig:
    
    
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    models_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "models")
    data_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data")
    cache_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / ".cache")
    
    llava_model_path: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "models" / "llava-v1.6-mistral-7b"
    )
    llava_tokenizer_path: Optional[Path] = None
    
    finetuned_model_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "models" / "scam_detector"
    )
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "models" / "checkpoints"
    )
    
    raw_data_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "data" / "raw"
    )
    processed_data_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "data" / "processed"
    )
    labeled_data_path: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "data" / "labeled_dataset.jsonl"
    )
    
    feedback_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "data" / "feedback"
    )
    active_learning_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "data" / "active_learning"
    )
    
    logs_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "logs"
    )
    metrics_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "metrics"
    )
    
    def __post_init__(self) -> None:
        
        for attr_name in dir(self):
            if attr_name.endswith("_dir"):
                path = getattr(self, attr_name)
                if isinstance(path, Path):
                    path.mkdir(parents=True, exist_ok=True)
    
    def get_latest_checkpoint(self) -> Optional[Path]:
        
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.pt"))
        if not checkpoints:
            return None
        return max(checkpoints, key=lambda p: p.stat().st_mtime)
@dataclass
class LLaVAConfig:
    
    
    model_name: str = "llava-v1.6-mistral-7b"
    vision_tower: str = "openai/clip-vit-large-patch14-336"
    
    max_new_tokens: int = 512
    temperature: float = 0.2  # Lower for more deterministic outputs
    top_p: float = 0.7
    top_k: int = 50
    num_beams: int = 1
    
    image_size: int = 336
    image_aspect_ratio: str = "pad"  # "pad" or "anyres"
    
    device: str = field(default_factory=lambda: _get_env_str("LLAVA_DEVICE", "cuda"))
    dtype: str = "float16"  # "float16", "bfloat16", "float32"
    load_in_8bit: bool = False
    load_in_4bit: bool = True  # Recommended for 7B model
    
    batch_size: int = 4
    max_concurrent_requests: int = 8
    
    system_prompt: str = 
    classification_prompt: str = 
    @classmethod
    def from_env(cls) -> "LLaVAConfig":
        
        return cls(
            max_new_tokens=_get_env_int("LLAVA_MAX_TOKENS", 512),
            temperature=_get_env_float("LLAVA_TEMPERATURE", 0.2),
            batch_size=_get_env_int("LLAVA_BATCH_SIZE", 4),
            load_in_4bit=_get_env_bool("LLAVA_4BIT", True),
        )
@dataclass
class TrainingConfig:
    
    
    base_model: str = "microsoft/deberta-v3-base"
    num_labels: int = 3  # safe, scam, sketchy
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    num_epochs: int = 10
    batch_size: int = 32
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    
    max_seq_length: int = 512
    
    train_split_ratio: float = 0.8
    val_split_ratio: float = 0.1
    test_split_ratio: float = 0.1
    stratify_by_label: bool = True
    
    use_class_weights: bool = True
    scam_class_weight: float = 2.0  # Upweight scams
    sketchy_class_weight: float = 1.5
    safe_class_weight: float = 1.0
    
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.001
    
    save_steps: int = 500
    save_total_limit: int = 3
    
    eval_steps: int = 100
    logging_steps: int = 50
    
    fp16: bool = True
    bf16: bool = False
    dataloader_num_workers: int = 4
    
    seed: int = 42
    
    gradient_checkpointing: bool = True
    
    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps
    
    @property
    def class_weights(self) -> Dict[int, float]:
        return {
            0: self.safe_class_weight,
            1: self.scam_class_weight,
            2: self.sketchy_class_weight,
        }
    
    @classmethod
    def for_active_learning(cls) -> "TrainingConfig":
        
        return cls(
            num_epochs=3,  # Fewer epochs for incremental updates
            learning_rate=1e-5,  # Lower LR for fine-tuning
            warmup_ratio=0.05,
            early_stopping_patience=2,
        )
@dataclass
class DetectionConfig:
    
    
    scam_threshold: float = 0.7
    sketchy_threshold: float = 0.4
    min_confidence_for_action: float = 0.8
    
    signal_weights: Dict[str, float] = field(default_factory=lambda: {
        "wire_transfer_request": 3.0,
        "overseas_landlord": 2.5,
        "deposit_before_viewing": 3.0,
        "no_property_photos": 1.5,
        "unrealistic_pricing": 2.0,
        "urgency_pressure": 1.8,
        "no_lease_offered": 1.5,
        "personal_info_request": 2.5,
    })
    
    use_text_model: bool = True
    use_image_model: bool = True
    use_rule_based: bool = True
    text_model_weight: float = 0.5
    image_model_weight: float = 0.3
    rule_based_weight: float = 0.2
    
    batch_size: int = 64
    max_queue_size: int = 1000
    timeout_seconds: float = 30.0
    
    enable_cache: bool = True
    cache_ttl_hours: int = 24
    cache_max_size: int = 10000
    
    log_all_predictions: bool = False
    log_low_confidence: bool = True
    low_confidence_threshold: float = 0.6
    
    @classmethod
    def strict(cls) -> "DetectionConfig":
        
        return cls(
            scam_threshold=0.5,
            sketchy_threshold=0.3,
            min_confidence_for_action=0.9,
        )
@dataclass
class ActiveLearningConfig:
    
    
    run_day: str = "sunday"  # Day of week for weekly job
    run_hour: int = 2  # Hour in UTC
    
    min_feedback_samples: int = 50  # Minimum feedback to trigger retraining
    max_samples_per_cycle: int = 1000
    
    uncertainty_sampling_ratio: float = 0.4
    diversity_sampling_ratio: float = 0.3
    random_sampling_ratio: float = 0.3
    
    min_user_trust_score: float = 0.5
    require_verified_feedback: bool = False
    
    retrain_threshold: float = 0.02  # Min accuracy improvement to deploy
    max_retraining_attempts: int = 3
    
    enable_automatic_rollback: bool = True
    performance_degradation_threshold: float = 0.05
    
    send_completion_notification: bool = True
    notification_email: Optional[str] = None
@dataclass
class DormspamConfig:
    
    
    dormspam_email_pattern: str = r".*@mit\.edu$"
    survey_responses_path: Optional[Path] = None
    
    min_pattern_frequency: int = 3  # Min occurrences to consider a pattern
    max_patterns: int = 100
    
    min_pattern_length: int = 5
    max_pattern_length: int = 100
    use_stemming: bool = True
    remove_stopwords: bool = True
    
    similarity_threshold: float = 0.8
    cluster_min_size: int = 2
@dataclass
class Config:
    
    
    paths: PathConfig = field(default_factory=PathConfig)
    llava: LLaVAConfig = field(default_factory=LLaVAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    active_learning: ActiveLearningConfig = field(default_factory=ActiveLearningConfig)
    dormspam: DormspamConfig = field(default_factory=DormspamConfig)
    
    environment: str = field(default_factory=lambda: _get_env_str("ENV", "development"))
    debug: bool = field(default_factory=lambda: _get_env_bool("DEBUG", False))
    
    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Config":
        
        config = cls()
        
        if config_path and config_path.exists():
            with open(config_path) as f:
                data = json.load(f)
                if "llava" in data:
                    for k, v in data["llava"].items():
                        if hasattr(config.llava, k):
                            setattr(config.llava, k, v)
        
        return config
    
    def save(self, config_path: Path) -> None:
        
        data = {
            "environment": self.environment,
            "debug": self.debug,
        }
        with open(config_path, "w") as f:
            json.dump(data, f, indent=2)
_config: Optional[Config] = None
def get_config() -> Config:
    
    global _config
    if _config is None:
        _config = Config()
    return _config
def set_config(config: Config) -> None:
    
    global _config
    _config = config
