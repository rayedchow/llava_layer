from __future__ import annotations
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Callable,
    Union,
    Iterator,
)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    SequentialLR,
)
from .types import (
    ListingLabel,
    LabeledSample,
    TrainingMetrics,
    DatasetSplit,
)
from .config import TrainingConfig, PathConfig, get_config
from .dataset_builder import ExtractedFeatures

logger = logging.getLogger(__name__)


class ScamDetectionDataset(Dataset):
    LABEL_TO_IDX = {
        "legitimate": 0,
        "safe": 0,
        "scam": 1,
        "fraud": 1,
        "sketchy": 2,
        "suspicious": 2,
        "unknown": 2,
    }

    def __init__(
        self,
        features: List[ExtractedFeatures],
        tokenizer: Any,
        max_length: int = 512,
    ):
        self.features = features
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        feature = self.features[idx]

        text = f"{feature.title} [SEP] {feature.text}"

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(feature.label, dtype=torch.long),
        }


class ScamClassificationHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_labels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0, :]
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class ScamDetectionModel(nn.Module):
    def __init__(
        self,
        base_model: Any,
        num_labels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.base_model = base_model
        self.classifier = ScamClassificationHead(
            hidden_size=base_model.config.hidden_size,
            num_labels=num_labels,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        hidden_states = outputs.last_hidden_state

        logits = self.classifier(hidden_states)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
            "hidden_states": hidden_states,
        }

    def predict(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            logits = outputs["logits"]
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
        return preds, probs


@dataclass
class TrainingState:
    epoch: int = 0
    global_step: int = 0
    best_val_loss: float = float("inf")
    best_val_accuracy: float = 0.0
    patience_counter: int = 0
    training_history: List[TrainingMetrics] = field(default_factory=list)


class EarlyStopping:
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.001,
        mode: str = "min",  # "min" for loss, "max" for accuracy
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = float("inf") if mode == "min" else float("-inf")

    def __call__(self, value: float) -> bool:
        if self.mode == "min":
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


class MetricsComputer:
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.label_names = ["safe", "scam", "sketchy"]

    def compute(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        loss: float,
    ) -> TrainingMetrics:
        preds = predictions.cpu().numpy()
        true = labels.cpu().numpy()

        accuracy = (preds == true).mean()

        class_metrics = {}
        for i, name in enumerate(self.label_names):
            tp = ((preds == i) & (true == i)).sum()
            fp = ((preds == i) & (true != i)).sum()
            fn = ((preds != i) & (true == i)).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            )

            class_metrics[name] = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }

        macro_precision = (
            sum(m["precision"] for m in class_metrics.values()) / self.num_classes
        )
        macro_recall = (
            sum(m["recall"] for m in class_metrics.values()) / self.num_classes
        )
        macro_f1 = sum(m["f1"] for m in class_metrics.values()) / self.num_classes

        confusion = [[0] * self.num_classes for _ in range(self.num_classes)]
        for p, t in zip(preds, true):
            confusion[t][p] += 1

        return TrainingMetrics(
            epoch=0,  # Set by caller
            train_loss=loss,
            val_loss=0.0,  # Set by caller if validation
            accuracy=float(accuracy),
            precision=float(macro_precision),
            recall=float(macro_recall),
            f1_score=float(macro_f1),
            auc_roc=0.0,  # TODO: Implement AUC-ROC
            class_metrics=class_metrics,
            confusion_matrix=confusion,
        )


class FineTuner:
    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        paths: Optional[PathConfig] = None,
    ):
        self.config = config or get_config().training
        self.paths = paths or get_config().paths

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model: Optional[ScamDetectionModel] = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None

        self.state = TrainingState()
        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience,
            min_delta=self.config.early_stopping_min_delta,
        )
        self.metrics_computer = MetricsComputer()

        self._set_seed(self.config.seed)

    def _set_seed(self, seed: int) -> None:
        import random
        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def initialize_model(self) -> None:
        logger.info(f"Initializing model: {self.config.base_model}")

        try:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)

            base_model = AutoModel.from_pretrained(
                self.config.base_model,
                hidden_dropout_prob=self.config.hidden_dropout_prob,
                attention_probs_dropout_prob=self.config.attention_probs_dropout_prob,
            )

            self.model = ScamDetectionModel(
                base_model=base_model,
                num_labels=self.config.num_labels,
                dropout=self.config.hidden_dropout_prob,
            )

            self.model.to(self.device)

            if self.config.gradient_checkpointing:
                self.model.base_model.gradient_checkpointing_enable()

            logger.info(f"Model loaded on device: {self.device}")

        except ImportError:
            logger.warning("Transformers not installed, using mock model")
            self._create_mock_model()

    def _create_mock_model(self) -> None:
        class MockTokenizer:
            def __call__(self, text, **kwargs):
                return {
                    "input_ids": torch.randint(0, 1000, (1, 128)),
                    "attention_mask": torch.ones(1, 128),
                }

        class MockBaseModel(nn.Module):
            class Config:
                hidden_size = 768

            config = Config()

            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(1000, 768)

            def __call__(self, input_ids, attention_mask, **kwargs):
                class Output:
                    last_hidden_state = self.embedding(input_ids)

                return Output()

            def gradient_checkpointing_enable(self):
                pass

        self.tokenizer = MockTokenizer()
        self.model = ScamDetectionModel(
            base_model=MockBaseModel(),
            num_labels=3,
            dropout=0.1,
        )
        self.model.to(self.device)

    def _create_optimizer_and_scheduler(self, num_training_steps: int) -> None:
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        num_warmup_steps = int(num_training_steps * self.config.warmup_ratio)

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=num_warmup_steps,
        )

        decay_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_training_steps - num_warmup_steps,
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[num_warmup_steps],
        )

    def train(
        self,
        train_features: List[ExtractedFeatures],
        val_features: List[ExtractedFeatures],
        output_dir: Optional[Path] = None,
    ) -> TrainingState:
        if self.model is None:
            self.initialize_model()

        output_dir = output_dir or self.paths.checkpoint_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        train_dataset = ScamDetectionDataset(
            train_features,
            self.tokenizer,
            self.config.max_seq_length,
        )
        val_dataset = ScamDetectionDataset(
            val_features,
            self.tokenizer,
            self.config.max_seq_length,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.dataloader_num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.dataloader_num_workers,
            pin_memory=True,
        )

        num_training_steps = (
            len(train_loader)
            // self.config.gradient_accumulation_steps
            * self.config.num_epochs
        )

        self._create_optimizer_and_scheduler(num_training_steps)

        class_weights = None
        if self.config.use_class_weights:
            class_weights = torch.tensor(
                [
                    self.config.safe_class_weight,
                    self.config.scam_class_weight,
                    self.config.sketchy_class_weight,
                ]
            ).to(self.device)

        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        logger.info(
            f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}"
        )

        for epoch in range(self.config.num_epochs):
            self.state.epoch = epoch

            train_metrics = self._train_epoch(train_loader, class_weights)

            val_metrics = self._validate(val_loader)

            train_metrics.epoch = epoch
            train_metrics.val_loss = val_metrics.val_loss
            self.state.training_history.append(train_metrics)

            logger.info(
                f"Epoch {epoch + 1}/{self.config.num_epochs} - "
                f"Train Loss: {train_metrics.train_loss:.4f}, "
                f"Val Loss: {val_metrics.val_loss:.4f}, "
                f"Val Accuracy: {val_metrics.accuracy:.4f}"
            )

            if val_metrics.val_loss < self.state.best_val_loss:
                self.state.best_val_loss = val_metrics.val_loss
                self.state.best_val_accuracy = val_metrics.accuracy
                self._save_checkpoint(output_dir, is_best=True)

            if (epoch + 1) % self.config.save_steps == 0:
                self._save_checkpoint(output_dir, is_best=False)

            if self.early_stopping(val_metrics.val_loss):
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break

        logger.info(
            f"Training complete. Best val loss: {self.state.best_val_loss:.4f}, "
            f"Best accuracy: {self.state.best_val_accuracy:.4f}"
        )

        return self.state

    def _train_epoch(
        self,
        train_loader: DataLoader,
        class_weights: Optional[torch.Tensor],
    ) -> TrainingMetrics:
        self.model.train()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = self.model(input_ids, attention_mask, labels)

            if class_weights is not None:
                loss = F.cross_entropy(outputs["logits"], labels, weight=class_weights)
            else:
                loss = outputs["loss"]

            loss = loss / self.config.gradient_accumulation_steps
            loss.backward()

            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )

                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.state.global_step += 1

            total_loss += loss.item() * self.config.gradient_accumulation_steps

            preds = torch.argmax(outputs["logits"], dim=-1)
            all_preds.append(preds)
            all_labels.append(labels)

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        avg_loss = total_loss / len(train_loader)

        return self.metrics_computer.compute(all_preds, all_labels, avg_loss)

    def _validate(self, val_loader: DataLoader) -> TrainingMetrics:
        self.model.eval()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(input_ids, attention_mask, labels)
                total_loss += outputs["loss"].item()

                preds = torch.argmax(outputs["logits"], dim=-1)
                all_preds.append(preds)
                all_labels.append(labels)

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        avg_loss = total_loss / len(val_loader)

        metrics = self.metrics_computer.compute(all_preds, all_labels, 0.0)
        metrics.val_loss = avg_loss

        return metrics

    def _save_checkpoint(self, output_dir: Path, is_best: bool) -> None:
        checkpoint = {
            "epoch": self.state.epoch,
            "global_step": self.state.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.state.best_val_loss,
            "config": {
                "base_model": self.config.base_model,
                "num_labels": self.config.num_labels,
            },
        }

        if is_best:
            path = output_dir / "best_model.pt"
        else:
            path = output_dir / f"checkpoint_epoch{self.state.epoch}.pt"

        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        logger.info(f"Loading checkpoint from {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if self.model is None:
            self.initialize_model()

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.state.epoch = checkpoint["epoch"]
        self.state.global_step = checkpoint["global_step"]
        self.state.best_val_loss = checkpoint["best_val_loss"]

        logger.info(f"Loaded checkpoint from epoch {self.state.epoch}")

    def export_for_production(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)

        model_path = output_dir / "model.pt"
        torch.save(self.model.state_dict(), model_path)

        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(output_dir)

        config_path = output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(
                {
                    "base_model": self.config.base_model,
                    "num_labels": self.config.num_labels,
                    "max_seq_length": self.config.max_seq_length,
                    "label_mapping": {
                        0: "safe",
                        1: "scam",
                        2: "sketchy",
                    },
                },
                f,
                indent=2,
            )

        logger.info(f"Exported model for production to {output_dir}")

    @property
    def training_summary(self) -> Dict[str, Any]:
        return {
            "epochs_completed": self.state.epoch + 1,
            "global_steps": self.state.global_step,
            "best_val_loss": self.state.best_val_loss,
            "best_val_accuracy": self.state.best_val_accuracy,
            "training_history": [
                {
                    "epoch": m.epoch,
                    "train_loss": m.train_loss,
                    "val_loss": m.val_loss,
                    "accuracy": m.accuracy,
                    "f1_score": m.f1_score,
                }
                for m in self.state.training_history
            ],
        }
