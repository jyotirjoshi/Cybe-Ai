"""
AI Model Training Infrastructure
Supports continuous training, retraining, and model versioning for all AI engines.
"""
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from typing import Dict, List, Any, Optional
import numpy as np
from datetime import datetime
import shutil


class ModelTrainer:
    """
    Centralized training infrastructure for all AI models.
    
    Features:
    - Dataset ingestion and validation
    - Training orchestration
    - Hyperparameter optimization
    - Model evaluation
    - Version management
    - Distributed training support
    """
    
    def __init__(self, model_dir: str = "./models", dataset_dir: str = "./datasets"):
        self.model_dir = model_dir
        self.dataset_dir = dataset_dir
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(dataset_dir, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training device: {self.device}")
    
    def train_fake_news_classifier(
        self,
        train_data: List[Dict[str, Any]],
        val_data: List[Dict[str, Any]],
        model_name: str = "distilbert-base-uncased",
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5
    ) -> Dict[str, Any]:
        """
        Train fake news detection classifier.
        
        Args:
            train_data: List of {"text": str, "label": int} dicts
            val_data: Validation data
            model_name: Base model to fine-tune
            epochs: Training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            
        Returns:
            Training metrics and model path
        """
        
        print(f"Training fake news classifier on {len(train_data)} samples...")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=6  # Authentic, Misleading, Manipulated, Fake, Propaganda, AI-generated
        )
        
        # Prepare datasets
        train_dataset = TextClassificationDataset(train_data, tokenizer)
        val_dataset = TextClassificationDataset(val_data, tokenizer)
        
        # Training arguments
        output_dir = os.path.join(self.model_dir, f"fake_news_classifier_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            logging_dir=os.path.join(output_dir, "logs"),
            logging_steps=10,
            save_total_limit=3,
            fp16=torch.cuda.is_available(),
        )
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self._compute_classification_metrics,
        )
        
        # Train
        train_result = trainer.train()
        
        # Evaluate
        eval_result = trainer.evaluate()
        
        # Save model
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        # Save metadata
        metadata = {
            "model_type": "fake_news_classifier",
            "base_model": model_name,
            "train_samples": len(train_data),
            "val_samples": len(val_data),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "train_loss": train_result.training_loss,
            "eval_metrics": eval_result,
            "timestamp": datetime.now().isoformat(),
            "device": str(self.device)
        }
        
        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model saved to: {output_dir}")
        print(f"Evaluation metrics: {eval_result}")
        
        return {
            "model_path": output_dir,
            "metrics": eval_result,
            "metadata": metadata
        }
    
    def train_deepfake_detector(
        self,
        train_data: List[Dict[str, Any]],
        val_data: List[Dict[str, Any]],
        epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 1e-4
    ) -> Dict[str, Any]:
        """
        Train deepfake detection model.
        
        Args:
            train_data: List of {"video_path": str, "label": int} dicts
            val_data: Validation data
            
        Returns:
            Training metrics and model path
        """
        
        print(f"Training deepfake detector on {len(train_data)} samples...")
        
        # Create simple CNN for deepfake detection
        model = DeepfakeCNN().to(self.device)
        
        # Prepare datasets
        train_dataset = VideoFrameDataset(train_data)
        val_dataset = VideoFrameDataset(val_data)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training setup
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        
        output_dir = os.path.join(self.model_dir, f"deepfake_detector_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(output_dir, exist_ok=True)
        
        # Training loop
        best_val_acc = 0.0
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        
        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0
            
            for batch_idx, (frames, labels) in enumerate(train_loader):
                frames = frames.to(self.device)
                labels = labels.to(self.device).float()
                
                optimizer.zero_grad()
                outputs = model(frames).squeeze()
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
                if batch_idx % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
            
            train_loss /= len(train_loader)
            
            # Validate
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for frames, labels in val_loader:
                    frames = frames.to(self.device)
                    labels = labels.to(self.device).float()
                    
                    outputs = model(frames).squeeze()
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    predictions = (torch.sigmoid(outputs) > 0.5).float()
                    correct += (predictions == labels).sum().item()
                    total += labels.size(0)
            
            val_loss /= len(val_loader)
            val_acc = correct / total
            
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
        
        # Save final model
        torch.save(model.state_dict(), os.path.join(output_dir, "final_model.pth"))
        
        # Save metadata
        metadata = {
            "model_type": "deepfake_detector",
            "train_samples": len(train_data),
            "val_samples": len(val_data),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "best_val_acc": best_val_acc,
            "history": history,
            "timestamp": datetime.now().isoformat(),
            "device": str(self.device)
        }
        
        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model saved to: {output_dir}")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        
        return {
            "model_path": output_dir,
            "best_val_acc": best_val_acc,
            "history": history,
            "metadata": metadata
        }
    
    def _compute_classification_metrics(self, eval_pred):
        """Compute classification metrics for Hugging Face Trainer."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = (predictions == labels).mean()
        
        return {"accuracy": accuracy}
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List all trained models with metadata."""
        models = []
        
        for model_name in os.listdir(self.model_dir):
            model_path = os.path.join(self.model_dir, model_name)
            metadata_path = os.path.join(model_path, "metadata.json")
            
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
                    metadata["model_name"] = model_name
                    metadata["model_path"] = model_path
                    models.append(metadata)
        
        return sorted(models, key=lambda x: x.get("timestamp", ""), reverse=True)
    
    def load_model(self, model_path: str):
        """Load a trained model."""
        metadata_path = os.path.join(model_path, "metadata.json")
        
        if not os.path.exists(metadata_path):
            raise ValueError(f"Model metadata not found: {metadata_path}")
        
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        model_type = metadata.get("model_type")
        
        if model_type == "fake_news_classifier":
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            return model, tokenizer, metadata
        elif model_type == "deepfake_detector":
            model = DeepfakeCNN()
            model.load_state_dict(torch.load(os.path.join(model_path, "best_model.pth")))
            return model, None, metadata
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class TextClassificationDataset(Dataset):
    """Dataset for text classification tasks."""
    
    def __init__(self, data: List[Dict[str, Any]], tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        label = item["label"]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


class VideoFrameDataset(Dataset):
    """Dataset for video frame classification."""
    
    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        # Placeholder: Load and preprocess video frame
        # In production, extract frames from video_path
        frame = torch.randn(3, 224, 224)  # Dummy frame
        label = item["label"]
        
        return frame, label


class DeepfakeCNN(nn.Module):
    """Simple CNN for deepfake detection."""
    
    def __init__(self):
        super(DeepfakeCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
