"""
Sentiment Analysis Model Training
Fine-tunes transformer models on sentiment datasets
"""

import torch
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path
import json

from data_loader import SentimentDataLoader


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis"""

    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Tokenize
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class SentimentTrainer:
    """Train sentiment analysis models"""

    def __init__(self, model_name='distilbert-base-uncased', num_labels=2,
                 max_length=512, device=None):
        """
        Initialize trainer

        Args:
            model_name: Hugging Face model name
            num_labels: Number of sentiment classes
            max_length: Maximum sequence length
            device: torch device
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length

        # Set device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = device

        print(f"Using device: {self.device}")

        # Load tokenizer and model
        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.model.to(self.device)

        print(f"✓ Model loaded: {model_name}")
        print(f"  Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def create_data_loaders(self, train_df, val_df, batch_size=16):
        """Create PyTorch DataLoaders"""

        train_dataset = SentimentDataset(
            train_df['text'].values,
            train_df['label'].values,
            self.tokenizer,
            self.max_length
        )

        val_dataset = SentimentDataset(
            val_df['text'].values,
            val_df['label'].values,
            self.tokenizer,
            self.max_length
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 for compatibility
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader

    def train_epoch(self, train_loader, optimizer, scheduler):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        predictions = []
        true_labels = []

        progress_bar = tqdm(train_loader, desc='Training')

        for batch in progress_bar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            logits = outputs.logits

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            # Track metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / len(predictions) * len(batch["label"]):.4f}'
            })

        # Calculate metrics
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(true_labels, predictions)

        return avg_loss, accuracy

    def evaluate(self, val_loader):
        """Evaluate model"""
        self.model.eval()
        total_loss = 0
        predictions = []
        true_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Evaluating'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss
                logits = outputs.logits

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())

        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def train(self, train_df, val_df, epochs=3, batch_size=16,
              learning_rate=2e-5, save_path='./models'):
        """
        Train the model

        Args:
            train_df: Training dataframe
            val_df: Validation dataframe
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            save_path: Path to save model
        """
        save_path = Path(save_path)
        save_path.mkdir(exist_ok=True)

        # Create data loaders
        print("\nCreating data loaders...")
        train_loader, val_loader = self.create_data_loaders(
            train_df, val_df, batch_size
        )

        # Setup optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )

        # Training loop
        best_val_acc = 0
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': []
        }

        print(f"\nStarting training for {epochs} epochs...")
        print("=" * 60)

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 60)

            # Train
            train_loss, train_acc = self.train_epoch(
                train_loader, optimizer, scheduler
            )

            # Evaluate
            val_metrics = self.evaluate(val_loader)

            # Store history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            history['val_f1'].append(val_metrics['f1'])

            # Print metrics
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f} | Val Recall: {val_metrics['recall']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")

            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']

                # Save model and tokenizer
                self.model.save_pretrained(save_path / 'best_model')
                self.tokenizer.save_pretrained(save_path / 'best_model')

                # Save training info
                training_info = {
                    'model_name': self.model_name,
                    'num_labels': self.num_labels,
                    'max_length': self.max_length,
                    'best_val_accuracy': best_val_acc,
                    'epoch': epoch + 1,
                    'metrics': val_metrics
                }

                with open(save_path / 'best_model' / 'training_info.json', 'w') as f:
                    json.dump(training_info, f, indent=2)

                print(f"\n✓ Saved best model (accuracy: {best_val_acc:.4f})")

        print("\n" + "=" * 60)
        print(f"Training complete! Best validation accuracy: {best_val_acc:.4f}")
        print(f"Model saved to: {save_path / 'best_model'}")

        return history


def main():
    parser = argparse.ArgumentParser(description='Train sentiment analysis model')
    parser.add_argument('--dataset', type=str, default='imdb',
                        choices=['imdb', 'amazon', 'yelp'],
                        help='Dataset to use')
    parser.add_argument('--model', type=str, default='distilbert-base-uncased',
                        help='Pretrained model name')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--max_length', type=int, default=512,
                        help='Maximum sequence length')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum samples for quick testing')

    args = parser.parse_args()

    # Load data
    print("Loading dataset...")
    loader = SentimentDataLoader(dataset_name=args.dataset)

    try:
        loader.load_processed_data()
    except:
        loader.load_data(max_samples=args.max_samples)
        loader.save_processed_data()

    train_df, val_df, test_df = loader.prepare_for_training()

    # Determine number of labels
    num_labels = len(train_df['label'].unique())

    # Initialize trainer
    trainer = SentimentTrainer(
        model_name=args.model,
        num_labels=num_labels,
        max_length=args.max_length
    )

    # Train
    history = trainer.train(
        train_df,
        val_df,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )

    print("\n✓ Training complete!")
    print("\nNext steps:")
    print("  1. Test the model: python model.py --text 'Your test text'")
    print("  2. Run the API: python app.py")


if __name__ == "__main__":
    main()