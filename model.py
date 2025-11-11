"""
Sentiment Analysis Inference Module
Handles model loading and prediction
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
from pathlib import Path
from typing import Dict, List
import numpy as np


class SentimentAnalyzer:
    """Sentiment analysis inference class"""

    def __init__(self, model_path='./models/best_model', device=None):
        """
        Initialize analyzer

        Args:
            model_path: Path to saved model
            device: torch device (auto-detected if None)
        """
        self.model_path = Path(model_path)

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

        # Load model and tokenizer
        self.load_model()

    def load_model(self):
        """Load the trained model and tokenizer"""
        print(f"Loading model from {self.model_path}...")

        try:
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path
            )
            self.model.to(self.device)
            self.model.eval()

            # Load training info
            info_path = self.model_path / 'training_info.json'
            if info_path.exists():
                with open(info_path, 'r') as f:
                    self.training_info = json.load(f)
                self.label_names = self._get_label_names()
            else:
                self.training_info = {}
                self.label_names = None

            print(f"✓ Model loaded successfully")
            print(f"  Device: {self.device}")
            print(f"  Number of labels: {self.model.config.num_labels}")

        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def _get_label_names(self):
        """Get human-readable label names"""
        num_labels = self.model.config.num_labels

        # Default label names based on number of classes
        if num_labels == 2:
            return ['negative', 'positive']
        elif num_labels == 3:
            return ['negative', 'neutral', 'positive']
        elif num_labels == 5:
            return ['1-star', '2-star', '3-star', '4-star', '5-star']
        else:
            return [f'class_{i}' for i in range(num_labels)]

    def predict(self, text: str, return_probs: bool = True) -> Dict:
        """
        Predict sentiment for a single text

        Args:
            text: Input text
            return_probs: Return probabilities for all classes

        Returns:
            Dictionary with prediction results
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=1)

        # Get prediction
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_class].item()

        # Format result
        result = {
            'text': text,
            'label': predicted_class,
            'label_name': self.label_names[predicted_class] if self.label_names else str(predicted_class),
            'confidence': float(confidence)
        }

        # Add probabilities if requested
        if return_probs:
            result['probabilities'] = {
                self.label_names[i] if self.label_names else f'class_{i}': float(probs[0][i])
                for i in range(len(probs[0]))
            }

        return result

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        """
        Predict sentiment for multiple texts

        Args:
            texts: List of input texts
            batch_size: Batch size for processing

        Returns:
            List of prediction dictionaries
        """
        results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                add_special_tokens=True,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )

            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.nn.functional.softmax(logits, dim=1)

            # Process results
            predicted_classes = torch.argmax(probs, dim=1)

            for j, text in enumerate(batch_texts):
                predicted_class = predicted_classes[j].item()
                confidence = probs[j][predicted_class].item()

                result = {
                    'text': text,
                    'label': predicted_class,
                    'label_name': self.label_names[predicted_class] if self.label_names else str(predicted_class),
                    'confidence': float(confidence),
                    'probabilities': {
                        self.label_names[k] if self.label_names else f'class_{k}': float(probs[j][k])
                        for k in range(len(probs[j]))
                    }
                }
                results.append(result)

        return results

    def analyze_sentiment_distribution(self, texts: List[str]) -> Dict:
        """
        Analyze sentiment distribution across multiple texts

        Args:
            texts: List of texts to analyze

        Returns:
            Distribution statistics
        """
        predictions = self.predict_batch(texts)

        # Count labels
        label_counts = {}
        confidences = []

        for pred in predictions:
            label = pred['label_name']
            label_counts[label] = label_counts.get(label, 0) + 1
            confidences.append(pred['confidence'])

        # Calculate statistics
        total = len(predictions)
        distribution = {
            label: {
                'count': count,
                'percentage': (count / total) * 100
            }
            for label, count in label_counts.items()
        }

        return {
            'total_texts': total,
            'distribution': distribution,
            'avg_confidence': float(np.mean(confidences)),
            'min_confidence': float(np.min(confidences)),
            'max_confidence': float(np.max(confidences))
        }


# Example usage and CLI
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Sentiment analysis inference')
    parser.add_argument('--text', type=str, help='Text to analyze')
    parser.add_argument('--file', type=str, help='File with texts (one per line)')
    parser.add_argument('--model_path', type=str, default='./models/best_model',
                        help='Path to model')

    args = parser.parse_args()

    # Initialize analyzer
    analyzer = SentimentAnalyzer(model_path=args.model_path)

    if args.text:
        # Single text prediction
        print("\n" + "=" * 60)
        print("SENTIMENT ANALYSIS")
        print("=" * 60)
        print(f"Text: {args.text}\n")

        result = analyzer.predict(args.text)

        print(f"Sentiment: {result['label_name'].upper()}")
        print(f"Confidence: {result['confidence']:.2%}\n")

        print("Probabilities:")
        for label, prob in result['probabilities'].items():
            print(f"  {label}: {prob:.2%}")
        print("=" * 60)

    elif args.file:
        # Batch prediction from file
        print(f"\nReading texts from {args.file}...")
        with open(args.file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]

        print(f"Analyzing {len(texts)} texts...\n")

        # Predict
        results = analyzer.predict_batch(texts)

        # Show results
        print("=" * 60)
        print("RESULTS")
        print("=" * 60)
        for i, result in enumerate(results[:10], 1):  # Show first 10
            text_preview = result['text'][:50] + '...' if len(result['text']) > 50 else result['text']
            print(f"{i}. {result['label_name'].upper()} ({result['confidence']:.2%})")
            print(f"   {text_preview}\n")

        if len(results) > 10:
            print(f"... and {len(results) - 10} more")

        # Show distribution
        dist = analyzer.analyze_sentiment_distribution(texts)
        print("\n" + "=" * 60)
        print("DISTRIBUTION")
        print("=" * 60)
        for label, stats in dist['distribution'].items():
            print(f"{label}: {stats['count']} ({stats['percentage']:.1f}%)")
        print(f"\nAverage confidence: {dist['avg_confidence']:.2%}")
        print("=" * 60)

    else:
        # Interactive mode
        print("\n" + "=" * 60)
        print("INTERACTIVE SENTIMENT ANALYSIS")
        print("=" * 60)
        print("Enter text to analyze (or 'quit' to exit)\n")

        while True:
            text = input("Text: ").strip()

            if text.lower() in ['quit', 'exit', 'q']:
                break

            if not text:
                continue

            result = analyzer.predict(text)
            print(f"\nSentiment: {result['label_name'].upper()} ({result['confidence']:.2%})\n")

        print("\nGoodbye!")