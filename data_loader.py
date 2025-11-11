"""
Sentiment Analysis Dataset Loader
Handles downloading and preprocessing text datasets
"""

import pandas as pd
import numpy as np
from datasets import load_dataset
from pathlib import Path
from typing import Tuple, Dict
import pickle
from collections import Counter


class SentimentDataLoader:
    """Load and preprocess sentiment analysis datasets"""

    def __init__(self, data_dir='./data', dataset_name='imdb'):
        """
        Initialize data loader

        Args:
            data_dir: Directory to store data
            dataset_name: Dataset to load ('imdb', 'amazon', 'yelp')
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        self.dataset_name = dataset_name
        self.train_data = None
        self.test_data = None
        self.val_data = None

        # Label mappings
        self.label_map = {
            'imdb': {0: 'negative', 1: 'positive'},
            'amazon': {1: '1-star', 2: '2-star', 3: '3-star', 4: '4-star', 5: '5-star'},
            'yelp': {1: '1-star', 2: '2-star', 3: '3-star', 4: '4-star', 5: '5-star'}
        }

    def load_data(self, max_samples=None):
        """
        Load dataset from Hugging Face

        Args:
            max_samples: Maximum samples to load (None for all)
        """
        print(f"Loading {self.dataset_name} dataset...")

        try:
            if self.dataset_name == 'imdb':
                dataset = load_dataset('imdb')
                self.train_data = self._process_imdb(dataset['train'], max_samples)
                self.test_data = self._process_imdb(dataset['test'], max_samples)

            elif self.dataset_name == 'amazon':
                # Using Amazon Polarity dataset (binary)
                dataset = load_dataset('amazon_polarity')
                self.train_data = self._process_amazon(dataset['train'], max_samples)
                self.test_data = self._process_amazon(dataset['test'], max_samples)

            elif self.dataset_name == 'yelp':
                # Using Yelp review dataset
                dataset = load_dataset('yelp_review_full')
                self.train_data = self._process_yelp(dataset['train'], max_samples)
                self.test_data = self._process_yelp(dataset['test'], max_samples)

            else:
                raise ValueError(f"Unknown dataset: {self.dataset_name}")

            # Create validation split from training data
            self._create_validation_split()

            print(f"✓ Loaded {self.dataset_name} dataset")
            print(f"  Train: {len(self.train_data):,} samples")
            print(f"  Validation: {len(self.val_data):,} samples")
            print(f"  Test: {len(self.test_data):,} samples")

        except Exception as e:
            print(f"Error loading dataset: {e}")
            raise

    def _process_imdb(self, dataset, max_samples):
        """Process IMDb dataset"""
        df = pd.DataFrame({
            'text': dataset['text'],
            'label': dataset['label']
        })

        if max_samples:
            df = df.sample(n=min(max_samples, len(df)), random_state=42)

        return df

    def _process_amazon(self, dataset, max_samples):
        """Process Amazon Polarity dataset"""
        df = pd.DataFrame({
            'text': dataset['content'],
            'label': dataset['label']
        })

        if max_samples:
            df = df.sample(n=min(max_samples, len(df)), random_state=42)

        return df

    def _process_yelp(self, dataset, max_samples):
        """Process Yelp dataset"""
        df = pd.DataFrame({
            'text': dataset['text'],
            'label': dataset['label']
        })

        if max_samples:
            df = df.sample(n=min(max_samples, len(df)), random_state=42)

        return df

    def _create_validation_split(self, val_size=0.1):
        """Create validation split from training data"""
        n_val = int(len(self.train_data) * val_size)

        # Shuffle and split
        shuffled = self.train_data.sample(frac=1, random_state=42)
        self.val_data = shuffled[:n_val].reset_index(drop=True)
        self.train_data = shuffled[n_val:].reset_index(drop=True)

    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        if self.train_data is None:
            self.load_data()

        stats = {
            'dataset': self.dataset_name,
            'num_train': len(self.train_data),
            'num_val': len(self.val_data),
            'num_test': len(self.test_data),
            'num_classes': len(self.train_data['label'].unique()),
            'class_names': [self.label_map[self.dataset_name].get(i, str(i))
                            for i in sorted(self.train_data['label'].unique())],
            'train_distribution': dict(self.train_data['label'].value_counts().sort_index()),
            'test_distribution': dict(self.test_data['label'].value_counts().sort_index()),
            'avg_text_length': self.train_data['text'].str.len().mean(),
            'max_text_length': self.train_data['text'].str.len().max(),
            'min_text_length': self.train_data['text'].str.len().min()
        }

        return stats

    def print_statistics(self):
        """Print dataset statistics"""
        stats = self.get_statistics()

        print("\n" + "=" * 60)
        print(f"DATASET STATISTICS: {stats['dataset'].upper()}")
        print("=" * 60)
        print(f"Total Samples:")
        print(f"  Train:      {stats['num_train']:,}")
        print(f"  Validation: {stats['num_val']:,}")
        print(f"  Test:       {stats['num_test']:,}")
        print(f"\nNumber of Classes: {stats['num_classes']}")
        print(f"Class Names: {', '.join(stats['class_names'])}")

        print(f"\nTrain Label Distribution:")
        for label, count in stats['train_distribution'].items():
            label_name = self.label_map[self.dataset_name].get(label, str(label))
            percentage = (count / stats['num_train']) * 100
            print(f"  {label_name}: {count:,} ({percentage:.1f}%)")

        print(f"\nText Length Statistics:")
        print(f"  Average: {stats['avg_text_length']:.0f} characters")
        print(f"  Maximum: {stats['max_text_length']:,} characters")
        print(f"  Minimum: {stats['min_text_length']:,} characters")
        print("=" * 60)

    def get_sample_texts(self, n=5, split='train'):
        """Get sample texts for inspection"""
        if split == 'train':
            data = self.train_data
        elif split == 'val':
            data = self.val_data
        else:
            data = self.test_data

        samples = data.sample(n=n)
        return samples

    def print_samples(self, n=5, split='train'):
        """Print sample texts"""
        samples = self.get_sample_texts(n, split)

        print(f"\n{split.upper()} SAMPLES:")
        print("=" * 60)

        for idx, row in samples.iterrows():
            label_name = self.label_map[self.dataset_name].get(row['label'], str(row['label']))
            text = row['text'][:200] + '...' if len(row['text']) > 200 else row['text']

            print(f"\nLabel: {label_name}")
            print(f"Text: {text}")
            print("-" * 60)

    def save_processed_data(self, output_path='./data/processed'):
        """Save processed data for faster loading"""
        output_path = Path(output_path)
        output_path.mkdir(exist_ok=True)

        # Save as pickle for fast loading
        with open(output_path / 'train.pkl', 'wb') as f:
            pickle.dump(self.train_data, f)
        with open(output_path / 'val.pkl', 'wb') as f:
            pickle.dump(self.val_data, f)
        with open(output_path / 'test.pkl', 'wb') as f:
            pickle.dump(self.test_data, f)

        # Save metadata
        metadata = {
            'dataset': self.dataset_name,
            'label_map': self.label_map[self.dataset_name],
            'statistics': self.get_statistics()
        }
        with open(output_path / 'metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)

        print(f"✓ Saved processed data to {output_path}")

    def load_processed_data(self, input_path='./data/processed'):
        """Load pre-processed data"""
        input_path = Path(input_path)

        if not (input_path / 'train.pkl').exists():
            print("Processed data not found. Loading from source...")
            self.load_data()
            return

        print("Loading processed data...")

        with open(input_path / 'train.pkl', 'rb') as f:
            self.train_data = pickle.load(f)
        with open(input_path / 'val.pkl', 'rb') as f:
            self.val_data = pickle.load(f)
        with open(input_path / 'test.pkl', 'rb') as f:
            self.test_data = pickle.load(f)

        print("✓ Loaded processed data")

    def prepare_for_training(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Prepare data for model training"""
        if self.train_data is None:
            self.load_data()

        return self.train_data, self.val_data, self.test_data

    def get_label_names(self):
        """Get human-readable label names"""
        if self.train_data is None:
            self.load_data()

        unique_labels = sorted(self.train_data['label'].unique())
        return [self.label_map[self.dataset_name].get(i, str(i)) for i in unique_labels]


# Example usage and testing
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Load sentiment analysis dataset')
    parser.add_argument('--dataset', type=str, default='imdb',
                        choices=['imdb', 'amazon', 'yelp'],
                        help='Dataset to load')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum samples to load (for testing)')

    args = parser.parse_args()

    # Initialize loader
    loader = SentimentDataLoader(dataset_name=args.dataset)

    # Load data
    loader.load_data(max_samples=args.max_samples)

    # Print statistics
    loader.print_statistics()

    # Show samples
    loader.print_samples(n=3, split='train')

    # Save processed data
    loader.save_processed_data()

    print("\n✓ Data preparation complete!")
    print(f"\nNext steps:")
    print(f"  1. Review the samples above")
    print(f"  2. Run: python train.py --dataset {args.dataset}")