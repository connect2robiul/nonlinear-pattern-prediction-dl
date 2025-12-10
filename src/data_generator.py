"""
Non-linear dataset generation module for pattern prediction.

This module provides utilities for generating synthetic non-linear datasets
with various mathematical patterns suitable for deep learning experiments.

Pattern Equations Supported:
    1. Polynomial: y = a*x^3 + b*x^2 + c*x + d + noise
    2. Sinusoidal: y = a*sin(b*x + c) + d + noise
    3. Exponential: y = a*exp(b*x) + noise
    4. Logarithmic: y = a*log(b*x + c) + noise
    5. Mixed Non-linear: y = a*sin(b*x)*exp(-c*x) + noise

Author: connect2robiul
Date: 2025-12-10
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Optional, Literal
import pickle
import json
from pathlib import Path


class NonLinearDataGenerator:
    """
    Generate synthetic non-linear datasets for pattern prediction tasks.
    
    This class provides methods to generate various non-linear patterns,
    split data into train/validation/test sets, visualize patterns,
    and manage dataset persistence.
    
    Attributes:
        x_data (np.ndarray): Generated input features
        y_data (np.ndarray): Generated target values
        pattern_type (str): Type of pattern used
        pattern_params (Dict): Parameters used for pattern generation
        noise_level (float): Standard deviation of noise added
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the NonLinearDataGenerator.
        
        Args:
            seed (int): Random seed for reproducibility. Default is 42.
        """
        self.seed = seed
        np.random.seed(seed)
        
        self.x_data = None
        self.y_data = None
        self.pattern_type = None
        self.pattern_params = {}
        self.noise_level = 0.0
    
    def generate(
        self,
        pattern: Literal['polynomial', 'sinusoidal', 'exponential', 'logarithmic', 'mixed'],
        n_samples: int = 1000,
        x_range: Tuple[float, float] = (0, 10),
        noise_std: float = 0.1,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate non-linear dataset with specified pattern.
        
        Args:
            pattern (str): Type of pattern to generate. Options:
                - 'polynomial': Cubic polynomial pattern
                - 'sinusoidal': Sine wave pattern
                - 'exponential': Exponential growth pattern
                - 'logarithmic': Logarithmic pattern
                - 'mixed': Mixed non-linear pattern (sine * exponential decay)
            n_samples (int): Number of samples to generate. Default is 1000.
            x_range (Tuple[float, float]): Range of input values (min, max). Default is (0, 10).
            noise_std (float): Standard deviation of Gaussian noise. Default is 0.1.
            **kwargs: Pattern-specific parameters:
                For 'polynomial': a, b, c, d coefficients
                For 'sinusoidal': amplitude, frequency, phase, offset
                For 'exponential': base_coeff, exp_coeff
                For 'logarithmic': log_coeff, log_base
                For 'mixed': sin_amp, sin_freq, exp_decay
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: Generated (x_data, y_data)
        
        Raises:
            ValueError: If invalid pattern type is specified
        
        Example:
            >>> gen = NonLinearDataGenerator()
            >>> x, y = gen.generate('sinusoidal', n_samples=500, x_range=(0, 4*np.pi))
            >>> print(f"Generated {len(x)} samples")
        """
        if pattern not in ['polynomial', 'sinusoidal', 'exponential', 'logarithmic', 'mixed']:
            raise ValueError(f"Unknown pattern: {pattern}. Must be one of "
                           "['polynomial', 'sinusoidal', 'exponential', 'logarithmic', 'mixed']")
        
        self.x_data = np.linspace(x_range[0], x_range[1], n_samples)
        self.noise_level = noise_std
        self.pattern_type = pattern
        
        if pattern == 'polynomial':
            self.y_data = self._generate_polynomial(self.x_data, **kwargs)
        elif pattern == 'sinusoidal':
            self.y_data = self._generate_sinusoidal(self.x_data, **kwargs)
        elif pattern == 'exponential':
            self.y_data = self._generate_exponential(self.x_data, **kwargs)
        elif pattern == 'logarithmic':
            self.y_data = self._generate_logarithmic(self.x_data, **kwargs)
        elif pattern == 'mixed':
            self.y_data = self._generate_mixed(self.x_data, **kwargs)
        
        # Add Gaussian noise
        self.y_data += np.random.normal(0, noise_std, len(self.y_data))
        
        return self.x_data.copy(), self.y_data.copy()
    
    def _generate_polynomial(self, x: np.ndarray, a: float = 1.0, b: float = -0.5,
                            c: float = 2.0, d: float = 0.0) -> np.ndarray:
        """
        Generate polynomial pattern: y = a*x^3 + b*x^2 + c*x + d
        
        Args:
            x (np.ndarray): Input values
            a (float): Coefficient for x^3
            b (float): Coefficient for x^2
            c (float): Coefficient for x
            d (float): Constant term
        
        Returns:
            np.ndarray: Generated y values
        """
        self.pattern_params = {'a': a, 'b': b, 'c': c, 'd': d}
        return a * x**3 + b * x**2 + c * x + d
    
    def _generate_sinusoidal(self, x: np.ndarray, amplitude: float = 5.0,
                            frequency: float = 1.0, phase: float = 0.0,
                            offset: float = 0.0) -> np.ndarray:
        """
        Generate sinusoidal pattern: y = amplitude*sin(frequency*x + phase) + offset
        
        Args:
            x (np.ndarray): Input values
            amplitude (float): Amplitude of the sine wave
            frequency (float): Frequency of the sine wave
            phase (float): Phase shift
            offset (float): Vertical offset
        
        Returns:
            np.ndarray: Generated y values
        """
        self.pattern_params = {
            'amplitude': amplitude,
            'frequency': frequency,
            'phase': phase,
            'offset': offset
        }
        return amplitude * np.sin(frequency * x + phase) + offset
    
    def _generate_exponential(self, x: np.ndarray, base_coeff: float = 1.0,
                             exp_coeff: float = 0.5) -> np.ndarray:
        """
        Generate exponential pattern: y = base_coeff*exp(exp_coeff*x)
        
        Args:
            x (np.ndarray): Input values
            base_coeff (float): Coefficient multiplying the exponential
            exp_coeff (float): Exponent coefficient
        
        Returns:
            np.ndarray: Generated y values
        """
        self.pattern_params = {'base_coeff': base_coeff, 'exp_coeff': exp_coeff}
        return base_coeff * np.exp(exp_coeff * x)
    
    def _generate_logarithmic(self, x: np.ndarray, log_coeff: float = 2.0,
                             log_base: float = 1.0) -> np.ndarray:
        """
        Generate logarithmic pattern: y = log_coeff*log(log_base*x + 1)
        
        Args:
            x (np.ndarray): Input values
            log_coeff (float): Coefficient multiplying the logarithm
            log_base (float): Base coefficient for the logarithm argument
        
        Returns:
            np.ndarray: Generated y values
        """
        self.pattern_params = {'log_coeff': log_coeff, 'log_base': log_base}
        return log_coeff * np.log(log_base * x + 1)
    
    def _generate_mixed(self, x: np.ndarray, sin_amp: float = 3.0,
                       sin_freq: float = 2.0, exp_decay: float = 0.3) -> np.ndarray:
        """
        Generate mixed non-linear pattern: y = sin_amp*sin(sin_freq*x)*exp(-exp_decay*x)
        
        Args:
            x (np.ndarray): Input values
            sin_amp (float): Amplitude of the sine component
            sin_freq (float): Frequency of the sine component
            exp_decay (float): Decay rate of the exponential envelope
        
        Returns:
            np.ndarray: Generated y values
        """
        self.pattern_params = {
            'sin_amp': sin_amp,
            'sin_freq': sin_freq,
            'exp_decay': exp_decay
        }
        return sin_amp * np.sin(sin_freq * x) * np.exp(-exp_decay * x)
    
    def get_train_test_split(
        self,
        test_size: float = 0.2,
        shuffle: bool = True
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split generated data into training and testing sets.
        
        Args:
            test_size (float): Proportion of data for testing. Default is 0.2.
            shuffle (bool): Whether to shuffle data before splitting. Default is True.
        
        Returns:
            Dict containing:
                - 'x_train': Training input features
                - 'x_test': Testing input features
                - 'y_train': Training target values
                - 'y_test': Testing target values
        
        Raises:
            RuntimeError: If data has not been generated yet
        
        Example:
            >>> gen = NonLinearDataGenerator()
            >>> gen.generate('sinusoidal', n_samples=1000)
            >>> split = gen.get_train_test_split(test_size=0.2)
            >>> print(f"Train size: {len(split['x_train'])}, Test size: {len(split['x_test'])}")
        """
        if self.x_data is None or self.y_data is None:
            raise RuntimeError("Data has not been generated yet. Call generate() first.")
        
        x_train, x_test, y_train, y_test = train_test_split(
            self.x_data, self.y_data,
            test_size=test_size,
            shuffle=shuffle,
            random_state=self.seed
        )
        
        return {
            'x_train': x_train,
            'x_test': x_test,
            'y_train': y_train,
            'y_test': y_test
        }
    
    def get_train_val_test_split(
        self,
        val_size: float = 0.1,
        test_size: float = 0.1,
        shuffle: bool = True
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split generated data into training, validation, and testing sets.
        
        Args:
            val_size (float): Proportion of data for validation. Default is 0.1.
            test_size (float): Proportion of data for testing. Default is 0.1.
            shuffle (bool): Whether to shuffle data before splitting. Default is True.
        
        Returns:
            Dict containing:
                - 'x_train': Training input features
                - 'x_val': Validation input features
                - 'x_test': Testing input features
                - 'y_train': Training target values
                - 'y_val': Validation target values
                - 'y_test': Testing target values
        
        Raises:
            RuntimeError: If data has not been generated yet
            ValueError: If val_size + test_size >= 1.0
        
        Example:
            >>> gen = NonLinearDataGenerator()
            >>> gen.generate('exponential', n_samples=1000)
            >>> split = gen.get_train_val_test_split(val_size=0.15, test_size=0.15)
            >>> train_samples = len(split['x_train'])
            >>> val_samples = len(split['x_val'])
            >>> test_samples = len(split['x_test'])
        """
        if self.x_data is None or self.y_data is None:
            raise RuntimeError("Data has not been generated yet. Call generate() first.")
        
        if val_size + test_size >= 1.0:
            raise ValueError("val_size + test_size must be less than 1.0")
        
        # First split: separate test set
        x_temp, x_test, y_temp, y_test = train_test_split(
            self.x_data, self.y_data,
            test_size=test_size,
            shuffle=shuffle,
            random_state=self.seed
        )
        
        # Second split: separate validation from training
        val_ratio = val_size / (1 - test_size)
        x_train, x_val, y_train, y_val = train_test_split(
            x_temp, y_temp,
            test_size=val_ratio,
            shuffle=shuffle,
            random_state=self.seed
        )
        
        return {
            'x_train': x_train,
            'x_val': x_val,
            'x_test': x_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }
    
    def visualize(
        self,
        figsize: Tuple[int, int] = (12, 6),
        title: Optional[str] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Visualize the generated dataset.
        
        Args:
            figsize (Tuple[int, int]): Figure size as (width, height). Default is (12, 6).
            title (Optional[str]): Title for the plot. If None, auto-generated.
            save_path (Optional[str]): Path to save the figure. If None, only displays.
        
        Raises:
            RuntimeError: If data has not been generated yet
        
        Example:
            >>> gen = NonLinearDataGenerator()
            >>> gen.generate('sinusoidal', n_samples=500)
            >>> gen.visualize(title="Sinusoidal Pattern", save_path="plot.png")
        """
        if self.x_data is None or self.y_data is None:
            raise RuntimeError("Data has not been generated yet. Call generate() first.")
        
        plt.figure(figsize=figsize)
        plt.scatter(self.x_data, self.y_data, alpha=0.6, s=30, edgecolors='navy')
        
        if title is None:
            title = f"Non-linear Pattern: {self.pattern_type.capitalize()}"
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Input (x)', fontsize=12)
        plt.ylabel('Output (y)', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add pattern info to plot
        info_text = f"Pattern: {self.pattern_type}\nSamples: {len(self.x_data)}\nNoise Std: {self.noise_level:.4f}"
        plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def save_dataset(
        self,
        filepath: str,
        include_metadata: bool = True
    ) -> None:
        """
        Save the generated dataset to disk.
        
        Args:
            filepath (str): Path to save the dataset (without extension).
            include_metadata (bool): Whether to save metadata as JSON. Default is True.
        
        Raises:
            RuntimeError: If data has not been generated yet
        
        Example:
            >>> gen = NonLinearDataGenerator()
            >>> gen.generate('polynomial', n_samples=1000)
            >>> gen.save_dataset('datasets/poly_data')
            # Creates poly_data.pkl and poly_data_metadata.json
        """
        if self.x_data is None or self.y_data is None:
            raise RuntimeError("Data has not been generated yet. Call generate() first.")
        
        # Create directory if it doesn't exist
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Save data as pickle
        data = {
            'x_data': self.x_data,
            'y_data': self.y_data,
            'pattern_type': self.pattern_type,
            'pattern_params': self.pattern_params,
            'noise_level': self.noise_level
        }
        
        with open(f"{filepath}.pkl", 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Dataset saved to {filepath}.pkl")
        
        # Save metadata as JSON
        if include_metadata:
            metadata = {
                'pattern_type': self.pattern_type,
                'n_samples': len(self.x_data),
                'x_range': [float(self.x_data.min()), float(self.x_data.max())],
                'y_range': [float(self.y_data.min()), float(self.y_data.max())],
                'noise_level': self.noise_level,
                'pattern_params': {k: float(v) if isinstance(v, np.ndarray) else v
                                  for k, v in self.pattern_params.items()},
                'seed': self.seed
            }
            
            with open(f"{filepath}_metadata.json", 'w') as f:
                json.dump(metadata, f, indent=4)
            
            print(f"Metadata saved to {filepath}_metadata.json")
    
    def load_dataset(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a previously saved dataset from disk.
        
        Args:
            filepath (str): Path to the saved dataset (without extension).
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: Loaded (x_data, y_data)
        
        Raises:
            FileNotFoundError: If the dataset file doesn't exist
        
        Example:
            >>> gen = NonLinearDataGenerator()
            >>> x, y = gen.load_dataset('datasets/poly_data')
            >>> print(f"Loaded {len(x)} samples")
        """
        pickle_path = f"{filepath}.pkl"
        
        try:
            with open(pickle_path, 'rb') as f:
                data = pickle.load(f)
            
            self.x_data = data['x_data']
            self.y_data = data['y_data']
            self.pattern_type = data['pattern_type']
            self.pattern_params = data['pattern_params']
            self.noise_level = data['noise_level']
            
            print(f"Dataset loaded from {pickle_path}")
            print(f"Pattern: {self.pattern_type}, Samples: {len(self.x_data)}")
            
            return self.x_data.copy(), self.y_data.copy()
        
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset file not found: {pickle_path}")


# Example usage and documentation
if __name__ == "__main__":
    """
    Example Usage of NonLinearDataGenerator
    
    This section demonstrates how to use the NonLinearDataGenerator class
    for generating, splitting, visualizing, and managing non-linear datasets.
    """
    
    print("=" * 70)
    print("Non-linear Pattern Prediction Dataset Generator")
    print("=" * 70)
    
    # Example 1: Generate a sinusoidal pattern
    print("\n[Example 1] Generating Sinusoidal Pattern")
    print("-" * 70)
    gen_sin = NonLinearDataGenerator(seed=42)
    x_sin, y_sin = gen_sin.generate(
        pattern='sinusoidal',
        n_samples=1000,
        x_range=(0, 4 * np.pi),
        noise_std=0.5,
        amplitude=5.0,
        frequency=1.0
    )
    print(f"Generated {len(x_sin)} samples")
    print(f"X range: [{x_sin.min():.4f}, {x_sin.max():.4f}]")
    print(f"Y range: [{y_sin.min():.4f}, {y_sin.max():.4f}]")
    
    # Split data
    split_sin = gen_sin.get_train_test_split(test_size=0.2)
    print(f"Train samples: {len(split_sin['x_train'])}, Test samples: {len(split_sin['x_test'])}")
    
    # Example 2: Generate a polynomial pattern
    print("\n[Example 2] Generating Polynomial Pattern")
    print("-" * 70)
    gen_poly = NonLinearDataGenerator(seed=42)
    x_poly, y_poly = gen_poly.generate(
        pattern='polynomial',
        n_samples=800,
        x_range=(-5, 5),
        noise_std=0.3,
        a=0.1,
        b=-0.5,
        c=1.0,
        d=2.0
    )
    print(f"Generated {len(x_poly)} samples")
    print(f"Pattern params: {gen_poly.pattern_params}")
    
    # Triple split
    split_poly = gen_poly.get_train_val_test_split(val_size=0.15, test_size=0.15)
    print(f"Train: {len(split_poly['x_train'])}, Val: {len(split_poly['x_val'])}, "
          f"Test: {len(split_poly['x_test'])}")
    
    # Example 3: Generate and save mixed pattern
    print("\n[Example 3] Generating Mixed Non-linear Pattern")
    print("-" * 70)
    gen_mixed = NonLinearDataGenerator(seed=42)
    x_mixed, y_mixed = gen_mixed.generate(
        pattern='mixed',
        n_samples=500,
        x_range=(0, 10),
        noise_std=0.1,
        sin_amp=3.0,
        sin_freq=2.0,
        exp_decay=0.3
    )
    print(f"Generated {len(x_mixed)} samples")
    
    # Visualize (uncomment to display)
    # gen_mixed.visualize(title="Mixed Non-linear Pattern", save_path="mixed_pattern.png")
    
    # Save dataset
    gen_mixed.save_dataset('example_datasets/mixed_pattern', include_metadata=True)
    
    # Example 4: Load and use saved dataset
    print("\n[Example 4] Loading Saved Dataset")
    print("-" * 70)
    gen_loaded = NonLinearDataGenerator()
    x_loaded, y_loaded = gen_loaded.load_dataset('example_datasets/mixed_pattern')
    print(f"Loaded pattern: {gen_loaded.pattern_type}")
    
    # Example 5: Exponential pattern
    print("\n[Example 5] Generating Exponential Pattern")
    print("-" * 70)
    gen_exp = NonLinearDataGenerator(seed=42)
    x_exp, y_exp = gen_exp.generate(
        pattern='exponential',
        n_samples=600,
        x_range=(0, 3),
        noise_std=0.05,
        base_coeff=1.0,
        exp_coeff=1.0
    )
    print(f"Generated {len(x_exp)} samples")
    print(f"Y range: [{y_exp.min():.4f}, {y_exp.max():.4f}]")
    
    print("\n" + "=" * 70)
    print("Examples completed successfully!")
    print("=" * 70)
