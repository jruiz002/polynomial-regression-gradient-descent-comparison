
import numpy as np

class DataLoader:
    def __init__(self, degree=3, num_samples=1000):
        self.degree = degree
        self.num_samples = num_samples
        self.X_raw = None
        self.y_raw = None
        self.X_poly = None
        self.y = None
        self.mean = None
        self.std = None

    def generate_data(self, noise_std=5.0, seed=42):
        """
        Generates data based on the function: y = 2x^3 - 3x^2 + 5x + 3
        """
        np.random.seed(seed)

        self.X_raw = np.linspace(-3, 3, self.num_samples).reshape(-1, 1)
        
        # Calculate true y: 2x^3 - 3x^2 + 5x + 3
        y_true = 2 * (self.X_raw ** 3) - 3 * (self.X_raw ** 2) + 5 * self.X_raw + 3
        
        # Add normal random noise
        noise = np.random.normal(0, noise_std, size=y_true.shape)
        self.y_raw = y_true + noise
        self.y = self.y_raw.flatten()

    def prepare_features(self):
        if self.X_raw is None:
            raise ValueError("Data not generated yet. Call generate_data() first.")

        # 1. Generate polynomial features: x^0, x^1, x^2, x^3
        # We manually create the powers
        X_poly_list = []
        for d in range(self.degree + 1): # 0 to 3
            X_poly_list.append(self.X_raw ** d)
        
        # Shape: (num_samples, degree + 1)
        self.X_poly = np.hstack(X_poly_list)

        # 2. Normalize features
        # We generally do NOT normalize the bias term (x^0 = 1).
        # We normalize columns 1 to degree.
        # Formula: (x - mean) / std
        
        self.mean = np.mean(self.X_poly, axis=0)
        self.std = np.std(self.X_poly, axis=0)
        
        # Avoid division by zero for the bias term (std will be 0)
        self.std[0] = 1.0 
        self.mean[0] = 0.0 # Don't shift bias
        
        self.X_normalized = (self.X_poly - self.mean) / self.std

        return self.X_normalized, self.y
