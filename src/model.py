
import numpy as np
import time

class PolynomialRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.history = []  # To store (time, loss)

    def initialize_weights(self, n_features):
        # Initialize weights to zeros or small random values
        self.weights = np.zeros(n_features)

    def compute_loss(self, X, y):
        m = len(y)
        predictions = X.dot(self.weights)
        error = predictions - y
        loss = (1 / (2 * m)) * np.sum(error ** 2)
        return loss

    def compute_gradient(self, X, y):
        m = len(y)
        predictions = X.dot(self.weights)
        error = predictions - y
        gradient = (1 / m) * X.T.dot(error)
        return gradient

    def fit_batch_gradient_descent(self, X, y):
        self.history = []
        m, n = X.shape
        self.initialize_weights(n)
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            gradient = self.compute_gradient(X, y)
            self.weights -= self.learning_rate * gradient
            
            # Record loss and time
            current_time = time.time() - start_time
            loss = self.compute_loss(X, y)
            self.history.append((current_time, loss))
            
        print(f"Batch GD finished. Final Loss: {self.history[-1][1]:.4f}")
        return self.history

    def fit_stochastic_gradient_descent(self, X, y):
        self.history = []
        m, n = X.shape
        self.initialize_weights(n)
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            # Shuffle indices for randomness at the start of each epoch
            indices = np.random.permutation(m)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            for i in range(m):
                # Pick one sample using slice to keep dimensions (1, n)
                xi = X_shuffled[i:i+1]
                yi = y_shuffled[i:i+1]
                
                gradient = self.compute_gradient(xi, yi)
                self.weights -= self.learning_rate * gradient
            
            # Record loss and time after each epoch (or after n steps)
            # For comparison fairness, we record per epoch
            current_time = time.time() - start_time
            loss = self.compute_loss(X, y) # Loss on full dataset for consistent metrics
            self.history.append((current_time, loss))

        print(f"SGD finished. Final Loss: {self.history[-1][1]:.4f}")
        return self.history

    def fit_minibatch_gradient_descent(self, X, y, batch_size=32):
        self.history = []
        m, n = X.shape
        self.initialize_weights(n)
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            indices = np.random.permutation(m)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            for i in range(0, m, batch_size):
                end_i = min(i + batch_size, m)
                X_batch = X_shuffled[i:end_i]
                y_batch = y_shuffled[i:end_i]
                
                gradient = self.compute_gradient(X_batch, y_batch)
                self.weights -= self.learning_rate * gradient
            
            # Record loss and time after each epoch
            current_time = time.time() - start_time
            loss = self.compute_loss(X, y) # Loss on full dataset
            self.history.append((current_time, loss))
            
        print(f"Mini-batch GD finished. Final Loss: {self.history[-1][1]:.4f}")
        return self.history
