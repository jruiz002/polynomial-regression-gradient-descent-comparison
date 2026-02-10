
import sys
import os
import numpy as np

sys.path.append(os.getcwd())

from src.dataset import DataLoader
from src.model import PolynomialRegression
from src.visualization import plot_convergence

def main():    
    # 1. Data Generation
    print("Generando datos...")
    loader = DataLoader(degree=3, num_samples=1000)
    loader.generate_data(noise_std=4.0) 
    X, y = loader.prepare_features()
    
    print(f"Data shape: {X.shape}, Target shape: {y.shape}")
    print("Tarea 1 terminada exitosamente: Datos generados (1000 puntos), con ruido y normalizados.")
    
    # Experiment parameters
    EPOCHS = 50 
    LEARNING_RATE = 0.01 
    
    results = {}
    
    # 2. Batch Gradient Descent
    print(f"\nEntrenando Batch Gradient Descent (Epochs={EPOCHS}, LR={LEARNING_RATE})...")
    model_batch = PolynomialRegression(learning_rate=LEARNING_RATE, epochs=EPOCHS)
    hist_batch = model_batch.fit_batch_gradient_descent(X, y)
    results['Batch GD'] = hist_batch
    print("Tarea 2a terminada exitosamente: Función Batch Gradient Descent implementada y ejecutada.")
    
    # 3. Stochastic Gradient Descent
    print(f"\nEntrenando Stochastic Gradient Descent (Epochs={EPOCHS}, LR={LEARNING_RATE})...")
    model_sgd = PolynomialRegression(learning_rate=LEARNING_RATE, epochs=EPOCHS)
    hist_sgd = model_sgd.fit_stochastic_gradient_descent(X, y)
    results['SGD'] = hist_sgd
    print("Tarea 2b terminada exitosamente: Función SGD implementada y ejecutada.")
    
    # 4. Mini-batch Gradient Descent
    print(f"\nEntrenando Mini-batch Gradient Descent (Epochs={EPOCHS}, LR={LEARNING_RATE}, Batch=32)...")
    model_mini = PolynomialRegression(learning_rate=LEARNING_RATE, epochs=EPOCHS)
    hist_mini = model_mini.fit_minibatch_gradient_descent(X, y, batch_size=32)
    results['Mini-batch GD'] = hist_mini
    print("Tarea 2c terminada exitosamente: Función Mini-batch GD implementada y ejecutada.")
    
    # 5. Plotting
    print("\nGraficando resultados...")
    plot_convergence(results, filename="convergence_comparison.png")
    print("Tarea 3b terminada exitosamente: Gráfica de Costo vs Tiempo generada (convergence_comparison.png).")
    
    # 6. Analysis and Output
    print("\n=== Análisis & Conclusión ===")
    
    loss_batch = hist_batch[-1][1]
    loss_sgd = hist_sgd[-1][1]
    loss_mini = hist_mini[-1][1]
    
    print(f"Final Loss - Batch GD: {loss_batch:.4f}")
    print(f"Final Loss - SGD:      {loss_sgd:.4f}")
    print(f"Final Loss - Mini-batch: {loss_mini:.4f}")
    
    print("\nTarea 3 terminada exitosamente: Experimentación completa y observaciones generadas.")

if __name__ == "__main__":
    main()
