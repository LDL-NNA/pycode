import scipy.io as sio
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import time
import pandas as pd
from datetime import datetime
from ldl_metrics import *  # Import all evaluation metrics

from LDLNNA import LP_LabelPropagation_Optimized
import os
import platform
import shutil
import tempfile


def load_and_prepare_data(feature_path, label_path, sample_size=None, test_size=0.1, random_state=42):
    # Load .npy files
    X = np.load(feature_path)
    Y = np.load(label_path)

    # Data standardization
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # If sample_size is specified, subsample before splitting
    if sample_size is not None:
        indices = np.random.choice(X.shape[0], sample_size, replace=False)
        X = X[indices]
        Y = Y[indices]

    # Split into train and test sets (90% train, 10% test)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,
        test_size=test_size,
        random_state=random_state  # Fixed random seed for reproducibility
    )

    return X_train, X_test, Y_train, Y_test


def evaluate_model(y_true, y_pred):
    """Comprehensive evaluation of model performance"""
    eps = np.finfo(np.float64).eps

    # Ensure predictions and ground truth are valid probability distributions
    y_true = np.clip(y_true, eps, 1)
    y_pred = np.clip(y_pred, eps, 1)
    y_true = y_true / np.sum(y_true, axis=1, keepdims=True)
    y_pred = y_pred / np.sum(y_pred, axis=1, keepdims=True)

    # Compute all metrics
    metrics = {
        'traditional_loss': np.mean(np.argmax(y_pred, axis=1) != np.argmax(y_true, axis=1)),
        'expected_loss': 1 - np.sum(y_pred * y_true, axis=1).mean(),
        'chebyshev': Cheby(y_true, y_pred),
        'clark': Clark(y_true, y_pred),
        'canberra': Canberra(y_true, y_pred),
        'kl_div': KL_div(y_true, y_pred),
        'cosine': Cosine(y_true, y_pred),
        'intersection': Intersection(y_true, y_pred),
    }
    return metrics


def main():
    # Record start time
    start_time = time.time()

    # 1. Load data
    base = './'
    feature_path = os.path.join(base, 'M2B', 'feature.npy')
    label_path = os.path.join(base, 'M2B', 'label.npy')


    
    sample_size = None  # Set sample size for subsampling

    # Extract dataset name from path
    dataset_name = os.path.basename(os.path.dirname(feature_path))  # e.g., M2B

    X_train, X_test, Y_train, Y_test = load_and_prepare_data(feature_path, label_path, sample_size)

    print("Data shapes:")
    print(f"X_train: {X_train.shape}")
    print(f"Y_train: {Y_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"Y_test: {Y_test.shape}")

    # Store all results
    results = []

    # Define parameter ranges
    k_values = [45]           # Parameter: Number of nearest neighbors
    C_values1 = [0.1]         # Parameter: Regularization parameter

    # Record experiment start time
    experiment_start_time = time.time()

    # Grid search
    total_experiments = len(k_values) * len(C_values1)
    current_experiment = 0

    for k in k_values:
        for C in C_values1:
            current_experiment += 1
            experiment_time_start = time.time()

            print(f"\nExperiment {current_experiment}/{total_experiments}")
            print(f"Trying parameters: k={k}, C={C}")

            # Initialize model
            model = LP_LabelPropagation_Optimized(
                n_neighbors=k,
                C=C,
                max_iter=40,
                n_components=100     # Parameter: Reduced dimension of the projection space
            )
            # Train model
            print("Starting model training...")
            model.fit(X_train, Y_train)
            print("Model training complete")

            # Predict
            print("Starting prediction...")
            Y_pred = model.predict(X_test)

            # Evaluate all metrics
            metrics = evaluate_model(Y_test, Y_pred)
            experiment_time = time.time() - experiment_time_start

            # Print results
            print("Evaluation metrics:")
            for metric_name, metric_value in metrics.items():
                print(f"{metric_name}: {metric_value:.4f}")
            print(f"Experiment time: {experiment_time:.2f}s")

            # Save results
            result = {
                'k': k,
                'C': C,
                'time': experiment_time,
                **metrics
            }
            results.append(result)

    # Calculate total time
    total_time = time.time() - start_time
    experiment_time = time.time() - experiment_start_time

    # Create DataFrame
    df = pd.DataFrame(results)

    # Add time statistics
    summary_data = {
        'Dataset name': dataset_name,
        'Total runtime': total_time,
        'Pure experiment time': experiment_time,
        'Average time per experiment': experiment_time / total_experiments,
        'Sample size': sample_size,
        'Test set ratio': 0.1,
        'k value range': f"{min(k_values)}-{max(k_values)}",
        'C value range': f"{min(C_values1)}-{max(C_values1)}"
    }

    # Generate Excel file
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_path = f'experiment_results_{dataset_name}_{current_time}.xlsx'

    with pd.ExcelWriter(excel_path) as writer:
        # Complete results
        df.to_excel(writer, sheet_name='Complete results', index=False)

        # Time statistics
        pd.DataFrame.from_dict(summary_data, orient='index', columns=['Value']).to_excel(writer, sheet_name='Experiment summary')

        # Dataset information
        dataset_info = {
            'Feature file path': feature_path,
            'Label file path': label_path,
            'Dataset name': dataset_name,
            'Training set shape': f"{X_train.shape}",
            'Test set shape': f"{X_test.shape}",
            'Label dimension': f"{Y_train.shape[1]}"
        }
        pd.DataFrame.from_dict(dataset_info, orient='index', columns=['Info']).to_excel(writer, sheet_name='Dataset info')

    print(f"\nExperiment results saved to: {excel_path}")
    print(f"Dataset name: {dataset_name}")
    return results, excel_path, dataset_name


if __name__ == "__main__":
    results, excel_path, dataset_name = main()
