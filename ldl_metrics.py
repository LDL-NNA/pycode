import numpy as np
from sklearn.metrics.pairwise import paired_cosine_distances

# Small value to prevent division by zero
eps = 1e-8


def KL_div(Y, Y_hat):
    """
    Compute KL divergence (Kullback-Leibler Divergence)
    Smaller values indicate more similar distributions
    """
    Y = np.clip(Y, eps, 1)
    Y_hat = np.clip(Y_hat, eps, 1)
    kl = np.sum(Y * (np.log(Y) - np.log(Y_hat)), 1)
    return kl.mean()


def Cheby(Y, Y_hat):
    """
    Compute Chebyshev distance
    Smaller values indicate more similar distributions
    """
    diff_abs = np.abs(Y - Y_hat)
    cheby = np.max(diff_abs, 1)
    return cheby.mean()


def Clark(Y, Y_hat):
    """
    Compute Clark distance
    Smaller values indicate more similar distributions
    """
    Y = np.clip(Y, eps, 1)
    Y_hat = np.clip(Y_hat, eps, 1)
    sum_2 = np.power(Y + Y_hat, 2)
    diff_2 = np.power(Y - Y_hat, 2)
    clark = np.sqrt(np.sum(diff_2 / sum_2, 1))
    return clark.mean()


def Canberra(Y, Y_hat):
    """
    Compute Canberra distance
    Smaller values indicate more similar distributions
    """
    Y = np.clip(Y, eps, 1)
    Y_hat = np.clip(Y_hat, eps, 1)
    sum_2 = Y + Y_hat
    diff_abs = np.abs(Y - Y_hat)
    can = np.sum(diff_abs / sum_2, 1)
    return can.mean()


def Cosine(Y, Y_hat):
    """
    Compute cosine similarity
    Larger values indicate more similar distributions
    """
    return 1 - paired_cosine_distances(Y, Y_hat).mean()


def Intersection(Y, Y_hat):
    """
    Compute intersection similarity
    Larger values indicate more similar distributions
    """
    l1 = np.sum(np.abs(Y - Y_hat), 1)
    return 1 - 0.5 * l1.mean()


def evaluate_all_metrics(Y_true, Y_pred):
    """
    Compute all 6 evaluation metrics

    Parameters:
    Y_true: true label distribution, shape (n_samples, n_labels)
    Y_pred: predicted label distribution, shape (n_samples, n_labels)

    Returns:
    metrics: dict containing values of all 6 metrics
    """
    metrics = {}

    metrics['KL_div'] = KL_div(Y_true, Y_pred)
    metrics['Cheby'] = Cheby(Y_true, Y_pred)
    metrics['Clark'] = Clark(Y_true, Y_pred)
    metrics['Canberra'] = Canberra(Y_true, Y_pred)
    metrics['Cosine'] = Cosine(Y_true, Y_pred)
    metrics['Intersection'] = Intersection(Y_true, Y_pred)

    return metrics


# Test code
if __name__ == "__main__":
    # Create test data
    np.random.seed(42)
    n_samples = 100
    n_labels = 5

    # Generate random probability distributions
    Y_true = np.random.rand(n_samples, n_labels)
    Y_true = Y_true / Y_true.sum(axis=1, keepdims=True)  # Normalize to probability distributions

    Y_pred = np.random.rand(n_samples, n_labels)
    Y_pred = Y_pred / Y_pred.sum(axis=1, keepdims=True)  # Normalize to probability distributions

    # Compute all metrics
    metrics = evaluate_all_metrics(Y_true, Y_pred)

    print("Evaluation metric test results:")
    print("=" * 40)
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.6f}")

    print("\nMetric description:")
    print("- KL_div, Cheby, Clark, Canberra: smaller is better")
    print("- Cosine, Intersection: larger is better")
