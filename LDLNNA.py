import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import minimize
from scipy.linalg import sqrtm
import warnings

warnings.filterwarnings('ignore')


class LP_LabelPropagation_Optimized:
    """
    Complete LDL-NNA algorithm implementation
    Based on the paper: Label Distribution Learning With Label-Sample Nearest Neighbor Alignment
    """

    def __init__(self, n_neighbors=10, C=1.0, C2=1.0, max_iter=100,
                 n_components=None, learning_rate=0.001, tol=1e-6,
                 verbose=True, random_state=None):
        """
        Initialize LDL-NNA model

        Parameters:
        -----------
        n_neighbors : int, default=10
            Number of neighbors
        C : float, default=1.0
            Reconstruction error regularization parameter
        C2 : float, default=1.0
            Large-margin term regularization parameter
        max_iter : int, default=100
            Maximum number of iterations
        n_components : int, default=None
            Subspace dimension, uses n_neighbors if None
        learning_rate : float, default=0.001
            Learning rate
        tol : float, default=1e-6
            Convergence tolerance
        verbose : bool, default=True
            Whether to print training information
        random_state : int, default=None
            Random seed
        """
        self.n_neighbors = n_neighbors
        self.C = C
        self.C2 = C2
        self.max_iter = max_iter
        self.n_components = n_components if n_components is not None else n_neighbors
        self.learning_rate = learning_rate
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state

        if random_state is not None:
            np.random.seed(random_state)

        # Model parameters
        self.Q = None  # Projection matrix
        self.Sd = None  # Label similarity matrix
        self.label_neighbors = None  # Label neighbor indices
        self.X_tilde = None  # X - X̂ (m×n), used for the reconstruction term in the paper

        # Training history
        self.loss_history = []
        self.gradient_norms = []

    def fit(self, X, y):
        """
        Train LDL-NNA model

        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training sample features
        y : array-like of shape (n_samples, n_labels)
            Label distribution matrix
        """
        self.X = np.array(X)
        self.y = np.array(y)
        n_samples, n_features = self.X.shape
        n_labels = self.y.shape[1]

        if self.verbose:
            print("=" * 60)
            print("Starting LDL-NNA model training")
            print("=" * 60)
            print(f"Data shape: {n_samples} samples, {n_features} features, {n_labels} labels")
            print(f"Parameters: n_neighbors={self.n_neighbors}, C={self.C}, C2={self.C2}")

        # Step 1: Compute label neighbors and similarity
        if self.verbose:
            print("\nStep 1: Computing label neighbors and similarity matrix...")

        start_time = time.time()
        self._compute_label_neighbors_and_similarity()
        label_time = time.time() - start_time

        if self.verbose:
            print(f"Label neighbor computation complete, time: {label_time:.2f}s")

        # Step 1.5: Build weighted reconstruction target X̂
        self._build_reconstruction_targets()

        # Step 2: Optimize projection matrix Q
        if self.verbose:
            print("\nStep 2: Optimizing projection matrix Q...")

        start_time = time.time()
        self._optimize_projection_matrix()
        optimization_time = time.time() - start_time

        if self.verbose:
            print(f"Projection matrix optimization complete, time: {optimization_time:.2f}s")
            print("=" * 60)
            print("Model training complete!")
            print("=" * 60)

        return self

    def _compute_label_neighbors_and_similarity(self):
        """Compute label distribution neighbors and similarity matrix"""
        n_samples = self.y.shape[0]
        k = self.n_neighbors

        # Compute k-nearest neighbors in label distribution space
        knn = NearestNeighbors(n_neighbors=k, metric='euclidean')
        knn.fit(self.y)
        distances, self.label_neighbors = knn.kneighbors(self.y)

        # Compute similarity matrix Sd
        self.Sd = np.zeros((n_samples, k))

        for i in range(n_samples):
            # Get label neighbors of the current sample
            neighbor_indices = self.label_neighbors[i]
            neighbor_labels = self.y[neighbor_indices]

            # Compute label differences
            D = neighbor_labels - self.y[i]
            G = D @ D.T  # Gram matrix

            # Add regularization to ensure positive definiteness
            G_reg = G + 1e-6 * np.eye(k)

            try:
                # Solve QP problem using numerical optimization
                result = minimize(
                    self._similarity_objective,
                    np.ones(k) / k,  # Initial guess
                    args=(G_reg,),
                    method='SLSQP',
                    bounds=[(1e-6, 1)] * k,
                    constraints={
                        'type': 'eq',
                        'fun': lambda x: np.sum(x) - 1
                    }
                )
                s_i = result.x
            except:
                # If optimization fails, use uniform weights
                s_i = np.ones(k) / k

            # Numerical stability handling
            s_i = np.clip(s_i, 1e-6, 1)
            s_i = s_i / np.sum(s_i)
            self.Sd[i] = s_i

    def _similarity_objective(self, s, G):
        """Similarity weight optimization objective function"""
        return 0.5 * s @ G @ s

    def _build_reconstruction_targets(self):
        """x̂_i = Σ_{j∈N(d_i)} s_{ij}^d · x_j, X̃ = X - X̂ (m×n)"""
        n_samples = self.X.shape[0]
        X_hat = np.zeros_like(self.X)
        for i in range(n_samples):
            X_hat[i] = self.Sd[i] @ self.X[self.label_neighbors[i]]
        self.X_tilde = (self.X - X_hat).T  # (m, n)

    def _optimize_projection_matrix(self):
        """Optimize projection matrix Q — constant learning rate + momentum + plateau decay"""
        n_samples, n_features = self.X.shape
        mc = self.n_components

        # Initialize orthogonal matrix Q
        Q = np.random.randn(n_features, mc)
        Q, _ = np.linalg.qr(Q)

        X_original = self.X.T
        lr = self.learning_rate  # Initial learning rate
        momentum = 0.9
        velocity = np.zeros_like(Q)
        best_loss = float('inf')
        best_Q = Q.copy()
        plateau_count = 0

        if self.verbose:
            print(f"{'Iter':>4s}  {'Loss':>12s}  {'Recon':>12s}  {'Margin':>12s}  {'|Grad|':>10s}  {'LR':>8s}")
            print("-" * 65)

        for it in range(self.max_iter):
            self.Q = Q  # Let _compute_loss/_compute_gradient access current Q
            total_loss, recon_loss, margin_loss = self._compute_loss(X_original)
            grad = self._compute_gradient(X_original)
            grad_norm = np.linalg.norm(grad)
            self.gradient_norms.append(grad_norm)
            self.loss_history.append(total_loss)

            if grad_norm > 1000:
                grad = grad * (1000.0 / grad_norm)

            # Momentum update
            velocity = momentum * velocity - lr * grad
            Q = Q + velocity
            Q, _ = np.linalg.qr(Q)

            # Save best
            if total_loss < best_loss - self.tol:
                best_loss = total_loss
                best_Q = Q.copy()
                plateau_count = 0
            else:
                plateau_count += 1

            # Gentle learning rate decay — only decrease after prolonged plateau
            if plateau_count >= 30:
                lr *= 0.5
                plateau_count = 0
                if self.verbose: print(f"  LR decay: {lr:.2e}")

            if lr < 1e-8:
                if self.verbose: print(f"  LR too small, stop")
                break

            if self.verbose and (it % 10 == 0 or it < 3 or it == self.max_iter - 1):
                print(f"{it:4d}  {total_loss:12.6f}  {recon_loss:12.6f}  "
                      f"{margin_loss:12.6f}  {grad_norm:10.4f}  {lr:8.2e}")

        self.Q = best_Q
        if self.verbose:
            print(f"  Final loss: {best_loss:.6f}")

    def _compute_gradient(self, X_original):
        """Compute gradient (using X̃ = X - X̂, consistent with the paper)"""
        n_samples = self.X.shape[0]
        k = self.n_neighbors

        # 1. Reconstruction error term gradient: 2C * X̃ * X̃^T * Q
        Xt = self.X_tilde if self.X_tilde is not None else X_original
        grad_recon = 2 * self.C * (Xt @ (Xt.T @ self.Q))

        # 2. Large-margin term gradient — sampled constraint pairs
        grad_margin = np.zeros_like(self.Q)
        pairs = []

        # Sample neighbor pairs (take min(k,5) neighbors per sample)
        for i in np.random.choice(n_samples, min(n_samples, 300), replace=False):
            for j in self.label_neighbors[i][:min(k, 5)]:
                if i != j:
                    pairs.append((i, j, 1))

        # Sample non-neighbor pairs (matching the number of neighbor pairs)
        for _ in range(len(pairs)):
            i = np.random.randint(n_samples)
            j = np.random.randint(n_samples)
            if j not in self.label_neighbors[i] and i != j:
                pairs.append((i, j, -1))

        for i, j, r_ij in pairs:
            x_ij = self.X[i] - self.X[j]
            Z = self.Q.T @ x_ij
            distance = np.dot(Z, Z)
            if (r_ij == 1 and distance > 1) or (r_ij == -1 and distance < 1):
                grad_margin += 2 * self.C2 * r_ij * np.outer(x_ij, x_ij @ self.Q)

        return grad_recon + grad_margin

    def _sample_constraint_pairs(self, n_samples, sample_size):
        """Sample constraint pairs"""
        pairs = []

        # Add neighbor pairs
        for i in range(min(n_samples, 100)):  # Limit number of samples
            neighbors = self.label_neighbors[i][:5]  # Limit number of neighbors
            for j in neighbors:
                if i != j:
                    pairs.append((i, j))

        # Supplement with random pairs
        while len(pairs) < sample_size:
            i = np.random.randint(0, n_samples)
            j = np.random.randint(0, n_samples)
            if i != j and (i, j) not in pairs:
                pairs.append((i, j))

        if len(pairs) > sample_size:
            indices = np.random.choice(len(pairs), sample_size, replace=False)
            pairs = [pairs[i] for i in indices]

        return pairs

    def _compute_loss(self, X_original):
        """Compute total loss — all neighbor pairs"""
        n_samples = self.X.shape[0]
        k = self.n_neighbors

        Xt = self.X_tilde if self.X_tilde is not None else X_original
        recon_loss = self.C * np.trace(self.Q.T @ Xt @ Xt.T @ self.Q)

        margin_loss = 0
        # All label neighbor pairs
        for i in range(min(n_samples, 500)):  # Limit number of samples to control computation
            for j in self.label_neighbors[i]:
                if i != j:
                    x_ij = self.X[i] - self.X[j]
                    Z = self.Q.T @ x_ij
                    distance = np.dot(Z, Z)
                    margin_loss += max(0, distance - 1)

        # Random non-neighbor pairs
        cnt = 0
        for i in range(min(n_samples, 500)):
            for j in self.label_neighbors[i]:
                if i != j:
                    rj = np.random.randint(n_samples)
                    if rj not in self.label_neighbors[i] and rj != i:
                        x_ij = self.X[i] - self.X[rj]
                        Z = self.Q.T @ x_ij
                        distance = np.dot(Z, Z)
                        margin_loss += max(0, 1 - distance)
                        cnt += 1
                        if cnt >= k * min(n_samples, 500):
                            break
            if cnt >= k * min(n_samples, 500):
                break

        margin_loss = self.C2 * margin_loss
        total_loss = recon_loss + margin_loss
        return total_loss, recon_loss, margin_loss

    def predict(self, X_test):
        """Predict label distributions for test samples"""
        if self.Q is None:
            raise ValueError("Model has not been trained yet, please call fit method first")

        X_test = np.array(X_test)

        # Project into subspace
        projected_train = self.X @ self.Q
        projected_test = X_test @ self.Q

        n_test = X_test.shape[0]
        predictions = np.zeros((n_test, self.y.shape[1]))

        # Build KNN in projected space
        knn = NearestNeighbors(n_neighbors=self.n_neighbors, algorithm='auto')
        knn.fit(projected_train)

        for i in range(n_test):
            # Find neighbors of test sample
            distances, indices = knn.kneighbors(projected_test[i].reshape(1, -1))
            neighbor_indices = indices[0]
            neighbor_labels = self.y[neighbor_indices]

            # Compute sample similarity weights (distance-based)
            dists = distances[0]
            similarities = 1 / (1 + dists)
            similarities = similarities / np.sum(similarities)

            # Weighted prediction
            predictions[i] = np.sum(similarities.reshape(-1, 1) * neighbor_labels, axis=0)

        return predictions

    def evaluate(self, y_true, y_pred, metrics=None):
        """Evaluate model performance"""
        if metrics is None:
            metrics = ['chebyshev', 'clark', 'canberra', 'cosine']

        results = {}
        for metric in metrics:
            if metric == 'chebyshev':
                results[metric] = self._chebyshev_distance(y_true, y_pred)
            elif metric == 'clark':
                results[metric] = self._clark_distance(y_true, y_pred)
            elif metric == 'canberra':
                results[metric] = self._canberra_distance(y_true, y_pred)
            elif metric == 'cosine':
                results[metric] = self._cosine_similarity(y_true, y_pred)

        return results

    # Evaluation metric implementations
    def _chebyshev_distance(self, y_true, y_pred):
        return np.max(np.abs(y_true - y_pred), axis=1).mean()

    def _clark_distance(self, y_true, y_pred):
        eps = 1e-8
        return np.sqrt(np.sum(((y_true - y_pred) ** 2) / ((y_true + y_pred + eps) ** 2), axis=1)).mean()

    def _canberra_distance(self, y_true, y_pred):
        eps = 1e-8
        return np.sum(np.abs(y_true - y_pred) / (y_true + y_pred + eps), axis=1).mean()

    def _cosine_similarity(self, y_true, y_pred):
        dot_product = np.sum(y_true * y_pred, axis=1)
        norm_true = np.linalg.norm(y_true, axis=1)
        norm_pred = np.linalg.norm(y_pred, axis=1)
        return (dot_product / (norm_true * norm_pred + 1e-8)).mean()

    def plot_training_curve(self):
        """Plot training curve"""
        if not self.loss_history:
            print("No training history data")
            return

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.loss_history)
        plt.title('Training Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True)

        if self.gradient_norms:
            plt.subplot(1, 2, 2)
            plt.plot(self.gradient_norms)
            plt.title('Gradient Norm')
            plt.xlabel('Iteration')
            plt.ylabel('Gradient Norm')
            plt.grid(True)

        plt.tight_layout()
        plt.show()


# Usage example
def example_usage():
    """Usage example"""
    # Generate example data
    np.random.seed(42)
    n_samples = 1000
    n_features = 100
    n_labels = 5

    # Generate features and label distributions
    X = np.random.randn(n_samples, n_features)
    y = np.random.rand(n_samples, n_labels)
    y = y / y.sum(axis=1, keepdims=True)  # Normalize to probability distributions

    # Split into train/test sets
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train model
    model = LDL_NNA(
        n_neighbors=15,
        C=0.1,  # Smaller reconstruction weight
        C2=1.0,  # Moderate large-margin weight
        max_iter=50,
        learning_rate=0.001,
        verbose=True
    )

    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    metrics = model.evaluate(y_test, y_pred)

    print("\nModel evaluation results:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # Plot training curve
    model.plot_training_curve()

    return model, metrics


if __name__ == "__main__":
    # Run example
    model, metrics = example_usage()
