"""
K-means Clustering Assignment
Complete implementation and analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
from sklearn.datasets import make_blobs
from scratch_kmeans import ScratchKMeans

# Set random seed for reproducibility
np.random.seed(0)

# ============================================================================
# PART 1: TEST ON SYNTHETIC DATA
# ============================================================================

print("=" * 80)
print("PART 1: Testing K-means on Synthetic Data")
print("=" * 80)

# Create synthetic dataset
X, _ = make_blobs(
    n_samples=100,
    n_features=2,
    centers=4,
    cluster_std=0.5,
    shuffle=True,
    random_state=0,
)

print(f"\nDataset shape: {X.shape}")
print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")

# Test K-means with verbose output
print("\n" + "-" * 80)
print("Testing K-means with 4 clusters")
print("-" * 80)

kmeans = ScratchKMeans(n_clusters=4, n_init=3, max_iter=300, tol=1e-4, verbose=True)
kmeans.fit(X)

print(f"\nFinal cluster centers:\n{kmeans.cluster_centers_}")
print(f"Final SSE (inertia): {kmeans.inertia_:.4f}")

# Visualize the clustering result
plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap='viridis', s=50, alpha=0.6)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            c='red', marker='X', s=200, edgecolors='black', linewidths=2,
            label='Centroids')
plt.title('K-means Clustering Result (k=4) on Synthetic Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('plots/synthetic_clustering_result.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nSaved visualization to plots/synthetic_clustering_result.png")

# Test predict method
print("\n" + "-" * 80)
print("Testing predict method")
print("-" * 80)

# Create some test points
X_test = np.array([[0, 0], [10, 10], [-5, -5], [5, 5]])
predictions = kmeans.predict(X_test)

print(f"Test points:\n{X_test}")
print(f"Predicted clusters: {predictions}")


# ============================================================================
# PART 2: ELBOW METHOD (Problem 8)
# ============================================================================

print("\n" + "=" * 80)
print("PART 2: Elbow Method (Problem 8)")
print("=" * 80)

def elbow_method(X, k_range, n_init=10, max_iter=300, tol=1e-4):
    """
    Implement elbow method to find optimal number of clusters
    
    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        Data to cluster
    k_range : list or range
        Range of k values to test
    n_init : int
        Number of initializations for each k
    max_iter : int
        Maximum iterations
    tol : float
        Tolerance for convergence
        
    Returns
    -------
    sse_values : list
        SSE values for each k
    """
    sse_values = []
    
    for k in k_range:
        print(f"Testing k={k}...")
        kmeans = ScratchKMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, 
                               tol=tol, verbose=False)
        kmeans.fit(X)
        sse_values.append(kmeans.inertia_)
        print(f"  SSE: {kmeans.inertia_:.4f}")
    
    return sse_values

# Test elbow method on synthetic data
k_range = range(2, 11)
sse_values = elbow_method(X, k_range)

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(k_range, sse_values, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('SSE (Sum of Squared Errors)', fontsize=12)
plt.title('Elbow Method for Optimal k', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xticks(k_range)
plt.savefig('plots/elbow_method_synthetic.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nSaved elbow plot to plots/elbow_method_synthetic.png")


# ============================================================================
# PART 3: SILHOUETTE ANALYSIS (Problem 9)
# ============================================================================

print("\n" + "=" * 80)
print("PART 3: Silhouette Analysis (Problem 9)")
print("=" * 80)

def calculate_silhouette(X, labels, n_clusters):
    """
    Calculate silhouette coefficient for each data point
    
    s_n = (b_n - a_n) / max(a_n, b_n)
    
    where:
    - a_n: cohesion (average distance to other points in same cluster)
    - b_n: separation (average distance to points in nearest other cluster)
    
    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        Data points
    labels : ndarray, shape (n_samples,)
        Cluster assignments
    n_clusters : int
        Number of clusters
        
    Returns
    -------
    silhouette_vals : ndarray, shape (n_samples,)
        Silhouette coefficient for each data point
    """
    n_samples = X.shape[0]
    silhouette_vals = np.zeros(n_samples)
    
    for i in range(n_samples):
        # Get cluster of current point
        own_cluster = labels[i]
        
        # Calculate a_n: average distance to points in same cluster
        same_cluster_mask = (labels == own_cluster)
        same_cluster_points = X[same_cluster_mask]
        
        if len(same_cluster_points) > 1:
            # Exclude the point itself
            distances_same = np.linalg.norm(same_cluster_points - X[i], axis=1)
            a_n = np.sum(distances_same) / (len(same_cluster_points) - 1)
        else:
            a_n = 0
        
        # Calculate b_n: average distance to points in nearest other cluster
        b_n = np.inf
        for k in range(n_clusters):
            if k != own_cluster:
                other_cluster_mask = (labels == k)
                other_cluster_points = X[other_cluster_mask]
                
                if len(other_cluster_points) > 0:
                    distances_other = np.linalg.norm(other_cluster_points - X[i], axis=1)
                    avg_distance = np.mean(distances_other)
                    b_n = min(b_n, avg_distance)
        
        # Calculate silhouette coefficient
        if max(a_n, b_n) > 0:
            silhouette_vals[i] = (b_n - a_n) / max(a_n, b_n)
        else:
            silhouette_vals[i] = 0
    
    return silhouette_vals

def plot_silhouette(silhouette_vals, y_km, cluster_labels, n_clusters, silhouette_avg, title="Silhouette Analysis"):
    """
    Plot silhouette diagram
    
    Parameters
    ----------
    silhouette_vals : ndarray, shape (n_samples,)
        Silhouette coefficient for each data point
    y_km : ndarray, shape (n_samples,)
        Cluster labels
    cluster_labels : list
        List of unique cluster labels
    n_clusters : int
        Number of clusters
    silhouette_avg : float
        Average silhouette coefficient
    title : str
        Plot title
    """
    from matplotlib import cm
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    y_ax_lower, y_ax_upper = 0, 0
    yticks = []
    
    for i, c in enumerate(cluster_labels):
        c_silhouette_vals = silhouette_vals[y_km == c]
        c_silhouette_vals.sort()
        y_ax_upper += len(c_silhouette_vals)
        color = cm.jet(i / n_clusters)
        ax.barh(
            range(y_ax_lower, y_ax_upper),
            c_silhouette_vals,
            height=1.0,
            edgecolor="none",
            color=color,
        )
        yticks.append((y_ax_lower + y_ax_upper) / 2)
        y_ax_lower += len(c_silhouette_vals)
    
    ax.axvline(silhouette_avg, color="red", linestyle="--", label=f'Average: {silhouette_avg:.3f}')
    ax.set_yticks(yticks)
    ax.set_yticklabels(cluster_labels + 1)
    ax.set_ylabel("Cluster", fontsize=12)
    ax.set_xlabel("Silhouette coefficient", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    
    return fig

# Test silhouette analysis for different k values
print("\nCalculating silhouette coefficients for different k values...")

for k in [2, 3, 4, 5, 6]:
    print(f"\nk = {k}")
    kmeans = ScratchKMeans(n_clusters=k, n_init=10, max_iter=300, tol=1e-4, verbose=False)
    kmeans.fit(X)
    
    silhouette_vals = calculate_silhouette(X, kmeans.labels_, k)
    silhouette_avg = np.mean(silhouette_vals)
    
    print(f"  Average silhouette coefficient: {silhouette_avg:.4f}")
    print(f"  SSE: {kmeans.inertia_:.4f}")
    
    # Plot silhouette diagram
    cluster_labels = np.arange(k)
    fig = plot_silhouette(silhouette_vals, kmeans.labels_, cluster_labels, k, silhouette_avg,
                         title=f"Silhouette Analysis (k={k})")
    plt.savefig(f'plots/silhouette_k{k}_synthetic.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved to plots/silhouette_k{k}_synthetic.png")

print("\n" + "=" * 80)
print("Synthetic data analysis complete!")
print("=" * 80)

