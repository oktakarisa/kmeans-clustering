"""
Advanced Clustering Analysis
Problems 13-14: DBSCAN, t-SNE, and LLE
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from scratch_kmeans import ScratchKMeans

np.random.seed(42)
sns.set_style('whitegrid')

print("=" * 80)
print("ADVANCED CLUSTERING ANALYSIS")
print("Problems 13-14: DBSCAN, t-SNE, and LLE")
print("=" * 80)

# ============================================================================
# PROBLEM 13: Investigation of Other Methods
# ============================================================================

print("\n" + "=" * 80)
print("PROBLEM 13: Investigation of Other Methods")
print("=" * 80)

investigation_report = """

COMPARISON OF CLUSTERING AND DIMENSIONALITY REDUCTION METHODS

===============================================================================
1. DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
===============================================================================

OVERVIEW:
DBSCAN is a density-based clustering algorithm that groups together points that
are closely packed together, marking points in low-density regions as outliers.

ADVANTAGES:
  + Does NOT require specifying the number of clusters beforehand
  + Can find arbitrarily shaped clusters (not limited to spherical like K-means)
  + Robust to outliers - identifies and labels them as noise
  + Works well with clusters of different densities
  + Only requires two parameters: eps (neighborhood radius) and min_samples
  + Does not force every point into a cluster (unlike K-means)
  + More natural for real-world data with irregular cluster shapes

DISADVANTAGES:
  - Sensitive to parameter selection (eps and min_samples)
  - Struggles with clusters of varying densities
  - Not entirely deterministic (border points might vary)
  - Computationally expensive for large datasets (O(n log n) with indexing)
  - Difficult to use on high-dimensional data (curse of dimensionality)
  - No built-in prediction method for new data points
  - Performance degrades with high-dimensional data

KEY PARAMETERS:
  * eps (epsilon): Maximum distance between two points to be considered neighbors
  * min_samples: Minimum number of points to form a dense region (cluster)

WHEN TO USE:
  - When you don't know the number of clusters
  - When clusters have arbitrary shapes
  - When you need to identify outliers
  - When clusters have similar density
  - Spatial data analysis, anomaly detection

-------------------------------------------------------------------------------
2. t-SNE (t-Distributed Stochastic Neighbor Embedding)
-------------------------------------------------------------------------------

OVERVIEW:
t-SNE is a nonlinear dimensionality reduction technique particularly well-suited
for visualizing high-dimensional data in 2D or 3D space. It preserves local
structure and reveals clusters at multiple scales.

ADVANTAGES:
  + Excellent for visualization - creates very clear cluster separation
  + Preserves local structure (nearby points stay nearby)
  + Can reveal complex, non-linear relationships in data
  + Works well for clustering visualization
  + Can capture multi-scale structure with different perplexity values
  + Often produces more interpretable visualizations than PCA
  + Effective for high-dimensional data visualization

DISADVANTAGES:
  - Computationally expensive O(n^2) - slow for large datasets
  - Non-deterministic (different runs give different results)
  - Does NOT preserve global structure (distances between distant points)
  - Cannot transform new data (no inverse transform like PCA)
  - Difficult to interpret axes (no physical meaning unlike PCA)
  - Sensitive to hyperparameters (perplexity, learning rate)
  - Cluster sizes in visualization may not reflect actual sizes
  - Should not be used for preprocessing before clustering

KEY PARAMETERS:
  * perplexity: Balance between local and global aspects (typically 5-50)
  * max_iter: Number of iterations (typically 1000+)
  * learning_rate: Step size for gradient descent

WHEN TO USE:
  - Primary use: VISUALIZATION of high-dimensional data
  - Exploratory data analysis
  - When you need to understand cluster structure visually
  - NOT recommended for: preprocessing for ML algorithms

-------------------------------------------------------------------------------
3. LLE (Locally Linear Embedding)
-------------------------------------------------------------------------------

OVERVIEW:
LLE is a nonlinear dimensionality reduction technique that preserves local
relationships by representing each point as a linear combination of its neighbors.

ADVANTAGES:
  + Preserves local structure and neighborhood relationships
  + Can capture non-linear manifold structure
  + Computationally less expensive than t-SNE
  + Has a global optimization objective (closed-form solution)
  + Can find low-dimensional representation of complex data
  + Works well when data lies on a smooth manifold
  + Deterministic (same results each run)

DISADVANTAGES:
  - Sensitive to number of neighbors parameter
  - Can be unstable with noise in the data
  - May fail if manifold is not uniformly sampled
  - Cannot transform new data points (no out-of-sample extension)
  - Requires careful parameter tuning
  - May produce clustering artifacts in visualization
  - Less popular than t-SNE for visualization
  - Can struggle with holes in the manifold

KEY PARAMETERS:
  * n_neighbors: Number of neighbors to consider for each point
  * n_components: Number of dimensions in output

WHEN TO USE:
  - When data lies on a smooth, well-sampled manifold
  - As an alternative to PCA for non-linear data
  - When you need faster computation than t-SNE
  - When deterministic results are important

===============================================================================
COMPARATIVE SUMMARY
===============================================================================

+-------------+-----------+----------+----------+-------------+
| Method      | Type      | Speed    | Global   | Best For    |
|             |           |          | Structure|             |
+-------------+-----------+----------+----------+-------------+
| K-means     | Clustering| Fast     | No       | Spherical   |
|             |           |          |          | clusters    |
+-------------+-----------+----------+----------+-------------+
| DBSCAN      | Clustering| Medium   | Partial  | Arbitrary   |
|             |           |          |          | shapes      |
+-------------+-----------+----------+----------+-------------+
| PCA         | Dim.      | Fast     | Yes      | Linear      |
|             | Reduction |          |          | relationships|
+-------------+-----------+----------+----------+-------------+
| t-SNE       | Dim.      | Slow     | No       | Visualization|
|             | Reduction |          |          |             |
+-------------+-----------+----------+----------+-------------+
| LLE         | Dim.      | Medium   | Partial  | Manifold    |
|             | Reduction |          |          | learning    |
+-------------+-----------+----------+----------+-------------+

RECOMMENDATIONS:
  * Use PCA for: Fast, interpretable dimensionality reduction
  * Use t-SNE for: High-quality visualization only
  * Use LLE for: Non-linear manifold learning with speed requirements
  * Use K-means for: Fast clustering with known k, spherical clusters
  * Use DBSCAN for: Unknown k, arbitrary shapes, outlier detection

"""

print(investigation_report)

# Save the investigation report
with open('reports/method_comparison.txt', 'w', encoding='utf-8') as f:
    f.write(investigation_report)
print("[OK] Saved method comparison report to reports/method_comparison.txt")

# ============================================================================
# PROBLEM 14: Use of t-SNE and DBSCAN
# ============================================================================

print("\n" + "=" * 80)
print("PROBLEM 14: Use of t-SNE and DBSCAN")
print("=" * 80)

# Load data
print("\n1. Loading wholesale customers data...")
df = pd.read_csv('data/Wholesale_customers_data.csv')
print(f"[OK] Data loaded: {df.shape}")

# Prepare data
feature_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']
X_original = df[feature_cols].values

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_original)
print(f"[OK] Data standardized")

# ============================================================================
# PCA for comparison (already done in wholesale_analysis, but repeat here)
# ============================================================================

print("\n" + "-" * 80)
print("2. PCA Dimensionality Reduction (for comparison)")
print("-" * 80)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"[OK] PCA complete: {X_pca.shape}")
print(f"  Explained variance: {np.sum(pca.explained_variance_ratio_):.4f}")

# ============================================================================
# t-SNE Dimensionality Reduction
# ============================================================================

print("\n" + "-" * 80)
print("3. t-SNE Dimensionality Reduction")
print("-" * 80)

print("\nNote: t-SNE is computationally expensive and non-deterministic")
print("Testing different perplexity values...")

perplexity_values = [5, 30, 50]
tsne_results = {}

for perplexity in perplexity_values:
    print(f"\n  Testing perplexity={perplexity}...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=1000,
        random_state=42,
        verbose=0
    )
    X_tsne = tsne.fit_transform(X_scaled)
    tsne_results[perplexity] = X_tsne
    print(f"    [OK] Complete")

# Visualize t-SNE results with different perplexities
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (perplexity, X_tsne) in enumerate(tsne_results.items()):
    axes[idx].scatter(X_tsne[:, 0], X_tsne[:, 1], alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    axes[idx].set_title(f't-SNE (perplexity={perplexity})', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('t-SNE 1', fontsize=11)
    axes[idx].set_ylabel('t-SNE 2', fontsize=11)
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/tsne_perplexity_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved t-SNE perplexity comparison to plots/tsne_perplexity_comparison.png")

# Use perplexity=30 for further analysis (most common choice)
X_tsne = tsne_results[30]
print(f"\n-> Using perplexity=30 for further analysis")

# ============================================================================
# DBSCAN Parameter Tuning
# ============================================================================

print("\n" + "-" * 80)
print("4. DBSCAN Parameter Tuning")
print("-" * 80)

print("\nFinding optimal eps using k-distance plot...")

def plot_k_distance(X, k=4):
    """
    Plot k-distance graph to help choose eps parameter
    The 'elbow' in this plot suggests a good eps value
    """
    # Calculate k-nearest neighbors
    neighbors = NearestNeighbors(n_neighbors=k)
    neighbors.fit(X)
    distances, indices = neighbors.kneighbors(X)
    
    # Sort distances
    distances = np.sort(distances[:, k-1], axis=0)
    
    return distances

# Calculate k-distance for both PCA and t-SNE
k_dist_pca = plot_k_distance(X_pca, k=4)
k_dist_tsne = plot_k_distance(X_tsne, k=4)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].plot(k_dist_pca, linewidth=1)
axes[0].set_title('K-distance Plot for PCA (k=4)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Data Points (sorted)', fontsize=11)
axes[0].set_ylabel('4-th Nearest Neighbor Distance', fontsize=11)
axes[0].grid(True, alpha=0.3)
axes[0].axhline(y=np.percentile(k_dist_pca, 90), color='r', linestyle='--', label='90th percentile')
axes[0].legend()

axes[1].plot(k_dist_tsne, linewidth=1)
axes[1].set_title('K-distance Plot for t-SNE (k=4)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Data Points (sorted)', fontsize=11)
axes[1].set_ylabel('4-th Nearest Neighbor Distance', fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].axhline(y=np.percentile(k_dist_tsne, 90), color='r', linestyle='--', label='90th percentile')
axes[1].legend()

plt.tight_layout()
plt.savefig('plots/k_distance_plots.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved k-distance plots to plots/k_distance_plots.png")

# Suggest eps values based on k-distance plots
eps_pca = np.percentile(k_dist_pca, 95)
eps_tsne = np.percentile(k_dist_tsne, 95)

print(f"\nSuggested eps values:")
print(f"  PCA: {eps_pca:.3f}")
print(f"  t-SNE: {eps_tsne:.3f}")

# Test different eps values for DBSCAN
print("\n" + "-" * 80)
print("5. DBSCAN on PCA-reduced data")
print("-" * 80)

eps_values_pca = [0.3, 0.5, 0.7, 1.0]
print(f"\nTesting eps values: {eps_values_pca}")

dbscan_results_pca = {}

for eps in eps_values_pca:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    labels = dbscan.fit_predict(X_pca)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    dbscan_results_pca[eps] = labels
    
    print(f"\n  eps={eps}:")
    print(f"    Clusters: {n_clusters}")
    print(f"    Noise points: {n_noise} ({n_noise/len(labels)*100:.1f}%)")
    print(f"    Cluster sizes: {np.bincount(labels[labels >= 0])}")

# Visualize DBSCAN results on PCA
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.ravel()

for idx, (eps, labels) in enumerate(dbscan_results_pca.items()):
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    # Create color map
    unique_labels = set(labels)
    colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors):
        if label == -1:
            # Noise points in black
            color = 'black'
            marker = 'x'
            size = 20
            alpha = 0.5
        else:
            marker = 'o'
            size = 50
            alpha = 0.6
        
        mask = (labels == label)
        axes[idx].scatter(X_pca[mask, 0], X_pca[mask, 1], 
                         c=[color], marker=marker, s=size, alpha=alpha,
                         edgecolors='black', linewidth=0.5)
    
    axes[idx].set_title(f'DBSCAN on PCA (eps={eps}, clusters={n_clusters}, noise={n_noise})', 
                       fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('PC1', fontsize=10)
    axes[idx].set_ylabel('PC2', fontsize=10)
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/dbscan_pca_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved DBSCAN on PCA results to plots/dbscan_pca_comparison.png")

# ============================================================================
# DBSCAN on t-SNE
# ============================================================================

print("\n" + "-" * 80)
print("6. DBSCAN on t-SNE-reduced data")
print("-" * 80)

eps_values_tsne = [1.0, 1.5, 2.0, 2.5]
print(f"\nTesting eps values: {eps_values_tsne}")

dbscan_results_tsne = {}

for eps in eps_values_tsne:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    labels = dbscan.fit_predict(X_tsne)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    dbscan_results_tsne[eps] = labels
    
    print(f"\n  eps={eps}:")
    print(f"    Clusters: {n_clusters}")
    print(f"    Noise points: {n_noise} ({n_noise/len(labels)*100:.1f}%)")
    if n_clusters > 0:
        print(f"    Cluster sizes: {np.bincount(labels[labels >= 0])}")

# Visualize DBSCAN results on t-SNE
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.ravel()

for idx, (eps, labels) in enumerate(dbscan_results_tsne.items()):
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    # Create color map
    unique_labels = set(labels)
    colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors):
        if label == -1:
            # Noise points in black
            color = 'black'
            marker = 'x'
            size = 20
            alpha = 0.5
        else:
            marker = 'o'
            size = 50
            alpha = 0.6
        
        mask = (labels == label)
        axes[idx].scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                         c=[color], marker=marker, s=size, alpha=alpha,
                         edgecolors='black', linewidth=0.5)
    
    axes[idx].set_title(f'DBSCAN on t-SNE (eps={eps}, clusters={n_clusters}, noise={n_noise})', 
                       fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('t-SNE 1', fontsize=10)
    axes[idx].set_ylabel('t-SNE 2', fontsize=10)
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/dbscan_tsne_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved DBSCAN on t-SNE results to plots/dbscan_tsne_comparison.png")

# ============================================================================
# Comparison: PCA+K-means vs t-SNE+DBSCAN
# ============================================================================

print("\n" + "=" * 80)
print("7. Comprehensive Comparison: PCA+K-means vs t-SNE+DBSCAN")
print("=" * 80)

# Run K-means on PCA data (k=3 as determined earlier)
print("\nRunning K-means on PCA data (k=3)...")
kmeans_pca = ScratchKMeans(n_clusters=3, n_init=20, max_iter=500, tol=1e-4, verbose=False)
kmeans_pca.fit(X_pca)
print(f"[OK] K-means complete: SSE = {kmeans_pca.inertia_:.2f}")

# Run K-means on t-SNE data (k=3)
print("\nRunning K-means on t-SNE data (k=3)...")
kmeans_tsne = ScratchKMeans(n_clusters=3, n_init=20, max_iter=500, tol=1e-4, verbose=False)
kmeans_tsne.fit(X_tsne)
print(f"[OK] K-means complete: SSE = {kmeans_tsne.inertia_:.2f}")

# Select best DBSCAN results (eps that gives reasonable number of clusters)
# From PCA: choose eps that gives 3-4 clusters
best_eps_pca = 0.5  # Adjust based on results
dbscan_pca_labels = dbscan_results_pca[best_eps_pca]

# From t-SNE: choose eps that gives 3-4 clusters
best_eps_tsne = 2.0  # Adjust based on results
dbscan_tsne_labels = dbscan_results_tsne[best_eps_tsne]

print(f"\nSelected configurations for comparison:")
print(f"  DBSCAN on PCA: eps={best_eps_pca}")
print(f"  DBSCAN on t-SNE: eps={best_eps_tsne}")

# Create comprehensive comparison visualization
fig = plt.figure(figsize=(16, 12))

# Row 1: PCA
ax1 = plt.subplot(2, 2, 1)
scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_pca.labels_, 
                       cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax1.scatter(kmeans_pca.cluster_centers_[:, 0], kmeans_pca.cluster_centers_[:, 1],
           c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
ax1.set_title('PCA + K-means (k=3)', fontsize=12, fontweight='bold')
ax1.set_xlabel('PC1', fontsize=11)
ax1.set_ylabel('PC2', fontsize=11)
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.colorbar(scatter1, ax=ax1, label='Cluster')

ax2 = plt.subplot(2, 2, 2)
unique_labels = set(dbscan_pca_labels)
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
for label, color in zip(unique_labels, colors):
    if label == -1:
        color = 'black'
        marker = 'x'
    else:
        marker = 'o'
    mask = (dbscan_pca_labels == label)
    ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[color], marker=marker,
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax2.set_title(f'PCA + DBSCAN (eps={best_eps_pca})', fontsize=12, fontweight='bold')
ax2.set_xlabel('PC1', fontsize=11)
ax2.set_ylabel('PC2', fontsize=11)
ax2.grid(True, alpha=0.3)

# Row 2: t-SNE
ax3 = plt.subplot(2, 2, 3)
scatter3 = ax3.scatter(X_tsne[:, 0], X_tsne[:, 1], c=kmeans_tsne.labels_, 
                       cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax3.scatter(kmeans_tsne.cluster_centers_[:, 0], kmeans_tsne.cluster_centers_[:, 1],
           c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
ax3.set_title('t-SNE + K-means (k=3)', fontsize=12, fontweight='bold')
ax3.set_xlabel('t-SNE 1', fontsize=11)
ax3.set_ylabel('t-SNE 2', fontsize=11)
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.colorbar(scatter3, ax=ax3, label='Cluster')

ax4 = plt.subplot(2, 2, 4)
unique_labels = set(dbscan_tsne_labels)
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
for label, color in zip(unique_labels, colors):
    if label == -1:
        color = 'black'
        marker = 'x'
    else:
        marker = 'o'
    mask = (dbscan_tsne_labels == label)
    ax4.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[color], marker=marker,
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax4.set_title(f't-SNE + DBSCAN (eps={best_eps_tsne})', fontsize=12, fontweight='bold')
ax4.set_xlabel('t-SNE 1', fontsize=11)
ax4.set_ylabel('t-SNE 2', fontsize=11)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/comprehensive_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved comprehensive comparison to plots/comprehensive_comparison.png")

# ============================================================================
# Quantitative Comparison
# ============================================================================

print("\n" + "=" * 80)
print("8. Quantitative Comparison")
print("=" * 80)

comparison_report = f"""

COMPREHENSIVE COMPARISON: PCA+K-means vs t-SNE+DBSCAN

{"="*80}
1. PCA + K-means (k=3)
{"="*80}
  * Dimensionality Reduction: PCA
  * Explained Variance: {np.sum(pca.explained_variance_ratio_):.4f}
  * Clustering: K-means
  * Number of Clusters: 3
  * SSE: {kmeans_pca.inertia_:.2f}
  * Cluster Sizes: {np.bincount(kmeans_pca.labels_)}
  
  Characteristics:
    + Fast computation
    + Interpretable principal components
    + Deterministic results
    + Global structure preserved
    + Easy to apply to new data
    - Assumes linear relationships
    - May miss complex patterns
    - Forces spherical clusters

{"="*80}
2. PCA + DBSCAN (eps={best_eps_pca})
{"="*80}
  * Dimensionality Reduction: PCA
  * Clustering: DBSCAN
  * Number of Clusters: {len(set(dbscan_pca_labels)) - (1 if -1 in dbscan_pca_labels else 0)}
  * Noise Points: {list(dbscan_pca_labels).count(-1)} ({list(dbscan_pca_labels).count(-1)/len(dbscan_pca_labels)*100:.1f}%)
  * Cluster Sizes: {np.bincount(dbscan_pca_labels[dbscan_pca_labels >= 0]) if len(dbscan_pca_labels[dbscan_pca_labels >= 0]) > 0 else 'N/A'}
  
  Characteristics:
    + Can find arbitrary shapes
    + Identifies outliers
    + No need to specify k
    + Fast dimensionality reduction
    - Sensitive to eps parameter
    - May label many points as noise

{"="*80}
3. t-SNE + K-means (k=3)
{"="*80}
  * Dimensionality Reduction: t-SNE (perplexity=30)
  * Clustering: K-means
  * Number of Clusters: 3
  * SSE: {kmeans_tsne.inertia_:.2f}
  * Cluster Sizes: {np.bincount(kmeans_tsne.labels_)}
  
  Characteristics:
    + Better visual separation
    + Captures non-linear relationships
    + Clear cluster boundaries
    - Slow computation
    - Non-deterministic
    - Cannot transform new data
    - Axes not interpretable
    - Local structure focus may miss global patterns

{"="*80}
4. t-SNE + DBSCAN (eps={best_eps_tsne})
{"="*80}
  * Dimensionality Reduction: t-SNE (perplexity=30)
  * Clustering: DBSCAN
  * Number of Clusters: {len(set(dbscan_tsne_labels)) - (1 if -1 in dbscan_tsne_labels else 0)}
  * Noise Points: {list(dbscan_tsne_labels).count(-1)} ({list(dbscan_tsne_labels).count(-1)/len(dbscan_tsne_labels)*100:.1f}%)
  * Cluster Sizes: {np.bincount(dbscan_tsne_labels[dbscan_tsne_labels >= 0]) if len(dbscan_tsne_labels[dbscan_tsne_labels >= 0]) > 0 else 'N/A'}
  
  Characteristics:
    + Can discover complex cluster shapes
    + Excellent visualization
    + Identifies outliers naturally
    - Computationally expensive
    - Non-deterministic
    - Difficult to tune parameters
    - Cannot apply to new data
    - t-SNE emphasizes local structure (may create artificial clusters)

{"="*80}
RECOMMENDATIONS
{"="*80}

For PRODUCTION/DEPLOYMENT:
  -> Use PCA + K-means
  Reason: Fast, deterministic, can transform new data, interpretable

For EXPLORATORY ANALYSIS:
  -> Use t-SNE + K-means or DBSCAN
  Reason: Better visualization, can reveal hidden patterns

For OUTLIER DETECTION:
  -> Use DBSCAN (on PCA or t-SNE)
  Reason: Naturally identifies outliers

For BUSINESS REPORTING:
  -> Use PCA + K-means
  Reason: Reproducible, interpretable components, easy to explain

IMPORTANT NOTES:
  * t-SNE should primarily be used for VISUALIZATION, not preprocessing
  * DBSCAN requires careful parameter tuning
  * For this wholesale data, PCA + K-means provides good balance
  * t-SNE may create artificial cluster separation not present in data

{"="*80}
"""

print(comparison_report)

# Save the comparison report
with open('reports/advanced_comparison.txt', 'w', encoding='utf-8') as f:
    f.write(comparison_report)
print("\n[OK] Saved advanced comparison report to reports/advanced_comparison.txt")

print("\n" + "=" * 80)
print("ADVANCED ANALYSIS COMPLETE!")
print("=" * 80)

print("\nGenerated files:")
print("  Reports:")
print("    - reports/method_comparison.txt")
print("    - reports/advanced_comparison.txt")
print("  Plots:")
print("    - plots/tsne_perplexity_comparison.png")
print("    - plots/k_distance_plots.png")
print("    - plots/dbscan_pca_comparison.png")
print("    - plots/dbscan_tsne_comparison.png")
print("    - plots/comprehensive_comparison.png")
print("\n" + "=" * 80)

