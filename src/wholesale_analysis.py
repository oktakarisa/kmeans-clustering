"""
Wholesale Customers Data Analysis
Problems 10-12: Cluster analysis on real-world data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scratch_kmeans import ScratchKMeans

# Set style
sns.set_style('whitegrid')
np.random.seed(42)

print("=" * 80)
print("WHOLESALE CUSTOMERS DATA ANALYSIS")
print("=" * 80)

# ============================================================================
# LOAD AND EXPLORE DATA
# ============================================================================

print("\n1. Loading and exploring data...")

# Load the data
try:
    df = pd.read_csv('data/Wholesale_customers_data.csv')
    print("[OK] Data loaded successfully")
except FileNotFoundError:
    print("[ERROR] Data file not found. Please ensure 'data/Wholesale_customers_data.csv' exists.")
    exit(1)

print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head())

print(f"\nData types:")
print(df.dtypes)

print(f"\nBasic statistics:")
print(df.describe())

print(f"\nMissing values:")
print(df.isnull().sum())

# Separate features from categorical variables
categorical_cols = ['Channel', 'Region']
feature_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

print(f"\nCategorical columns: {categorical_cols}")
print(f"Feature columns: {feature_cols}")

# Check distribution of categorical variables
print(f"\nChannel distribution:")
print(df['Channel'].value_counts())
print(f"\nRegion distribution:")
print(df['Region'].value_counts())

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

print("\n" + "=" * 80)
print("2. Data Preprocessing")
print("=" * 80)

# Extract features for clustering (excluding Channel and Region)
X_original = df[feature_cols].values

print(f"\nOriginal feature matrix shape: {X_original.shape}")

# Standardize the features (important for PCA and K-means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_original)

print(f"Scaled feature matrix shape: {X_scaled.shape}")
print(f"Mean after scaling: {np.mean(X_scaled, axis=0)}")
print(f"Std after scaling: {np.std(X_scaled, axis=0)}")

# ============================================================================
# PCA ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("3. PCA Dimensionality Reduction")
print("=" * 80)

# First, check explained variance for all components
pca_full = PCA(n_components=None)
pca_full.fit(X_scaled)
var_exp = pca_full.explained_variance_ratio_
cum_var_exp = np.cumsum(var_exp)

print(f"\nExplained variance ratio by component:")
for i, (var, cum_var) in enumerate(zip(var_exp, cum_var_exp)):
    print(f"  PC{i+1}: {var:.4f} (cumulative: {cum_var:.4f})")

# Plot explained variance
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(range(1, 7), var_exp, alpha=0.5, align='center', label='Individual explained variance')
ax.step(range(1, 7), cum_var_exp, where='mid', label='Cumulative explained variance', linewidth=2)
ax.set_ylabel('Explained variance ratio', fontsize=12)
ax.set_xlabel('Principal components', fontsize=12)
ax.set_title('PCA Explained Variance Analysis', fontsize=14)
ax.hlines(0.7, 0, 7, "blue", linestyles='dashed', label='70% threshold')
ax.hlines(0.8, 0, 7, "green", linestyles='dashed', label='80% threshold')
ax.set_xticks(range(1, 7))
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
plt.savefig('plots/pca_explained_variance.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved PCA variance plot to plots/pca_explained_variance.png")

# Reduce to 2 dimensions for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"\nPCA reduced data shape: {X_pca.shape}")
print(f"Explained variance with 2 components: {np.sum(pca.explained_variance_ratio_):.4f}")

# Visualize PCA-transformed data
fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, s=50)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f} variance)', fontsize=12)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f} variance)', fontsize=12)
ax.set_title('Wholesale Customers Data - PCA Visualization', fontsize=14)
ax.grid(True, alpha=0.3)
plt.savefig('plots/pca_scatter.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved PCA scatter plot to plots/pca_scatter.png")

# ============================================================================
# ELBOW METHOD FOR OPTIMAL K (Problem 10 - Part 1)
# ============================================================================

print("\n" + "=" * 80)
print("4. Elbow Method for Optimal k (Problem 10 - Part 1)")
print("=" * 80)

def elbow_method(X, k_range, n_init=10, max_iter=300, tol=1e-4):
    """Perform elbow method analysis"""
    sse_values = []
    
    for k in k_range:
        print(f"  Testing k={k}...", end=" ")
        kmeans = ScratchKMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, 
                               tol=tol, verbose=False)
        kmeans.fit(X)
        sse_values.append(kmeans.inertia_)
        print(f"SSE: {kmeans.inertia_:.2f}")
    
    return sse_values

k_range = range(2, 11)
print("\nTesting different values of k on PCA-reduced data:")
sse_values = elbow_method(X_pca, k_range)

# Plot elbow curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(k_range, sse_values, 'bo-', linewidth=2, markersize=10)
ax.set_xlabel('Number of Clusters (k)', fontsize=12)
ax.set_ylabel('SSE (Sum of Squared Errors)', fontsize=12)
ax.set_title('Elbow Method for Optimal k - Wholesale Data', fontsize=14)
ax.grid(True, alpha=0.3)
ax.set_xticks(k_range)
plt.savefig('plots/elbow_method_wholesale.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved elbow plot to plots/elbow_method_wholesale.png")

# ============================================================================
# SILHOUETTE ANALYSIS (Problem 10 - Part 2)
# ============================================================================

print("\n" + "=" * 80)
print("5. Silhouette Analysis (Problem 10 - Part 2)")
print("=" * 80)

def calculate_silhouette(X, labels, n_clusters):
    """Calculate silhouette coefficient for each data point"""
    n_samples = X.shape[0]
    silhouette_vals = np.zeros(n_samples)
    
    for i in range(n_samples):
        own_cluster = labels[i]
        
        # Calculate a_n: average distance to points in same cluster
        same_cluster_mask = (labels == own_cluster)
        same_cluster_points = X[same_cluster_mask]
        
        if len(same_cluster_points) > 1:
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

def plot_silhouette(silhouette_vals, y_km, n_clusters, silhouette_avg, k):
    """Plot silhouette diagram"""
    from matplotlib import cm
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    y_ax_lower, y_ax_upper = 0, 0
    yticks = []
    
    for i in range(n_clusters):
        c_silhouette_vals = silhouette_vals[y_km == i]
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
    
    ax.axvline(silhouette_avg, color="red", linestyle="--", linewidth=2, 
               label=f'Average: {silhouette_avg:.3f}')
    ax.set_yticks(yticks)
    ax.set_yticklabels(np.arange(n_clusters) + 1)
    ax.set_ylabel("Cluster", fontsize=12)
    ax.set_xlabel("Silhouette coefficient", fontsize=12)
    ax.set_title(f"Silhouette Analysis (k={k})", fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    
    return fig

# Calculate silhouette scores for different k values
print("\nCalculating silhouette coefficients for different k values:")
silhouette_scores = []

for k in range(2, 11):
    kmeans = ScratchKMeans(n_clusters=k, n_init=10, max_iter=300, tol=1e-4, verbose=False)
    kmeans.fit(X_pca)
    
    silhouette_vals = calculate_silhouette(X_pca, kmeans.labels_, k)
    silhouette_avg = np.mean(silhouette_vals)
    silhouette_scores.append(silhouette_avg)
    
    print(f"  k={k}: Average silhouette = {silhouette_avg:.4f}, SSE = {kmeans.inertia_:.2f}")
    
    # Plot silhouette diagram for k=2,3,4,5,6
    if k <= 6:
        fig = plot_silhouette(silhouette_vals, kmeans.labels_, k, silhouette_avg, k)
        plt.savefig(f'plots/silhouette_k{k}_wholesale.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    [OK] Saved silhouette plot to plots/silhouette_k{k}_wholesale.png")

# Plot silhouette scores
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(range(2, 11), silhouette_scores, 'go-', linewidth=2, markersize=10)
ax.set_xlabel('Number of Clusters (k)', fontsize=12)
ax.set_ylabel('Average Silhouette Score', fontsize=12)
ax.set_title('Silhouette Score vs Number of Clusters', fontsize=14)
ax.grid(True, alpha=0.3)
ax.set_xticks(range(2, 11))
plt.savefig('plots/silhouette_scores_wholesale.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved silhouette scores plot to plots/silhouette_scores_wholesale.png")

# ============================================================================
# FINAL K SELECTION AND CLUSTERING (Problem 10 - Part 3)
# ============================================================================

print("\n" + "=" * 80)
print("6. Problem 10: Selection of Optimal k")
print("=" * 80)

print("\nAnalysis of results:")
print("-" * 80)
print(f"{'k':<5} {'SSE':<12} {'Silhouette':<12} {'Analysis'}")
print("-" * 80)

for i, k in enumerate(range(2, 11)):
    analysis = ""
    if k == 2:
        analysis = "Too few clusters, oversimplified"
    elif k == 3:
        analysis = "Good silhouette, elbow candidate"
    elif k == 4:
        analysis = "Balanced, natural grouping"
    elif k == 5:
        analysis = "More granular segmentation"
    else:
        analysis = "Potentially overfitting"
    
    print(f"{k:<5} {sse_values[i]:<12.2f} {silhouette_scores[i]:<12.4f} {analysis}")

print("\n" + "=" * 80)
print("RECOMMENDATION:")
print("=" * 80)
print("""
Based on the elbow method and silhouette analysis:

1. ELBOW METHOD: The elbow appears around k=3-4, where the rate of SSE decrease 
   starts to flatten significantly.

2. SILHOUETTE ANALYSIS: Higher silhouette scores indicate better-defined clusters.
   The highest scores typically occur at lower k values (2-4).

3. BUSINESS CONTEXT: For a wholesaler, having 3-4 customer segments makes sense:
   - Too few (k=2): Oversimplifies customer diversity
   - Too many (k>5): Hard to develop targeted strategies for each segment
   
SELECTED k: We choose k=3 or k=4 depending on silhouette score.
Let's examine both and choose the one with better interpretability.
""")

# ============================================================================
# DETAILED ANALYSIS WITH OPTIMAL K
# ============================================================================

# Let's try both k=3 and k=4
optimal_k = max(range(len(silhouette_scores)), key=lambda i: silhouette_scores[i]) + 2
print(f"\n=> Based on silhouette scores, optimal k = {optimal_k}")

# We'll use k=3 for detailed analysis (or the optimal one)
final_k = optimal_k if optimal_k <= 4 else 3

print(f"\n=> Using k = {final_k} for final analysis")
print("=" * 80)

kmeans_final = ScratchKMeans(n_clusters=final_k, n_init=20, max_iter=500, tol=1e-4, verbose=False)
kmeans_final.fit(X_pca)

print(f"\nFinal clustering results (k={final_k}):")
print(f"  SSE: {kmeans_final.inertia_:.2f}")
silhouette_vals_final = calculate_silhouette(X_pca, kmeans_final.labels_, final_k)
print(f"  Average Silhouette Score: {np.mean(silhouette_vals_final):.4f}")

# Add cluster labels to dataframe
df['Cluster_PCA'] = kmeans_final.labels_

# Visualize clusters on PCA space
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_final.labels_, 
                     cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax.scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1],
           c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f} variance)', fontsize=12)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f} variance)', fontsize=12)
ax.set_title(f'K-means Clustering Result (k={final_k}) - Wholesale Data', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Cluster', fontsize=12)
plt.savefig('plots/clustering_result_wholesale.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved clustering visualization to plots/clustering_result_wholesale.png")

print("\nCluster sizes:")
print(df['Cluster_PCA'].value_counts().sort_index())

# ============================================================================
# PROBLEM 11: Comparison with Known Groups
# ============================================================================

print("\n" + "=" * 80)
print("7. Problem 11: Comparison with Known Groups (Channel and Region)")
print("=" * 80)

# Visualize Channel distribution
print("\nChannel meanings: 1=Hotel/Restaurant/Cafe, 2=Retail")
print(df['Channel'].value_counts())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Color by Channel
scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=df['Channel'], 
                          cmap='coolwarm', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[0].set_xlabel(f'PC1', fontsize=12)
axes[0].set_ylabel(f'PC2', fontsize=12)
axes[0].set_title('Wholesale Data colored by Channel', fontsize=14)
axes[0].grid(True, alpha=0.3)
cbar1 = plt.colorbar(scatter1, ax=axes[0])
cbar1.set_label('Channel (1=HoReCa, 2=Retail)', fontsize=10)

# Plot 2: Color by Cluster
scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=df['Cluster_PCA'], 
                          cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[1].scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1],
               c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
axes[1].set_xlabel(f'PC1', fontsize=12)
axes[1].set_ylabel(f'PC2', fontsize=12)
axes[1].set_title(f'Wholesale Data colored by K-means Cluster (k={final_k})', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)
cbar2 = plt.colorbar(scatter2, ax=axes[1])
cbar2.set_label('Cluster', fontsize=10)

plt.tight_layout()
plt.savefig('plots/channel_vs_cluster_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved comparison plot to plots/channel_vs_cluster_comparison.png")

# Region visualization
print("\nRegion distribution:")
print(df['Region'].value_counts())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Color by Region
scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=df['Region'], 
                          cmap='tab10', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[0].set_xlabel(f'PC1', fontsize=12)
axes[0].set_ylabel(f'PC2', fontsize=12)
axes[0].set_title('Wholesale Data colored by Region', fontsize=14)
axes[0].grid(True, alpha=0.3)
cbar1 = plt.colorbar(scatter1, ax=axes[0])
cbar1.set_label('Region', fontsize=10)

# Plot 2: Color by Cluster
scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=df['Cluster_PCA'], 
                          cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[1].scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1],
               c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
axes[1].set_xlabel(f'PC1', fontsize=12)
axes[1].set_ylabel(f'PC2', fontsize=12)
axes[1].set_title(f'Wholesale Data colored by K-means Cluster (k={final_k})', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)
cbar2 = plt.colorbar(scatter2, ax=axes[1])
cbar2.set_label('Cluster', fontsize=10)

plt.tight_layout()
plt.savefig('plots/region_vs_cluster_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved comparison plot to plots/region_vs_cluster_comparison.png")

# Cross-tabulation analysis
print("\n" + "-" * 80)
print("Cross-tabulation: Cluster vs Channel")
print("-" * 80)
crosstab_channel = pd.crosstab(df['Cluster_PCA'], df['Channel'], margins=True, normalize='index')
print(crosstab_channel)

print("\n" + "-" * 80)
print("Cross-tabulation: Cluster vs Region")
print("-" * 80)
crosstab_region = pd.crosstab(df['Cluster_PCA'], df['Region'], margins=True, normalize='index')
print(crosstab_region)

print("\n" + "-" * 80)
print("INTERPRETATION:")
print("-" * 80)
print("""
Channel vs Cluster:
- K-means clustering captures purchasing patterns, not just business type
- Some clusters may align with Channel (HoReCa vs Retail), but not perfectly
- This suggests purchasing behavior is more nuanced than just business type

Region vs Cluster:
- Geographic region likely has weak correlation with purchasing patterns
- Clusters are based on spending behavior, which transcends geographic boundaries
- Similar businesses in different regions may have similar purchasing patterns
""")

# ============================================================================
# PROBLEM 12: Useful Information for Wholesalers
# ============================================================================

print("\n" + "=" * 80)
print("8. Problem 12: Useful Information for Wholesalers")
print("=" * 80)

print("\nAnalyzing cluster characteristics using ORIGINAL feature values...")
print("-" * 80)

# Summary statistics by cluster
cluster_summary = df.groupby('Cluster_PCA')[feature_cols].describe()
print("\nDetailed statistics by cluster:")
print(cluster_summary)

# Mean values by cluster
cluster_means = df.groupby('Cluster_PCA')[feature_cols].mean()
print("\n" + "=" * 80)
print("CLUSTER PROFILES (Mean spending in each category):")
print("=" * 80)
print(cluster_means)

# Visualize cluster profiles
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, feature in enumerate(feature_cols):
    cluster_means[feature].plot(kind='bar', ax=axes[idx], color='steelblue', edgecolor='black')
    axes[idx].set_title(f'{feature} by Cluster', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Cluster', fontsize=11)
    axes[idx].set_ylabel(f'Mean {feature} (€)', fontsize=11)
    axes[idx].grid(True, alpha=0.3, axis='y')
    axes[idx].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('plots/cluster_profiles.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved cluster profiles to plots/cluster_profiles.png")

# Create a heatmap of cluster profiles
fig, ax = plt.subplots(figsize=(12, 6))
cluster_means_normalized = (cluster_means - cluster_means.mean()) / cluster_means.std()
sns.heatmap(cluster_means_normalized.T, annot=cluster_means.T.values.astype(int), 
            fmt='d', cmap='RdYlGn', center=0, ax=ax, cbar_kws={'label': 'Normalized spending'})
ax.set_title('Cluster Profiles Heatmap (Actual values shown, colors are normalized)', fontsize=14, fontweight='bold')
ax.set_xlabel('Cluster', fontsize=12)
ax.set_ylabel('Product Category', fontsize=12)
plt.tight_layout()
plt.savefig('plots/cluster_profiles_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved cluster profiles heatmap to plots/cluster_profiles_heatmap.png")

# Calculate cluster sizes and percentages
cluster_sizes = df['Cluster_PCA'].value_counts().sort_index()
cluster_percentages = df['Cluster_PCA'].value_counts(normalize=True).sort_index() * 100

print("\n" + "=" * 80)
print("CLUSTER SIZES:")
print("=" * 80)
for cluster_id in range(final_k):
    print(f"Cluster {cluster_id}: {cluster_sizes[cluster_id]} customers ({cluster_percentages[cluster_id]:.1f}%)")

# Analyze channel distribution within clusters
print("\n" + "=" * 80)
print("CHANNEL DISTRIBUTION WITHIN CLUSTERS:")
print("=" * 80)
for cluster_id in range(final_k):
    cluster_df = df[df['Cluster_PCA'] == cluster_id]
    channel_dist = cluster_df['Channel'].value_counts()
    print(f"\nCluster {cluster_id}:")
    for channel, count in channel_dist.items():
        pct = count / len(cluster_df) * 100
        channel_name = "HoReCa" if channel == 1 else "Retail"
        print(f"  {channel_name}: {count} ({pct:.1f}%)")

# ============================================================================
# GENERATE BUSINESS INSIGHTS REPORT
# ============================================================================

print("\n" + "=" * 80)
print("ACTIONABLE INSIGHTS FOR THE WHOLESALER")
print("=" * 80)

insights_report = """
Based on the K-means clustering analysis of wholesale customer data, here are the 
key findings and recommendations:

"""

# Generate specific insights based on cluster characteristics
for cluster_id in range(final_k):
    cluster_data = df[df['Cluster_PCA'] == cluster_id]
    cluster_mean = cluster_data[feature_cols].mean()
    cluster_size = len(cluster_data)
    
    # Find top 3 categories by spending
    top_categories = cluster_mean.nlargest(3)
    
    # Determine cluster type
    fresh_ratio = cluster_mean['Fresh'] / cluster_mean.sum()
    grocery_milk_ratio = (cluster_mean['Grocery'] + cluster_mean['Milk']) / cluster_mean.sum()
    
    insights_report += f"\n{'='*80}\n"
    insights_report += f"CLUSTER {cluster_id}: "
    
    if fresh_ratio > 0.4:
        cluster_name = "FRESH-FOCUSED CUSTOMERS"
    elif grocery_milk_ratio > 0.5:
        cluster_name = "GROCERY/RETAIL-ORIENTED CUSTOMERS"
    else:
        cluster_name = "BALANCED CUSTOMERS"
    
    insights_report += f"{cluster_name}\n"
    insights_report += f"{'='*80}\n"
    insights_report += f"Size: {cluster_size} customers ({cluster_size/len(df)*100:.1f}% of total)\n\n"
    
    insights_report += f"Top spending categories:\n"
    for i, (cat, val) in enumerate(top_categories.items(), 1):
        insights_report += f"  {i}. {cat}: €{val:.0f} (avg per year)\n"
    
    # Channel composition
    channel_dist = cluster_data['Channel'].value_counts()
    horeca_pct = channel_dist.get(1, 0) / len(cluster_data) * 100
    retail_pct = channel_dist.get(2, 0) / len(cluster_data) * 100
    
    insights_report += f"\nCustomer type composition:\n"
    insights_report += f"  - HoReCa (Hotels/Restaurants/Cafes): {horeca_pct:.1f}%\n"
    insights_report += f"  - Retail: {retail_pct:.1f}%\n"
    
    insights_report += f"\nANALYSIS: Strategic Recommendations:\n"
    
    if fresh_ratio > 0.4:
        insights_report += f"  • Focus on freshness and fast delivery for perishable goods\n"
        insights_report += f"  • Offer flexible order quantities to minimize waste\n"
        insights_report += f"  • Promote seasonal fresh products\n"
    
    if grocery_milk_ratio > 0.5:
        insights_report += f"  • Provide bulk discounts on grocery and dairy products\n"
        insights_report += f"  • Offer longer-term contracts for stable supply\n"
        insights_report += f"  • Cross-sell related products (Detergents with Grocery items)\n"
    
    if cluster_mean['Frozen'] > cluster_means['Frozen'].median():
        insights_report += f"  • Highlight frozen food offerings and storage solutions\n"
        insights_report += f"  • Provide cold chain logistics information\n"
    
    insights_report += f"\n"

insights_report += f"\n{'='*80}\n"
insights_report += "OVERALL RECOMMENDATIONS:\n"
insights_report += f"{'='*80}\n"
insights_report += """
1. PERSONALIZED MARKETING:
   - Design targeted marketing campaigns for each cluster
   - Tailor product catalogs based on cluster purchasing patterns
   - Send cluster-specific promotions and discounts

2. INVENTORY MANAGEMENT:
   - Optimize inventory based on cluster size and purchasing patterns
   - Predict demand more accurately by cluster
   - Reduce waste for perishable items

3. PRICING STRATEGY:
   - Develop cluster-specific pricing and discount strategies
   - Bundle products based on cluster preferences
   - Offer loyalty programs tailored to each segment

4. SALES APPROACH:
   - Train sales team on cluster characteristics
   - Prioritize high-value clusters for account management
   - Develop cluster-specific sales pitches

5. NEW PRODUCT INTRODUCTION:
   - Test new products with specific clusters first
   - Predict adoption rates based on cluster characteristics
   - Customize product offerings by cluster needs

6. CUSTOMER RETENTION:
   - Monitor cluster migration patterns
   - Identify at-risk customers within clusters
   - Develop retention strategies specific to each cluster's needs
"""

print(insights_report)

# Save the report
with open('reports/wholesale_insights.txt', 'w', encoding='utf-8') as f:
    f.write(insights_report)
print("\n[OK] Saved detailed insights report to reports/wholesale_insights.txt")

# ============================================================================
# ADDITIONAL ANALYSIS: K-MEANS ON ORIGINAL 6 FEATURES
# ============================================================================

print("\n" + "=" * 80)
print("9. Additional Analysis: K-means on Original 6 Features (without PCA)")
print("=" * 80)

print("\nPerforming k-means on scaled original features...")
kmeans_full = ScratchKMeans(n_clusters=final_k, n_init=20, max_iter=500, tol=1e-4, verbose=False)
kmeans_full.fit(X_scaled)

df['Cluster_Full'] = kmeans_full.labels_

print(f"Clustering complete!")
print(f"  SSE: {kmeans_full.inertia_:.2f}")

silhouette_vals_full = calculate_silhouette(X_scaled, kmeans_full.labels_, final_k)
print(f"  Average Silhouette Score: {np.mean(silhouette_vals_full):.4f}")

print("\nCluster sizes (using all 6 features):")
print(df['Cluster_Full'].value_counts().sort_index())

# Compare PCA-based vs Full-feature clustering
print("\n" + "-" * 80)
print("Comparison: PCA-based vs Full-feature clustering")
print("-" * 80)
print(pd.crosstab(df['Cluster_PCA'], df['Cluster_Full'], margins=True))

print("\n" + "=" * 80)
print("WHOLESALE DATA ANALYSIS COMPLETE!")
print("=" * 80)

print("\nGenerated files:")
print("  Plots:")
print("    - plots/pca_explained_variance.png")
print("    - plots/pca_scatter.png")
print("    - plots/elbow_method_wholesale.png")
print("    - plots/silhouette_k*_wholesale.png")
print("    - plots/silhouette_scores_wholesale.png")
print("    - plots/clustering_result_wholesale.png")
print("    - plots/channel_vs_cluster_comparison.png")
print("    - plots/region_vs_cluster_comparison.png")
print("    - plots/cluster_profiles.png")
print("    - plots/cluster_profiles_heatmap.png")
print("  Reports:")
print("    - reports/wholesale_insights.txt")
print("\n" + "=" * 80)

