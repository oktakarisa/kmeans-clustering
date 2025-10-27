# K-means Clustering Assignment - Complete Implementation

This repository contains a comprehensive implementation of K-means clustering from scratch, along with extensive cluster analysis on real-world data.

## 📋 Assignment Overview

This assignment covers:
- **Problems 1-7**: K-means implementation from scratch
- **Problem 8**: Elbow method for optimal k selection
- **Problem 9**: Silhouette analysis
- **Problems 10-12**: Wholesale customers data analysis
- **Problems 13-14**: Advanced methods (t-SNE, DBSCAN, LLE)

## 🗂️ Project Structure

```
kmeans-clustering/
├── k-means_cluster.ipynb      # 📓 Jupyter Notebook with ALL 14 problems
├── src/
│   ├── scratch_kmeans.py      # Core K-means implementation (Problems 1-7)
│   ├── kmeans_assignment.py   # Testing on synthetic data (Problems 1-9)
│   ├── wholesale_analysis.py  # Wholesale data analysis (Problems 10-12)
│   ├── advanced_analysis.py   # Advanced methods (Problems 13-14)
│   ├── main.py                # Main script to run everything
│   └── download_data.py       # Script to download dataset
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── .gitignore                 # Git ignore rules
├── data/                      # Dataset storage
│   └── Wholesale_customers_data.csv
├── plots/                     # Generated visualizations
└── reports/                   # Generated text reports
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data (if not already done)

```bash
python src/download_data.py
```

### 3. Explore the Assignment

**🎯 RECOMMENDED: Use the Jupyter Notebook**
```bash
jupyter notebook k-means_cluster.ipynb
```

The notebook contains:
- ✅ All 14 problems in one place
- ✅ Interactive code cells
- ✅ Detailed explanations and visualizations
- ✅ Step-by-step walkthrough

**Alternative: Run Python Scripts**

**Option A: Run everything at once**
```bash
python src/main.py
```

**Option B: Run individual parts**
```bash
# Part 1: Test K-means on synthetic data
python src/kmeans_assignment.py

# Part 2: Wholesale customers analysis
python src/wholesale_analysis.py

# Part 3: Advanced analysis (t-SNE, DBSCAN)
python src/advanced_analysis.py
```

## 📊 Implementation Details

### Problems 1-7: K-means from Scratch

The `ScratchKMeans` class implements K-means clustering using only NumPy:

- **Problem 1**: Random initialization of cluster centers
- **Problem 2**: SSE (Sum of Squared Errors) calculation
- **Problem 3**: Assignment of points to nearest cluster
- **Problem 4**: Update centers to centroids
- **Problem 5**: Iterative optimization with convergence criteria
- **Problem 6**: Multiple random initializations
- **Problem 7**: Prediction for new data points

**Key Features:**
- Convergence based on center shift tolerance
- Multiple initializations to avoid local minima
- Verbose mode for debugging
- Compatible with scikit-learn API (`.fit()`, `.predict()`)

### Problem 8: Elbow Method

Implements the elbow method to determine optimal number of clusters by plotting SSE vs k.

**Output:**
- `plots/elbow_method_synthetic.png`
- `plots/elbow_method_wholesale.png`

### Problem 9: Silhouette Analysis

Calculates silhouette coefficients for each data point to evaluate cluster quality.

**Formula:**
```
s_n = (b_n - a_n) / max(a_n, b_n)
```
where:
- `a_n`: average distance to points in same cluster (cohesion)
- `b_n`: average distance to points in nearest other cluster (separation)

**Output:**
- `plots/silhouette_k*_synthetic.png`
- `plots/silhouette_k*_wholesale.png`

### Problems 10-12: Wholesale Customers Analysis

Analyzes purchasing patterns of wholesale customers using:
- PCA for dimensionality reduction (6D → 2D)
- K-means clustering
- Comparison with known groups (Channel, Region)
- Business insights generation

**Problem 10**: Select optimal k using elbow method and silhouette analysis

**Problem 11**: Compare K-means clusters with:
- Channel (1=HoReCa, 2=Retail)
- Region (geographic location)

**Problem 12**: Extract actionable insights for wholesaler:
- Customer segmentation profiles
- Targeted marketing recommendations
- Inventory optimization strategies
- Pricing and sales strategies

**Output:**
- Multiple visualization plots in `plots/`
- Detailed insights in `reports/wholesale_insights.txt`

### Problems 13-14: Advanced Methods

**Problem 13**: Research and compare:
- **DBSCAN**: Density-based clustering (advantages/disadvantages)
- **t-SNE**: Nonlinear dimensionality reduction for visualization
- **LLE**: Locally Linear Embedding for manifold learning

**Problem 14**: Implement and compare:
- PCA + K-means vs t-SNE + K-means
- PCA + DBSCAN vs t-SNE + DBSCAN
- Parameter tuning for DBSCAN (eps, min_samples)
- Perplexity tuning for t-SNE

**Output:**
- `reports/method_comparison.txt`: Detailed comparison of methods
- `reports/advanced_comparison.txt`: Quantitative comparison results
- `plots/comprehensive_comparison.png`: Visual comparison

## 📈 Generated Outputs

### Plots Directory

**Synthetic Data Analysis:**
- `synthetic_clustering_result.png`: K-means result visualization
- `elbow_method_synthetic.png`: Elbow curve
- `silhouette_k*_synthetic.png`: Silhouette diagrams for different k

**Wholesale Data Analysis:**
- `pca_explained_variance.png`: PCA variance analysis
- `pca_scatter.png`: Data in PCA space
- `elbow_method_wholesale.png`: Elbow curve for wholesale data
- `silhouette_k*_wholesale.png`: Silhouette diagrams
- `silhouette_scores_wholesale.png`: Silhouette scores comparison
- `clustering_result_wholesale.png`: Final clustering visualization
- `channel_vs_cluster_comparison.png`: Clusters vs Channel
- `region_vs_cluster_comparison.png`: Clusters vs Region
- `cluster_profiles.png`: Spending patterns by cluster
- `cluster_profiles_heatmap.png`: Heatmap of cluster characteristics

**Advanced Analysis:**
- `tsne_perplexity_comparison.png`: t-SNE with different perplexities
- `k_distance_plots.png`: K-distance for DBSCAN parameter selection
- `dbscan_pca_comparison.png`: DBSCAN results on PCA data
- `dbscan_tsne_comparison.png`: DBSCAN results on t-SNE data
- `comprehensive_comparison.png`: Side-by-side method comparison

### Reports Directory

- `wholesale_insights.txt`: Business recommendations for wholesaler
- `method_comparison.txt`: Detailed comparison of clustering methods
- `advanced_comparison.txt`: Quantitative analysis of different approaches

## 🔬 Technical Details

### K-means Algorithm

```python
1. Initialize k cluster centers randomly from data points
2. Repeat:
   a. Assign each point to nearest center
   b. Update centers to mean of assigned points
   c. Check convergence (center shift < tolerance)
3. Select best result from multiple initializations (lowest SSE)
```

### Silhouette Coefficient

- **Range**: [-1, 1]
- **Ideal**: Close to 1 (high separation, high cohesion)
- **Bad**: Close to -1 (point in wrong cluster)
- **Interpretation**:
  - > 0.7: Strong structure
  - 0.5-0.7: Reasonable structure
  - 0.25-0.5: Weak structure
  - < 0.25: No substantial structure

### DBSCAN Parameters

- **eps**: Maximum distance between neighbors
  - Found using k-distance plot (elbow point)
- **min_samples**: Minimum points to form dense region
  - Rule of thumb: 2 × dimensions

### t-SNE Parameters

- **perplexity**: Balance between local and global structure
  - Typical range: 5-50
  - Recommended: 30 for medium datasets
- **max_iter**: Number of iterations
  - Minimum: 1000
  - More iterations = more time but better convergence

## 📊 Key Findings

### Optimal k for Wholesale Data

Based on elbow method and silhouette analysis:
- **Recommended k**: 3 or 4
- **Reasoning**:
  - Clear elbow around k=3-4
  - Good silhouette scores
  - Interpretable business segments

### Cluster Characteristics

Clusters typically represent:
1. **Fresh-focused customers**: High spending on fresh products (restaurants, cafes)
2. **Grocery-oriented customers**: High on grocery, milk, detergents (retail)
3. **Balanced customers**: Mixed purchasing patterns

### Method Comparison

| Method | Speed | Visualization | Reproducible | New Data |
|--------|-------|---------------|--------------|----------|
| PCA + K-means | ⚡⚡⚡ | Good | ✅ Yes | ✅ Yes |
| t-SNE + K-means | 🐢 Slow | Excellent | ❌ No | ❌ No |
| PCA + DBSCAN | ⚡⚡ | Good | ✅ Yes | ⚠️ Limited |
| t-SNE + DBSCAN | 🐢 Slow | Excellent | ❌ No | ❌ No |

**Recommendation**: 
- **Production**: Use PCA + K-means
- **Exploration**: Use t-SNE for visualization only
- **Outlier Detection**: Use DBSCAN

## 🎯 Business Recommendations

### For Wholesalers

1. **Personalized Marketing**
   - Design targeted campaigns per cluster
   - Cluster-specific product catalogs
   - Tailored promotions

2. **Inventory Management**
   - Optimize stock based on cluster patterns
   - Predict demand by segment
   - Reduce waste on perishables

3. **Pricing Strategy**
   - Cluster-specific pricing
   - Product bundling based on preferences
   - Targeted loyalty programs

4. **Customer Retention**
   - Monitor cluster migration
   - Identify at-risk customers
   - Segment-specific retention strategies

## 🛠️ Technologies Used

- **Python 3.7+**
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation
- **Matplotlib**: Visualization
- **Seaborn**: Statistical visualization
- **Scikit-learn**: PCA, t-SNE, DBSCAN (for comparison)

## 📝 Notes

- All clustering algorithms are sensitive to:
  - Feature scaling (standardization applied)
  - Random initialization (multiple runs used)
  - Outliers (DBSCAN handles naturally)

- t-SNE should be used **primarily for visualization**, not preprocessing for clustering

- DBSCAN parameter tuning is crucial and dataset-specific

## 🔍 Further Exploration

Possible extensions:
- Try other clustering algorithms (Hierarchical, GMM)
- Experiment with different feature combinations
- Apply to other datasets
- Implement other initialization methods (K-means++)
- Add automated parameter selection
- Create interactive visualizations

## 📚 References

- [UCI Machine Learning Repository - Wholesale Customers Dataset](https://archive.ics.uci.edu/ml/datasets/Wholesale+customers)
- t-SNE Paper: Van der Maaten & Hinton (2008)
- DBSCAN Paper: Ester et al. (1996)
- Silhouette Analysis: Rousseeuw (1987)

## 📓 Jupyter Notebook Features

The `k-means_cluster.ipynb` notebook is the **recommended way** to explore this assignment. It includes:

### 🎯 Complete Coverage
- All 14 assignment problems in sequential order
- Clear problem statements and explanations
- Code cells ready to execute

### 📊 Interactive Learning
- Run each cell independently
- Modify parameters and see results immediately
- Experiment with different k values, perplexity settings, etc.

### 🎨 Rich Visualizations
- All plots displayed inline
- Easy comparison between methods
- Professional quality graphics

### 📝 Documentation
- Markdown cells explaining each concept
- Code comments for clarity
- Interpretation of results

### 🚀 Easy Navigation
- Organized by problem number
- Clear section headers
- Table of contents structure

## 👨‍💻 Author

Created as part of a comprehensive clustering analysis assignment.

---

**Last Updated**: October 27, 2025

