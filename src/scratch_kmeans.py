import numpy as np


class ScratchKMeans():
    """
    K-means scratch implementation
    
    Parameters
    ----------
    n_clusters : int
      Number of clusters
    n_init : int
      How many times to change the initial value of the center point for calculation
    max_iter : int
      Maximum number of iterations in one calculation
    tol : float
      Margin of error between the center point and the center of gravity, which is the reference for ending the iteration
    verbose : bool
      True to output the learning process
    """
    def __init__(self, n_clusters, n_init, max_iter, tol, verbose=False):
        # Record hyperparameters as attributes
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None  # SSE (sum of squared errors)
        
    def _initialize_centers(self, X):
        """
        [Problem 1] Determine the initial value of the center point
        Randomly select K data points from X as initial cluster centers
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Training data
            
        Returns
        -------
        centers : ndarray, shape (n_clusters, n_features)
            Initial cluster centers
        """
        n_samples = X.shape[0]
        # Randomly select n_clusters indices without replacement
        random_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        centers = X[random_indices].copy()
        return centers
    
    def _calculate_sse(self, X, labels, centers):
        """
        [Problem 2] Creation of a function to obtain SSE
        Calculate the sum of squared errors (SSE)
        
        SSE = Σ_n Σ_k r_nk ||X_n - μ_k||^2
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data points
        labels : ndarray, shape (n_samples,)
            Cluster assignments (r_nk represented as single label per point)
        centers : ndarray, shape (n_clusters, n_features)
            Cluster centers
            
        Returns
        -------
        sse : float
            Sum of squared errors
        """
        sse = 0.0
        for k in range(self.n_clusters):
            # Get all points assigned to cluster k
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                # Calculate squared distances and sum them
                distances = np.linalg.norm(cluster_points - centers[k], axis=1)
                sse += np.sum(distances ** 2)
        return sse
    
    def _assign_clusters(self, X, centers):
        """
        [Problem 3] Allocation to cluster
        Assign all data points to the nearest center point
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data points
        centers : ndarray, shape (n_clusters, n_features)
            Current cluster centers
            
        Returns
        -------
        labels : ndarray, shape (n_samples,)
            Cluster assignment for each data point
        """
        n_samples = X.shape[0]
        labels = np.zeros(n_samples, dtype=int)
        
        for i in range(n_samples):
            # Calculate distance from point i to all centers
            distances = np.zeros(self.n_clusters)
            for k in range(self.n_clusters):
                distances[k] = np.linalg.norm(X[i] - centers[k])
            # Assign to the nearest cluster
            labels[i] = np.argmin(distances)
        
        return labels
    
    def _update_centers(self, X, labels):
        """
        [Problem 4] Movement of the center point
        Move each center point to the mean (centroid) of all data points assigned to it
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data points
        labels : ndarray, shape (n_samples,)
            Current cluster assignments
            
        Returns
        -------
        new_centers : ndarray, shape (n_clusters, n_features)
            Updated cluster centers
        """
        n_features = X.shape[1]
        new_centers = np.zeros((self.n_clusters, n_features))
        
        for k in range(self.n_clusters):
            # Get all points assigned to cluster k
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                # Calculate the mean (centroid) of these points
                new_centers[k] = np.mean(cluster_points, axis=0)
            else:
                # If no points assigned, keep the old center or reinitialize
                # For simplicity, we'll keep a random point
                new_centers[k] = X[np.random.choice(X.shape[0])]
        
        return new_centers
    
    def _kmeans_single_run(self, X):
        """
        [Problem 5] Repeat
        Perform single K-means run with one initialization
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Training data
            
        Returns
        -------
        centers : ndarray, shape (n_clusters, n_features)
            Final cluster centers
        labels : ndarray, shape (n_samples,)
            Final cluster assignments
        sse : float
            Final SSE value
        """
        # Initialize centers
        centers = self._initialize_centers(X)
        
        for iteration in range(self.max_iter):
            # Assign points to nearest cluster
            labels = self._assign_clusters(X, centers)
            
            # Update centers to centroids
            new_centers = self._update_centers(X, labels)
            
            # Check convergence: sum of distances between old and new centers
            center_shift = np.sum(np.linalg.norm(new_centers - centers, axis=1))
            
            if self.verbose:
                sse = self._calculate_sse(X, labels, new_centers)
                print(f"  Iteration {iteration + 1}/{self.max_iter}, SSE: {sse:.4f}, Center shift: {center_shift:.6f}")
            
            centers = new_centers
            
            # Check if converged
            if center_shift <= self.tol:
                if self.verbose:
                    print(f"  Converged at iteration {iteration + 1}")
                break
        
        # Calculate final SSE
        labels = self._assign_clusters(X, centers)
        sse = self._calculate_sse(X, labels, centers)
        
        return centers, labels, sse
    
    def fit(self, X):
        """
        [Problem 6] Calculate with different initial values
        Calculate clustering by K-means with multiple initializations
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Features of training data
        """
        if self.verbose:
            print(f"Starting K-means with {self.n_clusters} clusters, {self.n_init} initializations")
            print()
        
        best_sse = np.inf
        best_centers = None
        best_labels = None
        
        for init_num in range(self.n_init):
            if self.verbose:
                print(f"Initialization {init_num + 1}/{self.n_init}")
            
            centers, labels, sse = self._kmeans_single_run(X)
            
            if self.verbose:
                print(f"  Final SSE: {sse:.4f}")
                print()
            
            # Keep the best result (lowest SSE)
            if sse < best_sse:
                best_sse = sse
                best_centers = centers
                best_labels = labels
        
        # Store the best results
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_sse
        
        if self.verbose:
            print(f"Best SSE across all initializations: {best_sse:.4f}")
        
        return self
    
    def predict(self, X):
        """
        [Problem 7] Estimate
        Calculate which cluster the input data belongs to
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to predict cluster assignments for
            
        Returns
        -------
        labels : ndarray, shape (n_samples,)
            Predicted cluster assignments
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        # Assign each point to the nearest cluster center
        labels = self._assign_clusters(X, self.cluster_centers_)
        
        return labels

