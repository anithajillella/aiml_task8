# ---------------------------------------------------------
# Task 8: K-Means Clustering
# Objective: Perform unsupervised learning with K-Means
# Tools: Scikit-learn, Pandas, Matplotlib
# ---------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

# ---------------------------------------------------------
# 1. Load Dataset (Iris dataset)
# ---------------------------------------------------------

iris = load_iris()
X = iris.data[:, :2]     # Using only 2 features for visualization

df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
print("Dataset Sample:")
print(df.head())

# ---------------------------------------------------------
# 2. Apply K-Means (k=3)
# ---------------------------------------------------------

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)

labels = kmeans.labels_
centers = kmeans.cluster_centers_

print("\nCluster Centers:")
print(centers)

# ---------------------------------------------------------
# 3. Plot Clusters
# ---------------------------------------------------------

plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.scatter(centers[:, 0], centers[:, 1], c="red", s=200, marker="X")
plt.title("K-Means Clustering (k=3)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# ---------------------------------------------------------
# 4. Elbow Method to find best k
# ---------------------------------------------------------

wcss = []  # Within-cluster sum of squares

K = range(1, 10)
for k in K:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(7, 5))
plt.plot(K, wcss, marker='o')
plt.title("Elbow Method: Choosing Best k")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS (Inertia)")
plt.grid(True)
plt.show()

print("\nUse the elbow plot to choose the best k (usually where curve bends).")
