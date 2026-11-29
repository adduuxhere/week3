import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load Dataset
df = pd.read_csv("Mall_Customers.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# 2. Data Preprocessing
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Select features for clustering
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].copy()

# Handle missing values if any
X = X.fillna(X.median())

# 3. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nData Preprocessing Completed!")

# 4. Elbow Method
inertia_values = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia_values.append(model.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia_values, marker="o")
plt.title("Elbow Method for Optimal Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.grid(True)
plt.savefig("elbow_method.png", dpi=300, bbox_inches="tight")
plt.show()

# 5. Apply K-Means Clustering
# We use 5 clusters for customer segmentation
k = 5

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nK-Means Clustering Completed!")
print("\nCluster Counts:")
print(df["Cluster"].value_counts().sort_index())

# 6. Silhouette Score
score = silhouette_score(X_scaled, df["Cluster"])
print("\nSilhouette Score:", round(score, 3))

# 7. Cluster Visualization
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set1",
    s=100
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.savefig("customer_clusters.png", dpi=300, bbox_inches="tight")
plt.show()

# 8. Cluster Analysis
summary = df.groupby("Cluster")[features].mean().round(2)

print("\nCluster Analysis (Average Values):")
print(summary)

# 9. Save Results
df.to_csv("customer_segments.csv", index=False)

summary.to_csv("cluster_summary.csv")

print("\nFiles Saved Successfully!")
print("1. elbow_method.png")
print("2. customer_clusters.png")
print("3. customer_segments.csv")
print("4. cluster_summary.csv")