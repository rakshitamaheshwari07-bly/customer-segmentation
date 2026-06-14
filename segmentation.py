import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv('Mall_Customers.csv')

print("=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== DATASET INFO ===")
print(df.info())

print("\n=== STATISTICS ===")
print(df.describe())

print("\n=== SHAPE ===")
print(f"Total rows: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")

# ==========================
# FEATURE SELECTION
# ==========================

X = df[['Age', 'Annual_Income_k', 'Spending_Score']]

# ==========================
# DATA SCALING
# ==========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n=== SCALED DATA (FIRST 5 ROWS) ===")
print(X_scaled[:5])

# ==========================
# ELBOW METHOD
# ==========================

inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

print("\n=== INERTIA VALUES ===")

for k, inertia in zip(K_range, inertias):
    print(f"K={k}: Inertia={inertia:.2f}")

# ==========================
# ELBOW CURVE
# ==========================

plt.figure(figsize=(10, 6))

plt.plot(
    K_range,
    inertias,
    'bo-',
    linewidth=2,
    markersize=8
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.grid(True)

plt.savefig('elbow_curve.png')

print("\n✅ elbow_curve.png saved")

# ==========================
# K-MEANS CLUSTERING
# ==========================

optimal_k = 4

kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

df['Cluster'] = kmeans.fit_predict(X_scaled)

print(f"\n=== K-MEANS CLUSTERING (K={optimal_k}) ===")
print(df.head(10))

# ==========================
# CLUSTER DISTRIBUTION
# ==========================

print("\n=== CLUSTER DISTRIBUTION ===")
print(df['Cluster'].value_counts().sort_index())

# ==========================
# CLUSTER DETAILS
# ==========================

print("\n=== CLUSTER CHARACTERISTICS ===")

for cluster_id in range(optimal_k):

    print(
        f"\n--- CLUSTER {cluster_id} "
        f"({len(df[df['Cluster']==cluster_id])} customers) ---"
    )

    cluster_data = df[
        df['Cluster'] == cluster_id
    ][['Age', 'Annual_Income_k', 'Spending_Score']]

    print(cluster_data.describe())

# ==========================
# SEGMENT NAMES
# ==========================

cluster_names = {
    0: "Budget Conscious",
    1: "Young Spenders",
    2: "High Income Low Spenders",
    3: "Affluent Seniors"
}

df['Segment'] = df['Cluster'].map(cluster_names)

print("\n=== FINAL SEGMENTS ===")

print(
    df[
        [
            'CustomerID',
            'Age',
            'Annual_Income_k',
            'Spending_Score',
            'Segment'
        ]
    ].head(15)
)

# ==========================
# SAVE CSV FILES
# ==========================

df.to_csv(
    'Mall_Customers_Segmented.csv',
    index=False
)

df.to_csv(
    'segmented_data.csv',
    index=False
)

print("\n✅ Mall_Customers_Segmented.csv saved")
print("✅ segmented_data.csv saved")

# ==========================
# CLUSTER SUMMARY
# ==========================

cluster_summary = df.groupby('Cluster')[
    ['Age', 'Annual_Income_k', 'Spending_Score']
].mean()

print("\n=== CLUSTER SUMMARY ===")
print(cluster_summary)

# ==========================
# SCATTER PLOT
# ==========================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x='Annual_Income_k',
    y='Spending_Score',
    hue='Cluster'
)

plt.title('Customer Segments')

plt.savefig('customer_segments.png')

print("\n✅ customer_segments.png saved")

print("\n🎉 PROJECT COMPLETED SUCCESSFULLY 🎉")