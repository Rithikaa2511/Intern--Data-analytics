import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = {
    "Customer_ID": [1,2,3,4,5,6,7,8,9,10,
                    11,12,13,14,15,16,17,18,19,20],

    "Age": [22,25,47,52,46,56,23,27,30,40,
            35,29,41,50,33,26,48,55,32,28],

    "Annual_Income": [15000,29000,48000,52000,46000,
                      58000,20000,30000,35000,45000,
                      40000,31000,49000,54000,36000,
                      25000,51000,60000,38000,27000],

    "Spending_Score": [39,81,6,77,40,
                       76,94,60,50,65,
                       55,72,15,79,58,
                       88,20,82,54,70]
}

df = pd.DataFrame(data)

print(df)

X = df[["Annual_Income", "Spending_Score"]]

kmeans = KMeans(n_clusters=3, random_state=0)

df["Cluster"] = kmeans.fit_predict(X)

print(df)

plt.figure(figsize=(10,7))

plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"],
    cmap="rainbow",
    s=120
)

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    color="black",
    marker="X",
    s=300
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means Clustering")

plt.grid(True)

plt.show()

for i in range(3):

    print("\nCluster", i)

    cluster_data = df[df["Cluster"] == i]

    print(cluster_data)

print("""
Customer Segmentation Project Completed
""")