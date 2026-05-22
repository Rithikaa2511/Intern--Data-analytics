import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("sales_data.csv")

print(df)

# Remove missing values
df = df.dropna()

# Remove duplicate values
df = df.drop_duplicates()

# Prepare data
X = df[['Month']]
y = df['Sales']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict values
prediction = model.predict(X_test)

# Print prediction
print("Predicted Values:")
print(prediction)

# Check accuracy
error = mean_absolute_error(y_test, prediction)

print("Mean Absolute Error:", error)

# Graph
plt.scatter(X_test, y_test)

plt.plot(X_test, prediction)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Prediction")

plt.show()