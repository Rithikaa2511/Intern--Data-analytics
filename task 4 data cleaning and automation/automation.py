import pandas as pd
import matplotlib.pyplot as plt

# STEP 1 - Read CSV File
df = pd.read_csv("sales_data.csv")

# Display Original Data
print("===== ORIGINAL DATA =====")
print(df)

# STEP 2 - Remove Duplicate Rows
df = df.drop_duplicates()

# STEP 3 - Handle Missing Values

# Fill missing Sales values with average sales
average_sales = df["Sales"].mean()
df["Sales"] = df["Sales"].fillna(average_sales)

# Fill missing Customer names
df["Customer"] = df["Customer"].fillna("Unknown")

# STEP 4 - Fix Inconsistent Data

# Convert region names properly
df["Region"] = df["Region"].str.title()

# Display Cleaned Data
print("\n===== CLEANED DATA =====")
print(df)

# STEP 5 - Save Cleaned Data
df.to_csv("cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")

# STEP 6 - Generate Report

# Total Sales
total_sales = df["Sales"].sum()

# Average Sales
average_sales = df["Sales"].mean()

# Highest Sale
highest_sale = df["Sales"].max()

# Print Report
print("\n===== SALES REPORT =====")
print("Total Sales :", total_sales)
print("Average Sales :", average_sales)
print("Highest Sale :", highest_sale)

# STEP 7 - Create Visualization

# Group sales by region
sales_by_region = df.groupby("Region")["Sales"].sum()

# Create bar chart
sales_by_region.plot(kind="bar")

# Chart Labels
plt.title("Sales By Region")
plt.xlabel("Region")
plt.ylabel("Sales")

# Save chart image
plt.savefig("sales_report.png")

# Show chart
plt.show()

print("\nReport chart generated successfully!")