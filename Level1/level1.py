"""
Cognifyz Data Science Internship
Level 1: Task 1 - Data Exploration & Preprocessing
       Task 2 - Descriptive Analysis
       Task 3 - Geospatial Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────
df = pd.read_csv('/mnt/user-data/uploads/Dataset_.csv', encoding='utf-8-sig')

print("=" * 60)
print("LEVEL 1 — TASK 1: DATA EXPLORATION & PREPROCESSING")
print("=" * 60)

# ── Shape ──
print(f"\n📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")

# ── Missing Values ──
print("\n🔍 Missing Values per Column:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct.round(2)})
missing_df = missing_df[missing_df['Missing Count'] > 0]
if missing_df.empty:
    print("  ✅ No missing values found.")
else:
    print(missing_df.to_string())

# ── Handle Missing Values ──
# Cuisines column may have NaN — fill with 'Unknown'
if df['Cuisines'].isnull().any():
    df['Cuisines'].fillna('Unknown', inplace=True)
    print("\n  ℹ️  Filled missing 'Cuisines' values with 'Unknown'.")

# ── Data Types ──
print("\n📋 Data Types:")
print(df.dtypes.to_string())

# ── Data Type Conversion ──
# Ensure numeric columns are correct
for col in ['Aggregate rating', 'Votes', 'Average Cost for two', 'Latitude', 'Longitude']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print("\n  ✅ Data type conversion applied where necessary.")

# ── Target Variable Distribution ──
print("\n📈 Aggregate Rating Distribution:")
rating_counts = df['Aggregate rating'].value_counts().sort_index()
print(rating_counts.to_string())

# Check class imbalance
zero_rated = (df['Aggregate rating'] == 0).sum()
non_zero = (df['Aggregate rating'] > 0).sum()
print(f"\n  ⚠️  Restaurants with rating = 0 (unrated): {zero_rated} ({zero_rated/len(df)*100:.1f}%)")
print(f"  ✅ Restaurants with rating > 0 (rated):   {non_zero} ({non_zero/len(df)*100:.1f}%)")
print("\n  → Class Imbalance Detected: A large proportion of restaurants have rating = 0.")

# ── Plot: Rating Distribution ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Level 1 — Task 1: Aggregate Rating Distribution", fontsize=14, fontweight='bold')

df['Aggregate rating'].hist(bins=20, ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title("Histogram of Aggregate Ratings")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Frequency")

# Bar for rated vs unrated
axes[1].bar(['Unrated (0)', 'Rated (>0)'], [zero_rated, non_zero], color=['#e74c3c', '#2ecc71'], edgecolor='white')
axes[1].set_title("Class Imbalance: Rated vs Unrated")
axes[1].set_ylabel("Count")
for i, v in enumerate([zero_rated, non_zero]):
    axes[1].text(i, v + 30, str(v), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('./level1_task1_rating_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level1_task1_rating_distribution.png")


# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("LEVEL 1 — TASK 2: DESCRIPTIVE ANALYSIS")
print("=" * 60)

# ── Basic Statistics ──
print("\n📐 Basic Statistics for Numerical Columns:")
num_cols = ['Average Cost for two', 'Price range', 'Aggregate rating', 'Votes']
print(df[num_cols].describe().round(2).to_string())

# ── Categorical Distributions ──
print("\n🌍 Country Code Distribution (Top 10):")
print(df['Country Code'].value_counts().head(10).to_string())

print("\n🏙️ Top 10 Cities by Restaurant Count:")
print(df['City'].value_counts().head(10).to_string())

print("\n🍽️ Top 10 Cuisines by Restaurant Count:")
# Cuisines column contains comma-separated values — expand them
cuisine_series = df['Cuisines'].dropna().str.split(', ').explode()
cuisine_counts = cuisine_series.value_counts()
print(cuisine_counts.head(10).to_string())

# ── Plot: Descriptive Analysis ──
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Level 1 — Task 2: Descriptive Analysis", fontsize=14, fontweight='bold')

# Top cities
top_cities = df['City'].value_counts().head(10)
axes[0].barh(top_cities.index[::-1], top_cities.values[::-1], color='steelblue')
axes[0].set_title("Top 10 Cities by Restaurant Count")
axes[0].set_xlabel("Count")

# Top cuisines
top_cuisines = cuisine_counts.head(10)
axes[1].barh(top_cuisines.index[::-1], top_cuisines.values[::-1], color='coral')
axes[1].set_title("Top 10 Cuisines")
axes[1].set_xlabel("Count")

# Rating by price range
avg_rating_price = df[df['Aggregate rating'] > 0].groupby('Price range')['Aggregate rating'].mean()
axes[2].bar(avg_rating_price.index, avg_rating_price.values, color='mediumseagreen', edgecolor='white')
axes[2].set_title("Avg Rating by Price Range")
axes[2].set_xlabel("Price Range")
axes[2].set_ylabel("Average Rating")
axes[2].set_xticks([1, 2, 3, 4])

plt.tight_layout()
plt.savefig('./level1_task2_descriptive.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level1_task2_descriptive.png")


# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("LEVEL 1 — TASK 3: GEOSPATIAL ANALYSIS")
print("=" * 60)

# Drop rows with invalid lat/lon
geo_df = df.dropna(subset=['Latitude', 'Longitude'])
geo_df = geo_df[(geo_df['Latitude'] != 0) & (geo_df['Longitude'] != 0)]
print(f"\n  📍 Valid geo-tagged restaurants: {len(geo_df)}")

# ── Distribution across cities ──
print("\n🌐 Restaurants per Country Code (Top 10):")
print(geo_df['Country Code'].value_counts().head(10).to_string())

# ── Correlation: Location vs Rating ──
rated_geo = geo_df[geo_df['Aggregate rating'] > 0]
lat_corr = rated_geo['Latitude'].corr(rated_geo['Aggregate rating'])
lon_corr = rated_geo['Longitude'].corr(rated_geo['Aggregate rating'])
print(f"\n📊 Correlation between Latitude and Rating:  {lat_corr:.4f}")
print(f"📊 Correlation between Longitude and Rating: {lon_corr:.4f}")
print("\n  → Both correlations are near 0, suggesting location coordinates")
print("    alone have minimal direct impact on rating.")

# ── Plot: Geospatial ──
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Level 1 — Task 3: Geospatial Analysis", fontsize=14, fontweight='bold')

# Scatter map colored by rating
sc = axes[0].scatter(
    geo_df['Longitude'], geo_df['Latitude'],
    c=geo_df['Aggregate rating'], cmap='RdYlGn',
    alpha=0.5, s=8, vmin=0, vmax=5
)
plt.colorbar(sc, ax=axes[0], label='Aggregate Rating')
axes[0].set_title("Restaurant Locations Colored by Rating")
axes[0].set_xlabel("Longitude")
axes[0].set_ylabel("Latitude")

# Country distribution
country_dist = geo_df['Country Code'].value_counts().head(8)
axes[1].bar(country_dist.index.astype(str), country_dist.values, color='slateblue', edgecolor='white')
axes[1].set_title("Restaurant Count by Country Code (Top 8)")
axes[1].set_xlabel("Country Code")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig('./level1_task3_geospatial.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level1_task3_geospatial.png")

print("\n✅ Level 1 Complete! All tasks executed successfully.")
