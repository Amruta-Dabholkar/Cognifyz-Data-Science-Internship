"""
Cognifyz Data Science Internship
Level 3: Task 1 - Predictive Modeling
       Task 2 - Customer Preference Analysis
       Task 3 - Data Visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
# Load & Prepare Dataset
# ─────────────────────────────────────────────
df = pd.read_csv('/mnt/user-data/uploads/Dataset_.csv', encoding='utf-8-sig')
df['Cuisines'].fillna('Unknown', inplace=True)
for col in ['Aggregate rating', 'Votes', 'Average Cost for two', 'Latitude', 'Longitude']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Engineered features
df['Has_Table_Booking']  = (df['Has Table booking'] == 'Yes').astype(int)
df['Has_Online_Delivery'] = (df['Has Online delivery'] == 'Yes').astype(int)
df['Num_Cuisines']        = df['Cuisines'].fillna('').str.split(', ').apply(len)
df['Name_Length']         = df['Restaurant Name'].str.len()

# Use only rated restaurants for modeling
model_df = df[df['Aggregate rating'] > 0].copy()


# ─────────────────────────────────────────────
print("=" * 60)
print("LEVEL 3 — TASK 1: PREDICTIVE MODELING")
print("=" * 60)

# ── Feature Preparation ──
features = ['Price range', 'Votes', 'Average Cost for two',
            'Has_Table_Booking', 'Has_Online_Delivery',
            'Num_Cuisines', 'Name_Length', 'Country Code']

X = model_df[features].dropna()
y = model_df.loc[X.index, 'Aggregate rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n📂 Training samples: {len(X_train)} | Test samples: {len(X_test)}")
print(f"   Features used: {features}")

# ── Train Models ──
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
}

results = {}
print("\n📊 Model Performance:")
print(f"{'Model':<22} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
print("-" * 50)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'model': model, 'preds': y_pred}
    print(f"{name:<22} {mae:>8.4f} {rmse:>8.4f} {r2:>8.4f}")

best_model_name = max(results, key=lambda k: results[k]['R2'])
print(f"\n  🏆 Best Model: {best_model_name} (R² = {results[best_model_name]['R2']:.4f})")

# Feature Importance (Random Forest)
rf_model = results['Random Forest']['model']
feat_imp = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print("\n🌲 Random Forest — Feature Importances:")
for feat, imp in feat_imp.items():
    print(f"  {feat:<30} {imp:.4f}")

# ── Plot ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Level 3 — Task 1: Predictive Modeling", fontsize=13, fontweight='bold')

# R² comparison
r2_vals = {k: v['R2'] for k, v in results.items()}
colors = ['#3498db', '#e67e22', '#2ecc71']
axes[0].bar(r2_vals.keys(), r2_vals.values(), color=colors, edgecolor='white')
axes[0].set_title("R² Score Comparison")
axes[0].set_ylabel("R²")
axes[0].set_ylim(0, 1)
axes[0].tick_params(axis='x', rotation=15)
for i, (k, v) in enumerate(r2_vals.items()):
    axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')

# Actual vs Predicted (best model)
y_pred_best = results[best_model_name]['preds']
axes[1].scatter(y_test, y_pred_best, alpha=0.3, color='steelblue', s=10)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1].set_title(f"Actual vs Predicted\n({best_model_name})")
axes[1].set_xlabel("Actual Rating")
axes[1].set_ylabel("Predicted Rating")

# Feature importances
feat_imp.plot(kind='barh', ax=axes[2], color='slateblue')
axes[2].set_title("Random Forest Feature Importances")
axes[2].set_xlabel("Importance")
axes[2].invert_yaxis()

plt.tight_layout()
plt.savefig('./level3_task1_predictive_modeling.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level3_task1_predictive_modeling.png")


# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("LEVEL 3 — TASK 2: CUSTOMER PREFERENCE ANALYSIS")
print("=" * 60)

# Explode cuisines so each cuisine gets its own row
cuisine_df = df.copy()
cuisine_df['Cuisine'] = cuisine_df['Cuisines'].str.split(', ')
cuisine_df = cuisine_df.explode('Cuisine')
cuisine_df['Cuisine'] = cuisine_df['Cuisine'].str.strip()

# ── Most Popular Cuisines by Votes ──
print("\n🗳️  Top 10 Cuisines by Total Votes:")
votes_by_cuisine = cuisine_df.groupby('Cuisine')['Votes'].sum().sort_values(ascending=False)
print(votes_by_cuisine.head(10).to_string())

# ── Cuisines with Highest Average Ratings ──
rated_cuisine = cuisine_df[cuisine_df['Aggregate rating'] > 0]
avg_rating_cuisine = rated_cuisine.groupby('Cuisine').agg(
    Avg_Rating=('Aggregate rating', 'mean'),
    Count=('Aggregate rating', 'count')
).reset_index()

# Filter cuisines with at least 20 restaurants for reliability
popular_cuisines = avg_rating_cuisine[avg_rating_cuisine['Count'] >= 20].sort_values('Avg_Rating', ascending=False)

print("\n⭐ Top 10 Cuisines by Avg Rating (min 20 restaurants):")
print(popular_cuisines.head(10)[['Cuisine', 'Avg_Rating', 'Count']].to_string(index=False))

print("\n📌 Key Insight:")
top_cuisine = popular_cuisines.iloc[0]
print(f"  '{top_cuisine['Cuisine']}' has the highest avg rating of {top_cuisine['Avg_Rating']:.2f}")
print(f"  North Indian and Chinese cuisines dominate by vote count (popularity).")

# ── Plot ──
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Level 3 — Task 2: Customer Preference Analysis", fontsize=13, fontweight='bold')

# Top 10 by votes
top_votes = votes_by_cuisine.head(10)
axes[0].barh(top_votes.index[::-1], top_votes.values[::-1], color='coral')
axes[0].set_title("Top 10 Cuisines by Total Votes")
axes[0].set_xlabel("Total Votes")

# Top 10 by avg rating
top_rated_cuisines = popular_cuisines.head(10)
axes[1].barh(top_rated_cuisines['Cuisine'][::-1], top_rated_cuisines['Avg_Rating'][::-1], color='mediumseagreen')
axes[1].set_title("Top 10 Cuisines by Avg Rating\n(min 20 restaurants)")
axes[1].set_xlabel("Average Rating")
axes[1].set_xlim(3.5, 5)

plt.tight_layout()
plt.savefig('./level3_task2_customer_preference.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level3_task2_customer_preference.png")


# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("LEVEL 3 — TASK 3: DATA VISUALIZATION")
print("=" * 60)

rated_df = df[df['Aggregate rating'] > 0]

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle("Level 3 — Task 3: Comprehensive Data Visualization", fontsize=15, fontweight='bold')

# 1. Histogram of Aggregate Ratings
axes[0, 0].hist(rated_df['Aggregate rating'], bins=20, color='steelblue', edgecolor='white')
axes[0, 0].set_title("Distribution of Aggregate Ratings")
axes[0, 0].set_xlabel("Rating")
axes[0, 0].set_ylabel("Frequency")

# 2. Bar Chart — Avg Rating by City (Top 10)
top_cities_rating = (
    rated_df.groupby('City')['Aggregate rating']
    .agg(['mean', 'count'])
    .query('count >= 20')
    .sort_values('mean', ascending=False)
    .head(10)
)
axes[0, 1].barh(top_cities_rating.index[::-1], top_cities_rating['mean'][::-1], color='slateblue')
axes[0, 1].set_title("Top 10 Cities by Avg Rating\n(min 20 restaurants)")
axes[0, 1].set_xlabel("Average Rating")
axes[0, 1].set_xlim(3.5, 5)

# 3. Box Plot — Rating by Price Range
price_groups = [rated_df[rated_df['Price range'] == i]['Aggregate rating'].values for i in [1, 2, 3, 4]]
axes[0, 2].boxplot(price_groups, labels=['1\nCheap', '2\nModerate', '3\nExpensive', '4\nVery Exp.'], patch_artist=True,
                   boxprops=dict(facecolor='lightblue'))
axes[0, 2].set_title("Rating Distribution by Price Range")
axes[0, 2].set_xlabel("Price Range")
axes[0, 2].set_ylabel("Rating")

# 4. Scatter — Votes vs Rating
axes[1, 0].scatter(rated_df['Votes'], rated_df['Aggregate rating'], alpha=0.3, color='coral', s=10)
axes[1, 0].set_title("Votes vs Aggregate Rating")
axes[1, 0].set_xlabel("Number of Votes")
axes[1, 0].set_ylabel("Rating")

# 5. Avg Rating: Online Delivery vs No Delivery
delivery_avg = rated_df.groupby('Has Online delivery')['Aggregate rating'].mean()
axes[1, 1].bar(delivery_avg.index, delivery_avg.values, color=['#e74c3c', '#2ecc71'], edgecolor='white')
axes[1, 1].set_title("Avg Rating: Online Delivery")
axes[1, 1].set_ylabel("Average Rating")
axes[1, 1].set_xticks([0, 1])
axes[1, 1].set_xticklabels(['No Delivery', 'Has Delivery'])
axes[1, 1].set_ylim(0, 5)
for i, v in enumerate(delivery_avg.values):
    axes[1, 1].text(i, v + 0.05, f'{v:.2f}', ha='center', fontweight='bold')

# 6. Rating Color Distribution
color_counts = rated_df['Rating color'].value_counts()
color_hex = {
    'Dark Green': 'darkgreen', 'Green': 'limegreen', 'Yellow': 'gold',
    'Orange': 'orange', 'Red': 'red', 'White': 'lightgray'
}
bar_colors = [color_hex.get(c, 'gray') for c in color_counts.index]
axes[1, 2].bar(color_counts.index, color_counts.values, color=bar_colors, edgecolor='white')
axes[1, 2].set_title("Count by Rating Color Category")
axes[1, 2].set_xlabel("Rating Color")
axes[1, 2].set_ylabel("Count")
axes[1, 2].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.savefig('./level3_task3_visualizations.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level3_task3_visualizations.png")

print("\n✅ Level 3 Complete! All tasks executed successfully.")
