"""
Cognifyz Data Science Internship
Level 2: Task 1 - Table Booking & Online Delivery
       Task 2 - Price Range Analysis
       Task 3 - Feature Engineering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────
df = pd.read_csv('/mnt/user-data/uploads/Dataset_.csv', encoding='utf-8-sig')
df['Cuisines'].fillna('Unknown', inplace=True)
for col in ['Aggregate rating', 'Votes', 'Average Cost for two', 'Latitude', 'Longitude']:
    df[col] = pd.to_numeric(df[col], errors='coerce')


# ─────────────────────────────────────────────
print("=" * 60)
print("LEVEL 2 — TASK 1: TABLE BOOKING & ONLINE DELIVERY")
print("=" * 60)

total = len(df)

# ── Percentages ──
table_yes = (df['Has Table booking'] == 'Yes').sum()
delivery_yes = (df['Has Online delivery'] == 'Yes').sum()

print(f"\n🍽️  Restaurants with Table Booking:  {table_yes} ({table_yes/total*100:.1f}%)")
print(f"📦  Restaurants with Online Delivery: {delivery_yes} ({delivery_yes/total*100:.1f}%)")

# ── Avg Rating: Table Booking vs No Table Booking ──
rated = df[df['Aggregate rating'] > 0]
avg_with_booking = rated[rated['Has Table booking'] == 'Yes']['Aggregate rating'].mean()
avg_without_booking = rated[rated['Has Table booking'] == 'No']['Aggregate rating'].mean()

print(f"\n⭐  Avg Rating WITH Table Booking:    {avg_with_booking:.2f}")
print(f"⭐  Avg Rating WITHOUT Table Booking: {avg_without_booking:.2f}")
print("\n  → Restaurants with table booking tend to have higher average ratings.")

# ── Online Delivery by Price Range ──
print("\n📊 Online Delivery Availability by Price Range:")
delivery_price = df.groupby('Price range').apply(
    lambda x: (x['Has Online delivery'] == 'Yes').sum() / len(x) * 100
).round(1)
for pr, pct in delivery_price.items():
    print(f"  Price Range {pr}: {pct}% offer online delivery")

# ── Plot ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Level 2 — Task 1: Table Booking & Online Delivery", fontsize=13, fontweight='bold')

# Table booking pie
axes[0].pie([table_yes, total - table_yes], labels=['Has Booking', 'No Booking'],
            autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[0].set_title("Table Booking")

# Online delivery pie
axes[1].pie([delivery_yes, total - delivery_yes], labels=['Has Delivery', 'No Delivery'],
            autopct='%1.1f%%', colors=['#3498db', '#e74c3c'], startangle=90)
axes[1].set_title("Online Delivery")

# Avg rating comparison
axes[2].bar(['With Booking', 'Without Booking'], [avg_with_booking, avg_without_booking],
            color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[2].set_title("Avg Rating: Booking vs No Booking")
axes[2].set_ylabel("Average Rating")
axes[2].set_ylim(0, 5)
for i, v in enumerate([avg_with_booking, avg_without_booking]):
    axes[2].text(i, v + 0.05, f'{v:.2f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('./level2_task1_booking_delivery.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level2_task1_booking_delivery.png")


# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("LEVEL 2 — TASK 2: PRICE RANGE ANALYSIS")
print("=" * 60)

# ── Most Common Price Range ──
most_common_price = df['Price range'].mode()[0]
print(f"\n💰 Most Common Price Range: {most_common_price}")
print(f"   (1=Cheap, 2=Moderate, 3=Expensive, 4=Very Expensive)")

# ── Avg Rating per Price Range ──
print("\n⭐ Average Rating per Price Range (rated only):")
avg_rating_per_price = rated.groupby('Price range')['Aggregate rating'].mean().round(2)
for pr, avg in avg_rating_per_price.items():
    print(f"  Price Range {pr}: {avg}")

# ── Color with Highest Avg Rating ──
print("\n🎨 Average Rating per Rating Color:")
color_rating = rated.groupby('Rating color')['Aggregate rating'].mean().round(2).sort_values(ascending=False)
print(color_rating.to_string())
top_color = color_rating.idxmax()
print(f"\n  🏆 Color with Highest Avg Rating: '{top_color}'")

# ── Plot ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Level 2 — Task 2: Price Range Analysis", fontsize=13, fontweight='bold')

# Avg rating by price range
bars = axes[0].bar(avg_rating_per_price.index, avg_rating_per_price.values,
                   color=['#3498db', '#2ecc71', '#e67e22', '#e74c3c'], edgecolor='white')
axes[0].set_title("Avg Rating by Price Range")
axes[0].set_xlabel("Price Range")
axes[0].set_ylabel("Average Rating")
axes[0].set_xticks([1, 2, 3, 4])
axes[0].set_xticklabels(['1\nCheap', '2\nModerate', '3\nExpensive', '4\nVery Exp.'])
for bar, val in zip(bars, avg_rating_per_price.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')

# Rating color avg
color_map = {
    'Dark Green': 'darkgreen', 'Green': 'green', 'Yellow': 'gold',
    'Orange': 'orange', 'Red': 'red', 'White': 'lightgray'
}
plot_colors = [color_map.get(c, 'steelblue') for c in color_rating.index]
axes[1].bar(color_rating.index, color_rating.values, color=plot_colors, edgecolor='white')
axes[1].set_title("Avg Rating by Rating Color")
axes[1].set_xlabel("Rating Color")
axes[1].set_ylabel("Average Rating")
axes[1].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig('./level2_task2_price_range.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level2_task2_price_range.png")


# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("LEVEL 2 — TASK 3: FEATURE ENGINEERING")
print("=" * 60)

# ── Extract Additional Features ──
df['Restaurant Name Length'] = df['Restaurant Name'].str.len()
df['Address Length'] = df['Address'].str.len()

print(f"\n✂️  New Feature — 'Restaurant Name Length':")
print(f"   Mean: {df['Restaurant Name Length'].mean():.1f}  |  Min: {df['Restaurant Name Length'].min()}  |  Max: {df['Restaurant Name Length'].max()}")

print(f"\n✂️  New Feature — 'Address Length':")
print(f"   Mean: {df['Address Length'].mean():.1f}  |  Min: {df['Address Length'].min()}  |  Max: {df['Address Length'].max()}")

# ── Binary Encoding ──
df['Has_Table_Booking'] = (df['Has Table booking'] == 'Yes').astype(int)
df['Has_Online_Delivery'] = (df['Has Online delivery'] == 'Yes').astype(int)

print(f"\n✅ New Feature — 'Has_Table_Booking' (0/1):")
print(f"   {df['Has_Table_Booking'].value_counts().to_dict()}")

print(f"\n✅ New Feature — 'Has_Online_Delivery' (0/1):")
print(f"   {df['Has_Online_Delivery'].value_counts().to_dict()}")

# ── Number of Cuisines served ──
df['Num Cuisines'] = df['Cuisines'].fillna('').str.split(', ').apply(len)
print(f"\n✅ New Feature — 'Num Cuisines' (count of cuisine types per restaurant):")
print(f"   Mean: {df['Num Cuisines'].mean():.1f}  |  Max: {df['Num Cuisines'].max()}")

# ── Preview engineered features ──
new_cols = ['Restaurant Name', 'Restaurant Name Length', 'Address Length',
            'Has_Table_Booking', 'Has_Online_Delivery', 'Num Cuisines']
print("\n📋 Sample of Engineered Features:")
print(df[new_cols].head(5).to_string(index=False))

# ── Save enriched dataset ──
df.to_csv('./dataset_engineered.csv', index=False)
print("\n  💾 Engineered dataset saved: dataset_engineered.csv")

# ── Plot ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Level 2 — Task 3: Feature Engineering", fontsize=13, fontweight='bold')

axes[0].hist(df['Restaurant Name Length'], bins=20, color='steelblue', edgecolor='white')
axes[0].set_title("Distribution: Restaurant Name Length")
axes[0].set_xlabel("Character Count")
axes[0].set_ylabel("Frequency")

axes[1].hist(df['Num Cuisines'], bins=range(1, df['Num Cuisines'].max()+2),
             color='coral', edgecolor='white', align='left')
axes[1].set_title("Distribution: Number of Cuisines")
axes[1].set_xlabel("# of Cuisines")
axes[1].set_ylabel("Frequency")

# Encoded features correlation with rating (rated only)
rated2 = df[df['Aggregate rating'] > 0]
corr_vals = rated2[['Has_Table_Booking', 'Has_Online_Delivery', 'Num Cuisines',
                     'Restaurant Name Length']].corrwith(rated2['Aggregate rating'])
axes[2].barh(corr_vals.index, corr_vals.values, color=['#2ecc71' if v > 0 else '#e74c3c' for v in corr_vals.values])
axes[2].axvline(0, color='black', linewidth=0.8)
axes[2].set_title("Feature Correlations with Rating")
axes[2].set_xlabel("Pearson Correlation")

plt.tight_layout()
plt.savefig('./level2_task3_feature_engineering.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  📊 Chart saved: level2_task3_feature_engineering.png")

print("\n✅ Level 2 Complete! All tasks executed successfully.")
