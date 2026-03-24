import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Set Chinese font support
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# ======================
# 1. Data Processing (30 points)
# ======================

# Read CSV file
df = pd.read_csv('purchase_data.csv', encoding='utf-8-sig')
print("=" * 50)
print("1. Data Processing")
print("=" * 50)

# Check basic information
print("\n1.1 Basic Data Information:")
print("-" * 30)
print(f"Number of rows: {df.shape[0]}, Number of columns: {df.shape[1]}")
print("\nColumn names and data types:")
print(df.dtypes)

# Check missing values
print("\n1.2 Missing Values Check:")
print("-" * 30)
missing = df.isnull().sum()
print(missing[missing > 0])

# Handle missing values (fill with mean for purchase_amount)
if df['purchase_amount'].isnull().any():
    mean_amount = df['purchase_amount'].mean()
    df['purchase_amount'] = df['purchase_amount'].fillna(mean_amount)
    print(f"\nFilled missing purchase_amount with mean: {mean_amount:.2f}")

# Add new column: avg_order_value
df['avg_order_value'] = df['purchase_amount'] / df['purchase_count']
print("\n1.3 Added new column 'avg_order_value'")

# Filter data where purchase_amount > 100
df_high_value = df[df['purchase_amount'] > 100].copy()
print(f"\n1.4 Filtered data with purchase_amount > 100: {len(df_high_value)} records")

# ======================
# 2. Statistical Analysis (30 points)
# ======================

print("\n" + "=" * 50)
print("2. Statistical Analysis")
print("=" * 50)

# 2.1 Average purchase amount by age group
age_group_stats = df.groupby('age_group')['purchase_amount'].agg(['mean']).round(2)
age_group_stats = age_group_stats.sort_values('mean', ascending=False)
print("\n2.1 Average Purchase Amount by Age Group:")
print("-" * 40)
print(age_group_stats)

# 2.2 Total purchase count by category
category_sales = df.groupby('category')['purchase_count'].sum().sort_values(ascending=False)
print("\n2.2 Total Purchase Count by Category:")
print("-" * 40)
print(category_sales)

# 2.3 Device type user percentage
device_percentage = df['device_type'].value_counts(normalize=True).round(4) * 100
print("\n2.3 Device Type User Percentage:")
print("-" * 40)
for device, pct in device_percentage.items():
    print(f"{device}: {pct:.1f}%")

# 2.4 Category with highest return rate
return_rates = []
for category in df['category'].unique():
    cat_data = df[df['category'] == category]
    return_rate = (cat_data['is_return'] == '是').mean() * 100
    return_rates.append({'category': category, 'return_rate': return_rate})

return_rates_df = pd.DataFrame(return_rates).sort_values('return_rate', ascending=False)
print("\n2.4 Return Rate by Category:")
print("-" * 40)
for _, row in return_rates_df.iterrows():
    print(f"{row['category']}: {row['return_rate']:.1f}%")

highest_return_category = return_rates_df.iloc[0]['category']
highest_return_rate = return_rates_df.iloc[0]['return_rate']
print(f"\nHighest return rate category: {highest_return_category} ({highest_return_rate:.1f}%)")

# ======================
# 3. Data Visualization (40 points)
# ======================

print("\n" + "=" * 50)
print("3. Data Visualization")
print("=" * 50)

# Create a figure with 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('E-commerce Purchase Data Analysis', fontsize=16, y=0.95)

# 3.1 Bar chart: Age group vs average purchase amount
ax1 = axes[0, 0]
age_order = ['18-25', '26-35', '36-50', '50+']
age_data = age_group_stats.reindex(age_order)
bars1 = ax1.bar(age_data.index, age_data['mean'], color='#3498db', alpha=0.7)

ax1.set_title('不同年龄段用户平均消费对比', fontsize=14)
ax1.set_xlabel('年龄段', fontsize=12)
ax1.set_ylabel('平均消费金额（元）', fontsize=12)
ax1.set_ylim(0, age_data['mean'].max() * 1.2)

# Add data labels
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 3,
             f'{height:.0f}', ha='center', va='bottom')

# 3.2 Pie chart: Category sales distribution
ax2 = axes[0, 1]
colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
wedges, texts, autotexts = ax2.pie(
    category_sales.values,
    labels=category_sales.index,
    colors=colors,
    autopct='%1.1f%%',
    startangle=90
)
ax2.set_title('各类商品销量分布', fontsize=14)
plt.setp(autotexts, size=10, weight='bold')

# 3.3 Bar chart: Device type user count
ax3 = axes[1, 0]
device_counts = df['device_type'].value_counts()
colors_device = ['#e74c3c', '#3498db', '#2ecc71']
bars3 = ax3.bar(device_counts.index, device_counts.values, color=colors_device, alpha=0.7)

ax3.set_title('不同设备访问用户数', fontsize=14)
ax3.set_xlabel('设备类型', fontsize=12)
ax3.set_ylabel('用户数量', fontsize=12)
ax3.set_ylim(0, device_counts.max() * 1.2)

# Add data labels
for bar in bars3:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 5,
             f'{height}', ha='center', va='bottom')

# 3.4 Grouped bar chart: Return status by category
ax4 = axes[1, 1]
categories = df['category'].unique()
return_counts = []
no_return_counts = []

for cat in categories:
    cat_data = df[df['category'] == cat]
    return_counts.append((cat_data['is_return'] == '是').sum())
    no_return_counts.append((cat_data['is_return'] == '否').sum())

x = np.arange(len(categories))
width = 0.35

bars4a = ax4.bar(x - width/2, no_return_counts, width, label='未退货', color='#3498db', alpha=0.7)
bars4b = ax4.bar(x + width/2, return_counts, width, label='退货', color='#e74c3c', alpha=0.7)

ax4.set_title('各类商品退货情况', fontsize=14)
ax4.set_xlabel('商品类别', fontsize=12)
ax4.set_ylabel('数量', fontsize=12)
ax4.set_xticks(x)
ax4.set_xticklabels(categories)
ax4.legend()

# Adjust layout
plt.tight_layout(rect=[0, 0.03, 1, 0.92])

# Save and show the plot
plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'data_visualization.png'")
plt.show()

# Save processed data
df.to_csv('processed_purchase_data.csv', index=False, encoding='utf-8-sig')
print("Processed data saved as 'processed_purchase_data.csv'")
print("\n" + "=" * 50)
print("Analysis completed successfully!")
print("=" * 50)
