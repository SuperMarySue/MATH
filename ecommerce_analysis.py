import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 数据处理 ====================
print("=" * 50)
print("1. 数据处理")
print("=" * 50)

# 读取CSV文件
df = pd.read_csv('ecommerce_data.csv')

# 查看数据基本信息
print("\n数据基本信息：")
print(f"数据形状: {df.shape}")
print(f"\n列名: {list(df.columns)}")
print(f"\n数据类型:\n{df.dtypes}")
print(f"\n缺失值统计:\n{df.isnull().sum()}")

# 处理缺失值（本数据集没有缺失值，但展示处理方法）
if df.isnull().sum().sum() > 0:
    # 数值型列用均值填充
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    # 类别型列用众数填充
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    print("\n缺失值已处理")
else:
    print("\n数据集中无缺失值")

# 添加新列 avg_order_value（平均订单金额）
df['avg_order_value'] = df['purchase_amount'] / df['purchase_count']
print(f"\n已添加 avg_order_value 列")
print(df[['user_id', 'purchase_amount', 'purchase_count', 'avg_order_value']].head())

# 筛选出消费金额 > 100元的用户数据
df_high_value = df[df['purchase_amount'] > 100].copy()
print(f"\n消费金额 > 100元的用户数: {len(df_high_value)}")
print(df_high_value[['user_id', 'purchase_amount', 'category']].head())

# ==================== 2. 统计分析 ====================
print("\n" + "=" * 50)
print("2. 统计分析")
print("=" * 50)

# 计算不同年龄段的平均消费金额，并排序
age_avg_amount = df.groupby('age_group')['purchase_amount'].mean().sort_values(ascending=False)
print("\n不同年龄段的平均消费金额（降序）：")
print(age_avg_amount)

# 统计各商品类别的总销量（purchase_count总和）
category_total_sales = df.groupby('category')['purchase_count'].sum().sort_values(ascending=False)
print("\n各商品类别的总销量：")
print(category_total_sales)

# 分析不同设备的用户占比（百分比）
device_percentage = df['device_type'].value_counts(normalize=True) * 100
print("\n不同设备的用户占比：")
for device, pct in device_percentage.items():
    print(f"{device}: {pct:.1f}%")

# 计算退货率最高的商品类别
return_rate = df.groupby('category').apply(
    lambda x: (x['is_return'] == '是').sum() / len(x) * 100
).sort_values(ascending=False)
print("\n各商品类别的退货率：")
for cat, rate in return_rate.items():
    print(f"{cat}: {rate:.1f}%")
print(f"\n退货率最高的商品类别: {return_rate.index[0]} ({return_rate.iloc[0]:.1f}%)")

# ==================== 3. 数据可视化 ====================
print("\n" + "=" * 50)
print("3. 数据可视化")
print("=" * 50)

# 创建图形
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('电商用户数据分析报告', fontsize=16, fontweight='bold')

# (1) 年龄段消费分布柱状图
ax1 = axes[0, 0]
age_order = ['18-25', '26-35', '36-50', '50+']
age_avg_ordered = age_avg_amount.reindex(age_order)
bars1 = ax1.bar(age_avg_ordered.index, age_avg_ordered.values, color='#4CAF50', edgecolor='black')
ax1.set_xlabel('年龄段', fontsize=12)
ax1.set_ylabel('平均消费金额（元）', fontsize=12)
ax1.set_title('不同年龄段用户平均消费对比', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)
# 添加数据标签
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}', ha='center', va='bottom', fontsize=10)

# (2) 商品类别销量占比饼图
ax2 = axes[0, 1]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
wedges, texts, autotexts = ax2.pie(category_total_sales.values, 
                                     labels=category_total_sales.index,
                                     autopct='%1.1f%%',
                                     colors=colors,
                                     startangle=90,
                                     explode=[0.02]*len(category_total_sales))
ax2.set_title('各类商品销量分布', fontsize=14, fontweight='bold')
for autotext in autotexts:
    autotext.set_fontsize(11)
    autotext.set_fontweight('bold')

# (3) 设备类型条形图
ax3 = axes[1, 0]
device_counts = df['device_type'].value_counts()
colors_device = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars3 = ax3.bar(device_counts.index, device_counts.values, color=colors_device, edgecolor='black')
ax3.set_xlabel('设备类型', fontsize=12)
ax3.set_ylabel('用户数量', fontsize=12)
ax3.set_title('不同设备访问用户数', fontsize=14, fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
# 添加数据标签
for bar in bars3:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontsize=10)

# (4) 退货情况分析柱状图（分组柱状图）
ax4 = axes[1, 1]
# 准备数据
return_data = df.groupby(['category', 'is_return']).size().unstack(fill_value=0)
categories = return_data.index
x = np.arange(len(categories))
width = 0.35

bars_return = ax4.bar(x - width/2, return_data['是'], width, label='退货', color='#FF6B6B', edgecolor='black')
bars_no_return = ax4.bar(x + width/2, return_data['否'], width, label='未退货', color='#4CAF50', edgecolor='black')

ax4.set_xlabel('商品类别', fontsize=12)
ax4.set_ylabel('数量', fontsize=12)
ax4.set_title('各类商品退货情况', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(categories)
ax4.legend(loc='upper right')
ax4.grid(axis='y', alpha=0.3)

# 添加数据标签
for bar in bars_return:
    height = bar.get_height()
    if height > 0:
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height)}', ha='center', va='bottom', fontsize=9)
for bar in bars_no_return:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('ecommerce_analysis.png', dpi=150, bbox_inches='tight')
print("\n图表已保存为: ecommerce_analysis.png")
plt.show()

print("\n" + "=" * 50)
print("分析完成！")
print("=" * 50)
