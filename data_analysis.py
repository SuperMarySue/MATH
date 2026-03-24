import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

user_ids = [f'U{1000 + i}' for i in range(200)]
age_groups = np.random.choice(['18-25', '26-35', '36-50', '50+'], size=200, p=[0.25, 0.35, 0.25, 0.15])
genders = np.random.choice(['男', '女'], size=200)
categories = np.random.choice(['服装', '数码', '食品', '美妆'], size=200)
purchase_amounts = np.round(np.random.uniform(20, 500, size=200), 1)
purchase_counts = np.random.randint(1, 10, size=200)
device_types = np.random.choice(['手机', '电脑', '平板'], size=200, p=[0.6, 0.25, 0.15])
purchase_dates = pd.date_range(start='2024-01-01', periods=200, freq='D').strftime('%Y-%m-%d')
is_returns = np.random.choice(['是', '否'], size=200, p=[0.15, 0.85])

data = pd.DataFrame({
    'user_id': user_ids,
    'age_group': age_groups,
    'gender': genders,
    'category': categories,
    'purchase_amount': purchase_amounts,
    'purchase_count': purchase_counts,
    'device_type': device_types,
    'purchase_date': purchase_dates,
    'is_return': is_returns
})

data.loc[5:8, 'purchase_amount'] = np.nan
data.loc[10:12, 'gender'] = np.nan

data.to_csv('user_purchase_data.csv', index=False, encoding='utf-8-sig')
print("=" * 60)
print("【任务1：数据处理】")
print("=" * 60)

print("\n1.1 读取CSV文件，查看数据基本信息：")
df = pd.read_csv('user_purchase_data.csv')
print(f"\n数据形状：{df.shape[0]}行 x {df.shape[1]}列")
print(f"\n列名：{list(df.columns)}")
print(f"\n数据类型：\n{df.dtypes}")
print(f"\n缺失值统计：\n{df.isnull().sum()}")

print("\n1.2 处理缺失值：")
print(f"处理前缺失值数量：\n{df.isnull().sum()}")
df['purchase_amount'] = df['purchase_amount'].fillna(df['purchase_amount'].mean())
df['gender'] = df['gender'].fillna(df['gender'].mode()[0])
print(f"\n处理后缺失值数量：\n{df.isnull().sum()}")

print("\n1.3 添加新列 avg_order_value（平均订单金额）：")
df['avg_order_value'] = df['purchase_amount'] / df['purchase_count']
print(df[['user_id', 'purchase_amount', 'purchase_count', 'avg_order_value']].head(10))

print("\n1.4 筛选消费金额 > 100元的用户数据：")
df_high_value = df[df['purchase_amount'] > 100].copy()
print(f"筛选后数据量：{len(df_high_value)}条记录")
print(df_high_value.head())

print("\n" + "=" * 60)
print("【任务2：统计分析】")
print("=" * 60)

print("\n2.1 不同年龄段的平均消费金额（排序）：")
age_avg_amount = df.groupby('age_group')['purchase_amount'].mean().sort_values(ascending=False)
print(age_avg_amount.round(2))

print("\n2.2 各商品类别的总销量：")
category_sales = df.groupby('category')['purchase_count'].sum().sort_values(ascending=False)
print(category_sales)

print("\n2.3 不同设备的用户占比：")
device_ratio = df['device_type'].value_counts(normalize=True) * 100
print(device_ratio.round(2).astype(str) + '%')

print("\n2.4 退货率最高的商品类别：")
return_rate = df.groupby('category')['is_return'].apply(lambda x: (x == '是').sum() / len(x) * 100)
return_rate_sorted = return_rate.sort_values(ascending=False)
print(return_rate_sorted.round(2).astype(str) + '%')
print(f"\n退货率最高的商品类别：{return_rate_sorted.index[0]}（{return_rate_sorted.iloc[0]:.2f}%）")

print("\n" + "=" * 60)
print("【任务3：数据可视化】")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

ax1 = axes[0, 0]
age_order = ['18-25', '26-35', '36-50', '50+']
age_avg_ordered = df.groupby('age_group')['purchase_amount'].mean().reindex(age_order)
bars1 = ax1.bar(age_avg_ordered.index, age_avg_ordered.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
ax1.set_xlabel('年龄段', fontsize=12)
ax1.set_ylabel('平均消费金额（元）', fontsize=12)
ax1.set_title('不同年龄段用户平均消费对比', fontsize=14, fontweight='bold')
for bar, value in zip(bars1, age_avg_ordered.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{value:.1f}', 
             ha='center', va='bottom', fontsize=10)
ax1.set_ylim(0, max(age_avg_ordered.values) * 1.15)

ax2 = axes[0, 1]
category_sales = df.groupby('category')['purchase_count'].sum()
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
wedges, texts, autotexts = ax2.pie(category_sales.values, labels=category_sales.index, 
                                    autopct='%.1f%%', colors=colors, startangle=90)
ax2.set_title('各类商品销量分布', fontsize=14, fontweight='bold')
for autotext in autotexts:
    autotext.set_fontsize(11)

ax3 = axes[1, 0]
device_counts = df['device_type'].value_counts()
colors2 = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars2 = ax3.bar(device_counts.index, device_counts.values, color=colors2)
ax3.set_xlabel('设备类型', fontsize=12)
ax3.set_ylabel('用户数量', fontsize=12)
ax3.set_title('不同设备访问用户数', fontsize=14, fontweight='bold')
for bar, value in zip(bars2, device_counts.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, str(value), 
             ha='center', va='bottom', fontsize=10)
ax3.set_ylim(0, max(device_counts.values) * 1.15)

ax4 = axes[1, 1]
return_pivot = df.groupby(['category', 'is_return']).size().unstack(fill_value=0)
return_pivot = return_pivot.reindex(columns=['否', '是'])
x = np.arange(len(return_pivot.index))
width = 0.35
bars_no = ax4.bar(x - width/2, return_pivot['否'], width, label='未退货', color='#4ECDC4')
bars_yes = ax4.bar(x + width/2, return_pivot['是'], width, label='退货', color='#FF6B6B')
ax4.set_xlabel('商品类别', fontsize=12)
ax4.set_ylabel('数量', fontsize=12)
ax4.set_title('各类商品退货情况', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(return_pivot.index)
ax4.legend()
for bar in bars_no:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, str(int(bar.get_height())), 
             ha='center', va='bottom', fontsize=9)
for bar in bars_yes:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, str(int(bar.get_height())), 
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('data_visualization.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n可视化图表已保存为 data_visualization.png")
print("\n所有任务完成！")
