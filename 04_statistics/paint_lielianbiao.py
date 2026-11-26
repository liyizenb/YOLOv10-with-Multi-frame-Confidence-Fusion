import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# ==========================================
# 1. 准备数据 (基于你的运行结果)
# ==========================================
# a: Both Correct, b: Old Correct Only
# c: New Correct Only, d: Both Wrong
a, b = 1244, 118
c, d = 436, 344

# 构建矩阵数据
# 行：旧模型 (Correct, Wrong)
# 列：新模型 (Correct, Wrong)
matrix_data = np.array([[a, b], 
                        [c, d]])

# ==========================================
# 2. 定制显示的文字标签
# ==========================================
# 我们希望方格里不仅显示数字，还显示它是啥意思
# 格式： "数量\n(占比%)\n说明"
total = np.sum(matrix_data)

labels = np.array([
    [f"{a}\n({a/total:.1%})\nBoth Correct\n(Agreement)", 
     f"{b}\n({b/total:.1%})\nOld Correct Only\n(Regression)"],
    
    [f"{c}\n({c/total:.1%})\nOMF Correct Only\n(Improvement)", 
     f"{d}\n({d/total:.1%})\nBoth Wrong\n(Agreement)"]
])

# ==========================================
# 3. 绘图设置
# ==========================================
plt.figure(figsize=(8, 6), dpi=150) # 设置画布大小和清晰度
sns.set_context("paper", font_scale=1.2) # 设置为论文风格，字体稍大

# 定义颜色：主要用蓝色系，但为了突出“进步(c)”，我们可以稍微调整颜色映射
# 这里使用 'YlGnBu' (黄-绿-蓝) 渐变，看起来比较高级
# fmt='' 是因为我们自己手动构建了 labels 数组
ax = sns.heatmap(matrix_data, annot=labels, fmt='', cmap='Blues', 
                 cbar=True, square=True, linewidths=1.5, linecolor='white',
                 annot_kws={"weight": "bold", "size": 12})

# ==========================================
# 4. 调整坐标轴和标题
# ==========================================
# 设置坐标轴标签
ax.set_xlabel("Proposed Model (OMF-Strategy)", fontsize=14, labelpad=10, weight='bold')
ax.set_ylabel("Baseline Model", fontsize=14, labelpad=10, weight='bold')

# 设置刻度标签 (Correct 在前，Wrong 在后)
ax.set_xticklabels(['Correct', 'Wrong'], fontsize=12)
ax.set_yticklabels(['Correct', 'Wrong'], fontsize=12, rotation=0) # 纵轴文字横向显示

# 添加标题
plt.title("McNemar Contingency Table\n(Model Comparison)", fontsize=16, pad=20)

# ==========================================
# 5. 保存与展示
# ==========================================
plt.tight_layout()

# 保存为高清图片，适合插入 LaTeX
plt.savefig('mcnemar_table.png', dpi=300, bbox_inches='tight')
plt.savefig('mcnemar_table.pdf', bbox_inches='tight') # PDF 格式是矢量图，放大不失真

print("绘图完成！图片已保存为 mcnemar_table.png 和 mcnemar_table.pdf")
plt.show()