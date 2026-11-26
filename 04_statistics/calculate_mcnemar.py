import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

def calculate_significance():
    # 1. 定义文件名
    file_old_model = 'dcs_predictions.csv'
    file_ground_truth = 'ground_truth_annotator1.csv'
    file_new_model = 'oamf_predictions.csv'

    try:
        # 2. 读取 CSV 文件
        print("正在读取数据文件...")
        df_old = pd.read_csv(file_old_model)
        df_true = pd.read_csv(file_ground_truth)
        df_new = pd.read_csv(file_new_model)

        # 3. 数据预处理与对齐 (关键步骤)
        # 我们只提取 ID列(folder) 和 预测结果列(pred)，并重命名以防冲突
        df_old = df_old[['folder', 'pred']].rename(columns={'pred': 'pred_old'})
        df_true = df_true[['folder', 'pred']].rename(columns={'pred': 'label'})
        df_new = df_new[['folder', 'pred']].rename(columns={'pred': 'pred_new'})

        # 清除可能存在的字符串空格 (例如 "layer-1 " 和 "layer-1")
        # 这一步是为了防止因格式问题导致的误判
        df_old['pred_old'] = df_old['pred_old'].astype(str).str.strip()
        df_true['label'] = df_true['label'].astype(str).str.strip()
        df_new['pred_new'] = df_new['pred_new'].astype(str).str.strip()

        # 4. 合并数据表 (Merge)
        # 使用 'folder' 列进行内连接，自动解决顺序错乱问题
        print("正在对齐植株ID并合并数据...")
        merged_df = df_true.merge(df_old, on='folder').merge(df_new, on='folder')
        
        print(f"成功匹配样本数: {len(merged_df)}")

        # 5. 判断预测是否正确
        # 创建布尔列：True表示预测正确，False表示错误
        merged_df['is_old_correct'] = merged_df['pred_old'] == merged_df['label']
        merged_df['is_new_correct'] = merged_df['pred_new'] == merged_df['label']

        # 6. 构建 McNemar 列联表 (Contingency Table)
        # 我们需要统计四种情况：
        # a: 旧对，新对
        # b: 旧对，新错 (模型退步)
        # c: 旧错，新对 (模型进步)
        # d: 旧错，新错
        
        a = len(merged_df[(merged_df['is_old_correct']) & (merged_df['is_new_correct'])])
        b = len(merged_df[(merged_df['is_old_correct']) & (~merged_df['is_new_correct'])])
        c = len(merged_df[(~merged_df['is_old_correct']) & (merged_df['is_new_correct'])])
        d = len(merged_df[(~merged_df['is_old_correct']) & (~merged_df['is_new_correct'])])

        # 构建 2x2 矩阵
        table = [[a, b],
                 [c, d]]

        # 7. 执行 McNemar 检验
        # exact=True 适用于样本量较小的情况，数据量大时结果也精准
        result = mcnemar(table, exact=True)

        # 8. 输出详细报告
        print("\n" + "="*40)
        print("      McNemar 检验结果报告")
        print("="*40)
        
        print(f"\n【列联表统计】")
        print(f"两者都对 (a): {a}")
        print(f"两者都错 (d): {d}")
        print(f"旧对新错 (b) [退步]: {b}")
        print(f"旧错新对 (c) [进步]: {c}")
        
        print(f"\n【核心指标】")
        print(f"旧模型准确率: {(a+b)/len(merged_df):.2%}")
        print(f"新模型准确率: {(a+c)/len(merged_df):.2%}")
        
        print(f"\n【统计检验】")
        print(f"Statistic: {result.statistic}")
        print(f"P-value  : {result.pvalue:.5e}") # 科学计数法，方便看极小值
        
        print("-" * 40)
        if result.pvalue < 0.05:
            print("结论: ✅ 差异显著 (P < 0.05)")
            print("说明新模型 (OMF策略) 对比旧模型有统计学意义上的显著提升。")
        else:
            print("结论: ❌ 差异不显著 (P >= 0.05)")
            print("说明目前的提升可能源于随机误差，或者测试集样本量不足。")
        print("="*40)

        # (可选) 将详细对比结果保存，方便查看哪些样本不一样
        # merged_df.to_csv('comparison_detail.csv', index=False)

    except FileNotFoundError as e:
        print(f"错误: 找不到文件 {e.filename}，请确保三个CSV文件都在当前目录下。")
    except Exception as e:
        print(f"发生未知错误: {e}")

if __name__ == "__main__":
    calculate_significance()