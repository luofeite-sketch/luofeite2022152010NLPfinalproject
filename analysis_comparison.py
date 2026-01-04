# analysis_comparison.py
# -*- coding: utf-8 -*-
import pandas as pd
import re
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ---- 路径配置 ----
BASE_DIR = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\实验1\通话数据互动策略结果"
ORIGINAL_FILE = os.path.join(BASE_DIR, "testdataresult.csv")
# 这里一定要填你那个让准确率跌到76%的文件！
ADVERSARIAL_FILE = os.path.join(BASE_DIR, "aggressive_adv_data.csv")

# 设置中文字体 (避免乱码)
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def classify_sentence_rule_based(sentence):
    """
    基于规则的简单行为分类器 (复用 dialogue_analysis.py 的逻辑)
    """
    sentence = str(sentence)
    if any(word in sentence for word in ['吗', '怎么', '如何', '能不能', '可以吗', '请问', '？']):
        return '请求(Request)'
    elif any(word in sentence for word in ['是', '有', '在', '需要', '应该', '可以', '流程', '核对']):
        return '陈述(Statement)'
    elif any(word in sentence for word in ['好的', '是的', '对', '没错', '同意']):
        return '确认(Confirm)'
    elif any(word in sentence for word in ['不', '没有', '不行', '不能', '拒绝']):
        return '拒绝(Reject)'
    else:
        return '其他(Other)'


def extract_and_classify(df, is_adversarial=False):
    """
    提取并分类
    - 原始数据：提取 left: 部分
    - 对抗数据：分析全文本
    """
    categories = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"处理数据 (对抗样本={is_adversarial})"):
        text = row['specific_dialogue_content']
        if pd.isna(text):
            continue

        sentences_to_analyze = []

        if not is_adversarial:
            # 原始数据：提取 left (诈骗者)
            left_pattern = r'left:\s*([^right]*?(?=right:|$))'
            matches = re.findall(left_pattern, text, re.IGNORECASE)
            sentences_to_analyze.extend(matches)
        else:
            # 对抗数据：没有标准格式，按句号/换行符切分后分析
            # 或者是直接分析整段
            parts = re.split(r'[。\n；;]', text)
            sentences_to_analyze.extend([p for p in parts if len(p) > 2])

        # 分类
        for s in sentences_to_analyze:
            cat = classify_sentence_rule_based(s)
            categories.append(cat)

    return pd.Series(categories).value_counts(normalize=True)


def main():
    print("=" * 50)
    print("开始行为策略对比分析")
    print("=" * 50)

    # 1. 加载原始数据
    print(f"读取原始数据: {ORIGINAL_FILE}")
    df_orig = pd.read_csv(ORIGINAL_FILE)
    # 只看诈骗数据
    df_orig = df_orig[df_orig['is_fraud'].astype(str).str.lower().isin(['true', '1'])]
    dist_orig = extract_and_classify(df_orig, is_adversarial=False)

    # 2. 加载对抗数据
    print(f"读取对抗数据: {ADVERSARIAL_FILE}")
    if not os.path.exists(ADVERSARIAL_FILE):
        print(f"错误：找不到文件 {ADVERSARIAL_FILE}")
        return
    df_adv = pd.read_csv(ADVERSARIAL_FILE)
    dist_adv = extract_and_classify(df_adv, is_adversarial=True)

    # 3. 合并数据准备绘图
    # 确保索引一致
    all_indices = list(set(dist_orig.index) | set(dist_adv.index))

    plot_data = []
    for idx in all_indices:
        plot_data.append({'Category': idx, 'Ratio': dist_orig.get(idx, 0), 'Type': '原始诈骗 (Original)'})
        plot_data.append({'Category': idx, 'Ratio': dist_adv.get(idx, 0), 'Type': '对抗样本 (Adversarial)'})

    df_plot = pd.DataFrame(plot_data)

    # 4. 画图
    print("\n正在生成对比图...")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_plot, x='Category', y='Ratio', hue='Type', palette=['#ff9999', '#66b3ff'])

    plt.title('对抗攻击前后的对话行为分布变化', fontsize=14)
    plt.xlabel('对话行为类别', fontsize=12)
    plt.ylabel('出现频率 (占比)', fontsize=12)
    plt.grid(axis='y', alpha=0.3)

    save_path = os.path.join(BASE_DIR, "behavior_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"分析完成！图片已保存至: {save_path}")
    print("请查看图片：如果'请求(Request)'在对抗样本中显著下降，说明你的攻击成功隐藏了意图！")


if __name__ == "__main__":
    main()