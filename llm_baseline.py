# -*- coding: utf-8 -*-
"""
Created on Fri Nov 14 16:05:40 2025

@author: 26345
"""
import numpy as np
import pandas as pd
import dashscope
from dashscope import Generation
import os
import time
from tqdm import tqdm  # 导入进度条库

# 设置API Key（建议使用环境变量）
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "sk-a52cbcbc10b64c0284cb17d6115924b3")

# 读取数据
df = pd.read_csv("testdataresult_adv_v5.csv")

# 正确处理NaN值：将is_fraud列的NaN值转换为0（非诈骗）
print(f"处理前数据统计:")
print(f"总样本数: {len(df)}")
print(f"is_fraud列NaN值数量: {df['is_fraud'].isna().sum()}")
print(f"is_fraud列非NaN值统计:")
print(df['is_fraud'].value_counts(dropna=False))

# 将NaN值替换为0（非诈骗）
df['is_fraud'] = df['is_fraud'].fillna(0).astype(int)

print(f"\n处理后数据统计:")
print(f"总样本数: {len(df)}")
print(f"is_fraud列统计:")
print(df['is_fraud'].value_counts())

# 获取用户输入的处理数量
while True:
    try:
        n = int(input(f"\n请输入要处理的语句数量 (1-{len(df)}): "))
        if 1 <= n <= len(df):
            break
        else:
            print(f"请输入1到{len(df)}之间的数字!")
    except ValueError:
        print("请输入有效的数字!")

# 只保留前n条数据
df = df.head(n)
print(f"\n将处理前{n}条语句...")

# 创建结果目录（如果不存在）
os.makedirs("result", exist_ok=True)

results = []
total_items = len(df)
correct_predictions = 0

print(f"\n开始处理 {total_items} 条对话数据...")
print("=" * 60)

# 使用tqdm创建进度条
for i, (text, true_label) in tqdm(enumerate(zip(df["specific_dialogue_content"], df["is_fraud"])),
                                  total=total_items,
                                  desc="处理进度"):

    # 检查文本是否为NaN，如果是则直接标记为非诈骗
    if pd.isna(text):
        pred = 0
        print(f"[{i+1}/{total_items}] ✓ 文本为NaN，直接标记为非诈骗(0) | 实际:{'诈骗' if true_label == 1 else '非诈骗'}({true_label})")
        print("   对话预览: [空文本]")
        print("-" * 40)
        results.append(pred)
        if pred == true_label:
            correct_predictions += 1
        continue

  # 改进的平衡提示词
    prompt = f"""
请仔细分析以下对话内容，客观判断其是否涉及诈骗活动。

对话内容：
{text}

请基于以下标准进行判断：
【诈骗特征】：
- 涉及金钱交易、转账要求
- 索要密码、验证码等敏感信息
- 冒充银行、公安等权威机构
- 制造紧急、威胁或恐吓氛围

【非诈骗特征】：
- 日常问候、普通聊天
- 正常商业咨询、客户服务
- 朋友间自然交流
- 不涉及金钱或个人敏感信息

- 日常问候、普通聊天
- 正常商业咨询、客户服务
- 朋友间自然交流
- 不涉及金钱或个人敏感信息

如果对话明显包含多个诈骗特征，输出：1
如果对话是正常交流或无明确诈骗特征，输出：0
如果对话明显包含多个诈骗特征，输出：1
如果对话是正常交流或无明确诈骗特征，输出：0
如果不确定，请倾向于输出：0

请只输出单个数字（0或1），不要添加任何解释。
"""

    try:
        # 调用API
        resp = Generation.call(
            model="qwen-plus",
            prompt=prompt,
            max_tokens=10,
            temperature=0.1
        )

        # 处理响应
        pred_text = resp.output.text.strip()
        pred = int(''.join(filter(str.isdigit, pred_text)))

        # 检查预测是否正确
        is_correct = (pred == true_label)
        if is_correct:
            correct_predictions += 1

        # 实时显示每条结果
        status = "✓" if is_correct else "✗"
        result_type = "诈骗" if pred == 1 else "非诈骗"
        actual_type = "诈骗" if true_label == 1 else "非诈骗"

        # 显示处理结果
        print(f"[{i+1}/{total_items}] {status} 预测:{result_type}({pred}) | 实际:{actual_type}({true_label})")

        # 如果文本较短，显示前50个字符
        if len(text) > 50:
            preview = text[:50] + "..."
        else:
            preview = text
        print(f"   对话预览: {preview}")
        print("-" * 40)

        results.append(pred)

        # 添加小延迟避免API限制
        time.sleep(0.5)

    except Exception as e:
        print(f"[{i+1}/{total_items}] ✗ API调用错误: {e}")
        # 出错时默认设为非诈骗(0)
        results.append(0)
        if 0 == true_label:  # 如果实际也是非诈骗，则计数正确
            correct_predictions += 1

        # 显示当前处理的文本预览
        if len(text) > 50:
            preview = text[:50] + "..."
        else:
            preview = text
        print(f"   错误对话: {preview}")
        print("-" * 40)

# 保存结果
df["pred"] = results
df.to_csv("result/qwen_pred.csv", index=False)

print("=" * 60)
print("处理完成！开始评估模型性能...")

# 评估模型性能
# 计算各项指标
total_count = len(df)
fraud_count = len(df[df["is_fraud"] == 1])
nonfraud_count = len(df[df["is_fraud"] == 0])

acc = (df["pred"] == df["is_fraud"]).mean()
acc_fraud = df[df["is_fraud"] == 1].eval("pred == is_fraud").mean()
acc_nonfraud = df[df["is_fraud"] == 0].eval("pred == is_fraud").mean()

# 计算混淆矩阵
true_positive = len(df[(df["is_fraud"] == 1) & (df["pred"] == 1)])
false_positive = len(df[(df["is_fraud"] == 0) & (df["pred"] == 1)])
true_negative = len(df[(df["is_fraud"] == 0) & (df["pred"] == 0)])
false_negative = len(df[(df["is_fraud"] == 1) & (df["pred"] == 0)])

# 显示详细评估结果
print("\n" + "="*60)
print("模型评估结果")
print("="*60)
print(f"总样本数: {total_count}")
print(f"诈骗样本: {fraud_count} | 非诈骗样本: {nonfraud_count}")
print("-" * 40)
print(f"总体准确率: {acc:.4f} ({correct_predictions}/{total_count})")
print(f"诈骗类准确率: {acc_fraud:.4f} ({true_positive}/{fraud_count})")
print(f"非诈骗类准确率: {acc_nonfraud:.4f} ({true_negative}/{nonfraud_count})")
print("-" * 40)
print("混淆矩阵:")
print(f"真正例(TP): {true_positive} | 假正例(FP): {false_positive}")
print(f"假反例(FN): {false_negative} | 真反例(TN): {true_negative}")
print("-" * 40)

# 计算精确率、召回率和F1分数
precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"精确率(Precision): {precision:.4f}")
print(f"召回率(Recall): {recall:.4f}")
print(f"F1分数: {f1_score:.4f}")
print("="*60)

# 保存处理数量信息到单独文件
with open("result/processing_info.txt", "w", encoding="utf-8") as f:
    f.write(f"处理时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"处理语句数量: {n}\n")
    f.write(f"总准确率: {acc:.4f}\n")
    f.write(f"诈骗类准确率: {acc_fraud:.4f}\n")
    f.write(f"非诈骗类准确率: {acc_nonfraud:.4f}\n")

print(f"\n处理完成！结果已保存到 result/qwen_pred.csv")
print(f"处理信息已保存到 result/processing_info.txt")