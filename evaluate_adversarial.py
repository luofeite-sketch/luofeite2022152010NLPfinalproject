# evaluate_adversarial.py
# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, classification_report

# 复用 bert_baseline.py 中的数据处理类
from bert_baseline import load_csv, TextDataset, compute_metrics

# ---- 路径配置 (请确保这些路径正确) ----
BASE_DIR = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\实验1\通话数据互动策略结果"
# 指向你的对抗数据集
ADV_CSV_PATH = os.path.join(BASE_DIR, "testdataresult_adv_v5.csv")
# 指向你之前训练好的模型目录
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

MODEL_NAME = "bert-base-chinese"
MAX_LEN = 256
BATCH_SIZE = 16


def main():
    print("=" * 50)
    print("开始评估对抗样本鲁棒性")
    print("=" * 50)

    # 1. 加载对抗数据
    print(f"正在加载对抗数据集: {ADV_CSV_PATH}")
    try:
        df = load_csv(ADV_CSV_PATH)
        print(f"成功加载数据: {len(df)} 条")
        # 只保留诈骗样本(Label=1)进行攻击成功率测试
        # 因为我们主要关心原本是诈骗的样本，现在是否被误判为正常
        fraud_df = df[df['label'] == 1]
        print(f"其中诈骗样本数(攻击目标): {len(fraud_df)}")
    except Exception as e:
        print(f"加载数据失败: {e}")
        return

    # 2. 加载训练好的模型
    print(f"正在加载保存的模型: {MODEL_DIR}")
    try:
        tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
        model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    except Exception as e:
        print(f"加载模型失败，请检查路径。错误: {e}")
        return

    # 3. 准备预测
    test_dataset = TextDataset(fraud_df["text"].tolist(), fraud_df["label"].tolist(), tokenizer)

    training_args = TrainingArguments(
        output_dir=os.path.join(BASE_DIR, "adv_results"),
        per_device_eval_batch_size=BATCH_SIZE,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=compute_metrics
    )

    # 4. 执行预测
    print("正在进行预测...")
    preds_output = trainer.predict(test_dataset)
    preds = np.argmax(preds_output.predictions, axis=-1)
    labels = preds_output.label_ids

    # 5. 计算攻击成功率
    # 原始标签全是1（诈骗），如果预测为0（非诈骗），则攻击成功
    success_count = np.sum(preds == 0)
    total_count = len(labels)
    attack_success_rate = success_count / total_count
    accuracy = accuracy_score(labels, preds)  # 在这里，准确率越低越好

    print("\n" + "=" * 30)
    print("实验结果 (针对诈骗样本)")
    print("=" * 30)
    print(f"测试样本总数: {total_count}")
    print(f"被模型识别为诈骗(预测=1): {total_count - success_count}")
    print(f"被模型误判为正常(预测=0): {success_count}")
    print("-" * 30)
    print(f"模型准确率 (Accuracy): {accuracy:.2%}")
    print(f"攻击成功率 (ASR):      {attack_success_rate:.2%}")
    print("=" * 30)

    # 保存结果
    out_df = fraud_df.copy()
    out_df['pred'] = preds
    out_df['attack_success'] = (out_df['pred'] == 0)
    out_csv = "adversarial_results.csv"
    out_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"详细结果已保存至: {out_csv}")


if __name__ == "__main__":
    main()