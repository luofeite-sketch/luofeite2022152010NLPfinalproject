# bert_baseline.py
# -*- coding: utf-8 -*-
import os

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 使用国内镜像

import json
import pandas as pd
import numpy as np
import torch
import shutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset

# ---- User config (修改为你的路径/参数) ----
BASE_DIR = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\实验1\通话数据互动策略结果"
CSV_PATH = os.path.join(BASE_DIR, "testdataresult.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "saved_model")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
METRICS_PATH = os.path.join(OUTPUT_DIR, "metrics.json")

MODEL_NAME = "bert-base-chinese"
NUM_LABELS = 2
EPOCHS = 3
BATCH_SIZE = 16  # 增加batch_size以利用GPU并行性
MAX_LEN = 256
LR = 2e-5
SEED = 42

# 自动检测设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"检测到设备: {DEVICE}")


# ---- 目录清理和创建 ----
def setup_directories():
    """清理并重新创建输出目录"""
    # 如果目录已存在且是文件，删除它
    if os.path.exists(OUTPUT_DIR) and os.path.isfile(OUTPUT_DIR):
        os.remove(OUTPUT_DIR)
        print(f"已删除文件: {OUTPUT_DIR}")

    # 如果目录存在，删除整个目录树
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
        print(f"已清理目录: {OUTPUT_DIR}")

    # 创建新目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"已创建目录: {OUTPUT_DIR}")


# ---- CSV loader (robust to label formats True/False/0/1/yes/no/中文) ----
def load_csv(path):
    df = pd.read_csv(path, dtype=str)
    text_cols = ["specific_dialogue_content", "text", "dialogue", "content"]
    label_cols = ["is_fraud", "label", "isFraud", "fraud"]

    text_col = next((c for c in text_cols if c in df.columns), None)
    label_col = next((c for c in label_cols if c in df.columns), None)

    if text_col is None or label_col is None:
        raise ValueError(f"未找到文本或标签列。CSV 列为: {df.columns.tolist()}")

    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "label"})

    lab = df["label"].astype(str).str.strip().str.lower()
    mapping = {"true": 1, "1": 1, "yes": 1, "y": 1, "诈骗": 1, "fraud": 1,
               "false": 0, "0": 0, "no": 0, "n": 0, "非诈骗": 0}
    mapped = lab.map(mapping)
    if mapped.isna().all():
        # fallback numeric
        try:
            df["label"] = lab.astype(float).round().astype(int)
        except:
            raise ValueError("标签列无法识别，请检查 label 列内容")
    else:
        df["label"] = mapped
        if df["label"].isna().any():
            # try numeric for leftovers
            try:
                mask = df["label"].isna()
                df.loc[mask, "label"] = df.loc[mask, "label"].astype(float).astype(int)
            except:
                raise ValueError("标签列包含无法识别的值，请检查 CSV")
    df["label"] = df["label"].astype(int)
    return df


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary', zero_division=0
    )
    per_class = classification_report(labels, preds, output_dict=True, zero_division=0)
    acc_nonfraud = per_class.get("0", {}).get("precision", 0.0)
    acc_fraud = per_class.get("1", {}).get("precision", 0.0)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy_nonfraud": float(acc_nonfraud),
        "accuracy_fraud": float(acc_fraud)
    }


# ---- 改写 make_training_args 兼容最新 transformers 4.57+ ----
def make_training_args(kwargs):
    """
    根据用户 kwargs 创建 TrainingArguments，保证与 transformers 4.57+ 兼容。
    自动修正 load_best_model_at_end 的 save_strategy 与 eval_strategy。
    """
    kw = dict(kwargs)

    # 最新 transformers 使用 eval_strategy
    if "evaluation_strategy" in kw:
        kw["eval_strategy"] = kw.pop("evaluation_strategy")

    # load_best_model_at_end 需要 save_strategy 与 eval_strategy 相同
    if kw.get("load_best_model_at_end", False):
        eval_strat = kw.get("eval_strategy", "no")
        kw["save_strategy"] = eval_strat

    return TrainingArguments(**kw)


def main():
    print("=" * 50)
    print("开始BERT模型训练")
    print("=" * 50)

    # 设置目录
    setup_directories()

    # 检查GPU信息
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
    else:
        print("警告: 未检测到GPU，将使用CPU训练（速度较慢）")

    # 加载数据
    df = load_csv(CSV_PATH)
    print(f"加载数据: 总行数={len(df)}, 欺诈={len(df[df['label'] == 1])}, 正常={len(df[df['label'] == 0])}")

    texts = df["text"].tolist()
    labels = df["label"].tolist()

    # 数据分割
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    print(f"训练集={len(X_train)}, 测试集={len(X_test)}")

    # 加载tokenizer和模型
    print("加载BERT tokenizer和模型...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    # 创建模型并移动到设备
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    model = model.to(DEVICE)  # 重要：将模型移动到GPU

    # 创建数据集
    train_dataset = TextDataset(X_train, y_train, tokenizer)
    test_dataset = TextDataset(X_test, y_test, tokenizer)

    # 训练参数
    kwargs = {
        "output_dir": OUTPUT_DIR,
        "num_train_epochs": EPOCHS,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": BATCH_SIZE,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "learning_rate": LR,
        "logging_dir": LOG_DIR,
        "logging_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
        "seed": SEED,
        "save_total_limit": 2,
        "report_to": "none",  # 禁用TensorBoard报告以避免目录问题
        "dataloader_pin_memory": False,  # 在某些系统上可以提高性能
    }

    training_args = make_training_args(kwargs)

    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    print("开始训练...")
    train_result = trainer.train()
    print("训练完成, 评估中...")

    # 评估模型
    metrics = trainer.evaluate()
    print("评估结果:", metrics)

    # 保存评估指标
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"train_result": train_result.metrics, "eval_metrics": metrics}, f, ensure_ascii=False, indent=4)

    # 保存最终模型和tokenizer（重要：这是TextFooler需要的）
    print("保存最终模型...")
    trainer.save_model(OUTPUT_DIR)  # 保存模型文件
    tokenizer.save_pretrained(OUTPUT_DIR)  # 保存tokenizer

    # 生成预测结果
    preds_output = trainer.predict(test_dataset)
    preds = np.argmax(preds_output.predictions, axis=-1)
    out_df = pd.DataFrame({"text": X_test, "true": y_test, "pred": preds})
    out_df["correct"] = (out_df["true"] == out_df["pred"]).astype(int)
    out_csv = os.path.join(OUTPUT_DIR, "predictions_detailed.csv")
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("=" * 50)
    print("训练完成!")
    print(f"模型保存至: {OUTPUT_DIR}")
    print(f"评估指标: {METRICS_PATH}")
    print(f"预测结果: {out_csv}")

    # 显示最终准确率
    final_accuracy = metrics.get("eval_accuracy", 0)
    print(f"最终测试准确率: {final_accuracy:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()