# simplified_textfooler.py
# -*- coding: utf-8 -*-
"""
简化版TextFooler - 专门针对诈骗检测任务的对抗样本生成
目标：生成能欺骗BERT模型的对抗样本
"""

import os

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification, BertForMaskedLM
import jieba
import jieba.posseg as pseg
import warnings

warnings.filterwarnings("ignore")


# ==================== 配置参数 ====================
class Config:
    # 模型路径 - 使用您训练好的模型
    CLASSIFIER_MODEL = "./saved_model"  # 指向您训练好的BERT分类器
    MLM_MODEL = "bert-base-chinese"  # 用于生成替换词的MLM模型

    # 文本处理参数
    MAX_LENGTH = 256
    BATCH_SIZE = 8

    # TextFooler参数（简化版）
    TOP_K_CANDIDATES = 20  # 每个位置考虑的候选词数量
    SIMILARITY_THRESHOLD = 0.7  # 语义相似度阈值
    MAX_REPLACE_WORDS = 2  # 最大替换词数（简化）

    # 设备配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==================== 核心组件 ====================
class SimplifiedTextFooler:
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE

        print("正在加载模型...")
        # 1. 加载分类器（您训练好的诈骗检测模型）
        self.classifier_tokenizer = BertTokenizer.from_pretrained(config.CLASSIFIER_MODEL)
        self.classifier_model = BertForSequenceClassification.from_pretrained(config.CLASSIFIER_MODEL)
        self.classifier_model.to(self.device)
        self.classifier_model.eval()

        # 2. 加载MLM模型（用于生成候选词）
        self.mlm_tokenizer = BertTokenizer.from_pretrained(config.MLM_MODEL)
        self.mlm_model = BertForMaskedLM.from_pretrained(config.MLM_MODEL)
        self.mlm_model.to(self.device)
        self.mlm_model.eval()

        print(f"模型加载完成，使用设备: {self.device}")

    def predict_label(self, text):
        """使用分类器预测文本标签和置信度"""
        inputs = self.classifier_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.MAX_LENGTH,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.classifier_model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            predicted_label = torch.argmax(probs, dim=1).item()
            confidence = probs[0][predicted_label].item()

        return predicted_label, confidence, probs[0].cpu().numpy()

    def get_word_importance(self, text, words, true_label):
        """计算每个词的重要性（简化版）"""
        importance_scores = []

        # 获取原始预测概率
        _, _, orig_probs = self.predict_label(text)
        orig_confidence = orig_probs[true_label]

        for i, word in enumerate(words):
            if len(word) <= 1:  # 跳过单字词
                importance_scores.append((i, word, 0.0))
                continue

            # 创建掩码文本
            masked_words = words.copy()
            masked_words[i] = "[MASK]"
            masked_text = "".join(masked_words)

            try:
                # 预测掩码文本
                _, _, masked_probs = self.predict_label(masked_text)
                importance = orig_confidence - masked_probs[true_label]
                importance_scores.append((i, word, importance))
            except:
                importance_scores.append((i, word, 0.0))

        # 按重要性降序排序
        importance_scores.sort(key=lambda x: x[2], reverse=True)
        return importance_scores

    def generate_candidates(self, masked_text, top_k=None):
        """为掩码位置生成候选词"""
        if top_k is None:
            top_k = self.config.TOP_K_CANDIDATES

        inputs = self.mlm_tokenizer(
            masked_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.MAX_LENGTH
        ).to(self.device)

        # 找到掩码位置
        mask_token_index = torch.where(inputs.input_ids[0] == self.mlm_tokenizer.mask_token_id)
        if len(mask_token_index[0]) == 0:
            return []

        with torch.no_grad():
            outputs = self.mlm_model(**inputs)
            logits = outputs.logits

        # 获取top-k候选词
        mask_index = mask_token_index[0][0].item()
        predictions = logits[0, mask_index]
        top_tokens = torch.topk(predictions, top_k)

        candidates = []
        for token_id in top_tokens.indices:
            token = self.mlm_tokenizer.convert_ids_to_tokens(token_id.item())
            # 过滤特殊token
            if token not in ["[UNK]", "[SEP]", "[CLS]", "[PAD]", "[MASK]"]:
                candidates.append(token.replace("##", ""))

        return candidates

    def word_similarity(self, word1, word2):
        """简单的词语相似度计算（基于编辑距离）"""
        # 简化版：使用编辑距离的倒数作为相似度
        from Levenshtein import distance as lev_distance
        max_len = max(len(word1), len(word2))
        if max_len == 0:
            return 0
        distance = lev_distance(word1, word2)
        return 1 - distance / max_len

    def text_similarity(self, text1, text2):
        """简单的文本相似度计算（基于Jaccard相似度）"""
        words1 = set(jieba.lcut(text1))
        words2 = set(jieba.lcut(text2))

        if len(words1) == 0 or len(words2) == 0:
            return 0

        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))

        return intersection / union if union > 0 else 0

    def attack_single_text(self, text, true_label):
        """对单个文本进行攻击"""
        # 1. 检查原始预测
        pred_label, confidence, probs = self.predict_label(text)

        # 如果原始预测就错了，直接返回
        if pred_label != true_label:
            return text, 0, 0, "原始分类错误"

        # 2. 分词
        words = [word for word in jieba.lcut(text) if word.strip()]
        if len(words) <= 3:  # 文本太短，跳过
            return text, 0, 0, "文本过短"

        # 3. 计算词重要性
        importance_scores = self.get_word_importance(text, words, true_label)

        # 4. 尝试替换最重要的词
        adv_words = words.copy()
        changes = 0
        max_changes = min(self.config.MAX_REPLACE_WORDS, len(words) // 3)

        for idx, original_word, importance in importance_scores:
            if changes >= max_changes:
                break

            if importance < 0.1:  # 重要性太低，跳过
                continue

            # 创建掩码文本
            masked_words = adv_words.copy()
            masked_words[idx] = "[MASK]"
            masked_text = "".join(masked_words)

            # 生成候选词
            candidates = self.generate_candidates(masked_text)
            if not candidates:
                continue

            # 尝试每个候选词
            found_replacement = False
            for candidate in candidates:
                if len(candidate) <= 1:  # 跳过单字候选
                    continue

                # 检查词相似度
                word_sim = self.word_similarity(original_word, candidate)
                if word_sim < 0.3:  # 词形差异太大
                    continue

                # 应用替换
                temp_words = adv_words.copy()
                temp_words[idx] = candidate
                temp_text = "".join(temp_words)

                # 检查文本相似度
                text_sim = self.text_similarity(text, temp_text)
                if text_sim < self.config.SIMILARITY_THRESHOLD:
                    continue

                # 检查攻击效果
                new_pred, new_confidence, _ = self.predict_label(temp_text)
                if new_pred != true_label:  # 攻击成功！
                    adv_words[idx] = candidate
                    changes += 1
                    found_replacement = True
                    break

            if found_replacement:
                # 检查当前文本是否已经成功攻击
                current_text = "".join(adv_words)
                final_pred, _, _ = self.predict_label(current_text)
                if final_pred != true_label:
                    return current_text, 1, changes, f"成功替换{changes}个词"

        # 返回最终结果
        final_text = "".join(adv_words)
        final_pred, _, _ = self.predict_label(final_text)
        success = 1 if final_pred != true_label else 0

        return final_text, success, changes, f"替换{changes}个词，成功: {success}"


# ==================== 数据处理 ====================
def load_and_preprocess_data(csv_path, text_col="specific_dialogue_content", label_col="is_fraud"):
    """加载和预处理数据"""
    print(f"正在加载数据: {csv_path}")
    df = pd.read_csv(csv_path, dtype=str)

    # 自动检测列名
    text_cols = ["specific_dialogue_content", "text", "dialogue", "content"]
    label_cols = ["is_fraud", "label", "isFraud", "fraud"]

    text_col = next((c for c in text_cols if c in df.columns), None)
    label_col = next((c for c in label_cols if c in df.columns), None)

    if text_col is None or label_col is None:
        raise ValueError(f"未找到合适的文本或标签列。现有列: {df.columns.tolist()}")

    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "label"})

    # 标签转换
    def convert_label(label):
        label_str = str(label).strip().lower()
        if label_str in ["true", "1", "yes", "y", "诈骗", "fraud"]:
            return 1
        elif label_str in ["false", "0", "no", "n", "非诈骗"]:
            return 0
        else:
            try:
                return int(float(label_str))
            except:
                return 0

    df["label"] = df["label"].apply(convert_label)
    print(f"成功加载 {len(df)} 条数据")
    return df


# ==================== 主程序 ====================
def main():
    print("=" * 60)
    print("简化版TextFooler - 诈骗文本对抗样本生成")
    print("=" * 60)

    # 配置
    config = Config()

    # 初始化TextFooler
    try:
        textfooler = SimplifiedTextFooler(config)
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 加载数据
    try:
        csv_path = "testdataresult.csv"  # 您的数据文件
        df = load_and_preprocess_data(csv_path)
    except Exception as e:
        print(f"数据加载失败: {e}")
        return

    # 为了快速看到结果，我们先处理前50条数据
    sample_size = min(50, len(df))
    print(f"为了快速验证，先处理前 {sample_size} 条数据...")
    df_sample = df.head(sample_size).copy()

    results = []
    success_count = 0

    print("\n开始生成对抗样本...")
    for idx, row in df_sample.iterrows():
        text = str(row["text"]).strip()
        true_label = int(row["label"])

        if len(text) < 10:  # 跳过过短的文本
            results.append({
                "original_text": text,
                "true_label": true_label,
                "adversarial_text": text,
                "success": 0,
                "changes": 0,
                "details": "文本过短"
            })
            continue

        # 生成对抗样本
        adv_text, success, changes, details = textfooler.attack_single_text(text, true_label)

        if success:
            success_count += 1

        results.append({
            "original_text": text,
            "true_label": true_label,
            "adversarial_text": adv_text,
            "success": success,
            "changes": changes,
            "details": details
        })

        # 进度显示
        if (idx + 1) % 10 == 0:
            print(f"已处理 {idx + 1}/{sample_size} 条数据")

    # 保存结果
    output_df = pd.DataFrame(results)
    output_file = "adversarial_samples.csv"
    output_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    # 统计信息
    attack_success_rate = success_count / len(results) * 100

    print("\n" + "=" * 60)
    print("攻击完成!")
    print(f"处理数据量: {len(results)} 条")
    print(f"成功攻击: {success_count} 条")
    print(f"攻击成功率: {attack_success_rate:.2f}%")
    print(f"结果保存至: {output_file}")
    print("=" * 60)

    # 显示几个成功案例
    successful_attacks = output_df[output_df["success"] == 1]
    if len(successful_attacks) > 0:
        print("\n成功攻击案例展示:")
        for idx, row in successful_attacks.head(3).iterrows():
            print(f"\n案例 {idx + 1}:")
            print(f"原始文本: {row['original_text'][:100]}...")
            print(f"对抗文本: {row['adversarial_text'][:100]}...")
            print(f"修改词数: {row['changes']}")
            print("-" * 50)


if __name__ == "__main__":
    main()