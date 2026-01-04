# textfooler_chinese_fixed.py
# -*- coding: utf-8 -*-
"""
Fixed version of TextFooler for Chinese dialogue data.
"""

import argparse
from tqdm import tqdm
import pandas as pd
import numpy as np
import math
import torch
from transformers import BertTokenizerFast, BertForMaskedLM, BertForSequenceClassification
import jieba.posseg as pseg
from sentence_transformers import SentenceTransformer, util
import copy
import warnings
import os
import sys
import time

warnings.filterwarnings("ignore")

# -------------------- Config / Hyperparams --------------------
DEFAULT_MODEL_NAME = "./saved_model"
MLM_MODEL_NAME = "./saved_model"
SENT_TRANSFORMER = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\大作业\models\paraphrase-multilingual-MiniLM-L12-v2"

# 优化的参数
TOP_K_MLM = 20  # 减少候选词数量
SIM_THRESHOLD = 0.7
MAX_REPLACE_RATIO = 0.15
MAX_REPLACE_ABS = 2
POS_MATCH = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16

# 添加超时保护
MAX_PROCESSING_TIME = 300  # 单条文本最大处理时间（秒）


# ---------------------------------------------------------------

def load_data(csv_path, text_col="specific_dialogue_content", label_col="is_fraud"):
    """加载数据并添加调试信息"""
    print(f"正在加载数据: {csv_path}")
    df = pd.read_csv(csv_path, dtype=str)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV必须包含列: {text_col}, {label_col}. 找到的列: {df.columns.tolist()}")

    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "label"})

    # 标签映射
    lab = df["label"].astype(str).str.strip().str.lower()
    mapping = {"true": 1, "1": 1, "yes": 1, "y": 1, "诈骗": 1, "fraud": 1,
               "false": 0, "0": 0, "no": 0, "n": 0, "非诈骗": 0}
    mapped = lab.map(mapping)
    if mapped.isna().all():
        try:
            df["label"] = lab.astype(float).round().astype(int)
        except:
            raise ValueError("标签列无法识别")
    else:
        df["label"] = mapped.fillna(0).astype(int)

    print(f"成功加载 {len(df)} 行数据")
    return df


def sentence_similarity(model, s1, s2):
    """计算句子相似度，添加错误处理"""
    try:
        em1 = model.encode(s1, convert_to_tensor=True)
        em2 = model.encode(s2, convert_to_tensor=True)
        return float(util.cos_sim(em1, em2).item())
    except Exception as e:
        print(f"相似度计算错误: {e}")
        return 0.0


def get_pos_tags(text):
    """获取词性标注，添加保护"""
    try:
        words = []
        for w in pseg.cut(text):
            words.append((w.word, w.flag))
        return words
    except Exception as e:
        print(f"词性标注错误: {e}")
        return [(char, 'n') for char in text]  # 默认名词词性


def tokenize_chinese_chars(text, tokenizer):
    """分词，添加保护"""
    try:
        words = [w for w, _ in get_pos_tags(text)]
        return words
    except Exception as e:
        print(f"分词错误: {e}")
        return list(text)  # 回退到字符级分词


class ClassifierWrapper:
    def __init__(self, model_name_or_path=DEFAULT_MODEL_NAME, device=DEVICE):
        self.device = device
        print(f"加载分类器模型: {model_name_or_path}")
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name_or_path)
        self.model = BertForSequenceClassification.from_pretrained(model_name_or_path, num_labels=2).to(self.device)
        self.model.eval()
        print("分类器加载完成")

    def predict_proba(self, texts):
        """预测概率，添加批处理和错误处理"""
        try:
            if isinstance(texts, str):
                texts = [texts]

            inputs = self.tokenizer(texts, truncation=True, padding=True, max_length=512, return_tensors="pt").to(
                self.device)
            with torch.no_grad():
                out = self.model(**inputs)
                logits = out.logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            return probs[0] if len(probs) == 1 else probs
        except Exception as e:
            print(f"分类预测错误: {e}")
            return np.array([[0.5, 0.5]])


class MLMWrapper:
    def __init__(self, model_name_or_path=MLM_MODEL_NAME, device=DEVICE):
        self.device = device
        print(f"加载MLM模型: {model_name_or_path}")
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name_or_path)
        self.model = BertForMaskedLM.from_pretrained(model_name_or_path).to(self.device)
        self.model.eval()
        print("MLM加载完成")

    def predict_mask(self, text, top_k=TOP_K_MLM):
        """预测掩码词，添加错误处理"""
        try:
            inputs = self.tokenizer(text, return_tensors="pt", max_length=512).to(self.device)
            mask_token_index = (inputs.input_ids == self.tokenizer.mask_token_id).nonzero(as_tuple=True)

            if len(mask_token_index[0]) == 0:
                return []

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            mask_pos = (inputs.input_ids[0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_pos) == 0:
                return []

            tokens = []
            for pos in mask_pos:
                logits_for_mask = logits[0, pos]
                topk = torch.topk(logits_for_mask, min(top_k, 50))  # 限制最大数量
                token_ids = topk.indices.cpu().tolist()
                tokens.extend([self.tokenizer.convert_ids_to_tokens(tid) for tid in token_ids])

            return tokens[:top_k]  # 确保不超过top_k
        except Exception as e:
            print(f"MLM预测错误: {e}")
            return []


def textfooler_one_sentence(text, label, clf, mlm, sbert_model,
                            sim_thresh=SIM_THRESHOLD, max_replace_ratio=MAX_REPLACE_RATIO,
                            max_replace_abs=MAX_REPLACE_ABS, pos_match=POS_MATCH,
                            timeout=MAX_PROCESSING_TIME):
    """带超时保护的文本攻击函数"""
    start_time = time.time()

    def check_timeout():
        if time.time() - start_time > timeout:
            raise TimeoutError(f"处理超时: {timeout}秒")

    try:
        # 初始检查
        check_timeout()
        orig_prob = clf.predict_proba([text])[0]
        pred = int(np.argmax(orig_prob))

        if pred != int(label):
            return text, 0, 0, []

        # 分词和重要性计算
        words = tokenize_chinese_chars(text, mlm.tokenizer)
        n = len(words)
        max_replace = min(max_replace_abs, max(1, math.ceil(max_replace_ratio * n)))

        if n == 0 or len(text) < 2:
            return text, 0, 0, []

        # 计算词重要性
        imps = []
        for i, w in enumerate(words):
            check_timeout()  # 定期检查超时

            masked_words = words.copy()
            masked_words[i] = mlm.tokenizer.mask_token
            masked_text = "".join(masked_words)

            probs = clf.predict_proba([masked_text])[0]
            imp = orig_prob[int(label)] - probs[int(label)]
            imps.append((i, w, imp))

        imps_sorted = sorted(imps, key=lambda x: x[2], reverse=True)
        adv_words = words.copy()
        details = []
        changes = 0

        # 尝试替换
        for idx, word, score in imps_sorted:
            check_timeout()

            if changes >= max_replace:
                break

            masked_words = adv_words.copy()
            masked_words[idx] = mlm.tokenizer.mask_token
            masked_text = "".join(masked_words)

            candidates = mlm.predict_mask(masked_text, top_k=TOP_K_MLM)
            if not candidates:
                continue

            chosen = None
            for cand in candidates:
                check_timeout()

                if cand in ["[UNK]", "[SEP]", "[CLS]", "[PAD]", "[MASK]"]:
                    continue

                cand_token = cand.replace("##", "")

                # POS检查
                if pos_match and cand_token:
                    try:
                        orig_pos = list(pseg.cut(word))[0].flag if word else 'n'
                        cand_pos = list(pseg.cut(cand_token))[0].flag if cand_token else 'n'
                        if orig_pos != cand_pos:
                            continue
                    except:
                        pass

                # 构建候选文本
                cand_words = adv_words.copy()
                cand_words[idx] = cand_token
                cand_text = "".join(cand_words)

                # 相似度检查
                sim = sentence_similarity(sbert_model, text, cand_text)
                if sim < sim_thresh:
                    continue

                # 分类器检查
                probs_cand = clf.predict_proba([cand_text])[0]
                pred_cand = int(np.argmax(probs_cand))

                if pred_cand != int(label):
                    chosen = (cand_token, cand_text, sim, probs_cand)
                    break

            if chosen is not None:
                adv_words[idx] = chosen[0]
                details.append((word, chosen[0], chosen[2]))
                changes += 1

                current_text = "".join(adv_words)
                current_probs = clf.predict_proba([current_text])[0]
                if int(np.argmax(current_probs)) != int(label):
                    return current_text, 1, changes, details

        # 最终检查
        final_text = "".join(adv_words)
        final_probs = clf.predict_proba([final_text])[0]
        final_pred = int(np.argmax(final_probs))
        success = 1 if final_pred != int(label) else 0

        return final_text, success, changes, details

    except TimeoutError:
        print(f"文本处理超时: '{text[:50]}...'")
        return text, 0, 0, []
    except Exception as e:
        print(f"文本处理错误: {e}")
        return text, 0, 0, []


def main(args):
    print("=" * 50)
    print("TextFooler 中文对抗攻击")
    print("=" * 50)
    print(f"设备: {DEVICE}")

    # 检查模型加载
    try:
        print("检查模型加载...")
        sbert = SentenceTransformer(SENT_TRANSFORMER, device=DEVICE)
        test_embedding = sbert.encode("测试")
        print("✓ 句子Transformer加载成功")
    except Exception as e:
        print(f"✗ 句子Transformer加载失败: {e}")
        return

    # 加载数据
    try:
        df = load_data(args.csv, text_col=args.text_col, label_col=args.label_col)
    except Exception as e:
        print(f"数据加载失败: {e}")
        return

    print(f"数据量: {len(df)} 行")

    # 加载模型
    try:
        print("加载分类器...")
        clf = ClassifierWrapper(model_name_or_path=args.classifier_model, device=DEVICE)

        print("加载MLM...")
        mlm = MLMWrapper(model_name_or_path=args.mlm_model, device=DEVICE)
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 处理数据
    outputs = []
    total = len(df)
    success_count = 0
    orig_correct_count = 0

    print(f"开始处理 {total} 条数据...")
    start_time = time.time()

    for i, row in tqdm(df.iterrows(), total=total, desc="处理进度"):
        try:
            text = str(row["text"]).strip()
            label = int(row["label"])

            # 跳过短文本
            if len(text) < 2:
                outputs.append({
                    "orig_text": text, "label": label, "adv_text": text,
                    "success": 0, "num_changes": 0, "details": "文本过短"
                })
                continue

            # 检查原始分类
            orig_probs = clf.predict_proba([text])[0]
            pred_orig = int(np.argmax(orig_probs))

            if pred_orig != label:
                outputs.append({
                    "orig_text": text, "label": label, "adv_text": text,
                    "success": 0, "num_changes": 0, "details": "原始分类错误"
                })
                continue

            orig_correct_count += 1

            # 进行攻击
            adv_text, success, num_changes, details = textfooler_one_sentence(
                text, label, clf, mlm, sbert,
                sim_thresh=args.sim_threshold,
                max_replace_ratio=args.max_replace_ratio,
                max_replace_abs=args.max_replace_abs,
                pos_match=args.pos_match
            )

            if success:
                success_count += 1  # 修复了这里的错误

            outputs.append({
                "orig_text": text, "label": label, "adv_text": adv_text,
                "success": int(success), "num_changes": int(num_changes),
                "details": str(details) if details else "无变化"
            })

            # 每100条输出一次进度
            if i % 100 == 0 and i > 0:
                elapsed = time.time() - start_time
                speed = i / elapsed
                remaining = (total - i) / speed if speed > 0 else 0
                print(f"已处理 {i}/{total}, 速度: {speed:.2f}条/秒, 预计剩余: {remaining / 60:.1f}分钟")

        except Exception as e:
            print(f"处理第 {i} 条数据时出错: {e}")
            outputs.append({
                "orig_text": text, "label": label, "adv_text": text,
                "success": 0, "num_changes": 0, "details": f"错误: {str(e)}"
            })

    # 保存结果
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, "textfooler_results.csv")
        out_df = pd.DataFrame(outputs)
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

        # 统计信息
        total_time = time.time() - start_time
        asr = success_count / max(1, orig_correct_count)

        print("=" * 50)
        print("攻击完成!")
        print(f"总处理时间: {total_time / 60:.2f} 分钟")
        print(f"总样本数: {total}")
        print(f"可攻击样本数: {orig_correct_count}")
        print(f"成功攻击数: {success_count}")
        print(f"攻击成功率: {asr:.4f}")
        print(f"结果保存至: {out_path}")
        print("=" * 50)

    except Exception as e:
        print(f"保存结果时出错: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TextFooler中文对抗攻击")
    parser.add_argument("--csv", type=str, default="testdataresult.csv", help="输入CSV文件路径")
    parser.add_argument("--text_col", type=str, default="specific_dialogue_content", help="文本列名")
    parser.add_argument("--label_col", type=str, default="is_fraud", help="标签列名")
    parser.add_argument("--classifier_model", type=str, default=DEFAULT_MODEL_NAME, help="分类器模型路径")
    parser.add_argument("--mlm_model", type=str, default=MLM_MODEL_NAME, help="MLM模型路径")
    parser.add_argument("--output_dir", type=str, default="./textfooler_output", help="输出目录")
    parser.add_argument("--sim_threshold", type=float, default=SIM_THRESHOLD, help="相似度阈值")
    parser.add_argument("--max_replace_ratio", type=float, default=MAX_REPLACE_RATIO, help="最大替换比例")
    parser.add_argument("--max_replace_abs", type=int, default=MAX_REPLACE_ABS, help="最大绝对替换数")
    parser.add_argument("--pos_match", type=bool, default=POS_MATCH, help="是否进行词性匹配")

    args = parser.parse_args()

    # 打印配置
    print("配置参数:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")

    main(args)