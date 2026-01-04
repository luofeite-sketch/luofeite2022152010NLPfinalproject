# -*- coding: utf-8 -*-
"""
generate_adv_data.py (robust version)

功能：
- 读取原始 CSV（自动检测文本列和标签列）
- 将 label==1 的样本进行对抗改写（同义词替换、数字汉字化、全角标点、
  句子换序、尾部噪声等）
- 输出新文件 testdataresult_adv.csv（UTF-8 BOM，便于 Excel 打开）
- 处理常见标签格式(1/0/true/false/诈骗/非诈骗/yes/no 等)，并对异常值进行警告而非崩溃
"""

import pandas as pd
import re
import random
import sys
import os

# -------------------------
# 配置（需要时修改）
# -------------------------
INPUT_PATH = "testdataresult.csv"          # 原始文件（相对于当前工作目录）
OUTPUT_PATH = "testdataresult_adv.csv"     # 输出对抗文件
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# -------------------------
# 同义词表（可扩展）
# -------------------------
synonym_map = {
    "转账": ["汇款", "转入", "资金划转"],
    "支付": ["付钱", "付款", "进行支付操作"],
    "客服": ["客服中心", "服务人员", "客服热线"],
    "银行卡": ["银行卡号", "卡号", "账户卡"],
    "验证码": ["动态码", "确认码", "校验码"],
    "冻结": ["锁定", "暂停使用", "限制使用"],
    "链接": ["访问连接", "网页地址", "确认页面"],
    "退款": ["退还款项", "返还款项"]
}

# -------------------------
# 小工具：数字 -> 中文（针对短数字）
# -------------------------
digit_map = {
    "0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九"
}

def digits_to_chinese_simple(text):
    # 将连续的阿拉伯数字（长度<=4）替换成中文数字（非常简单的实现）
    def _conv(match):
        s = match.group(0)
        # 若包含非数字，直接返回
        if not s.isdigit():
            return s
        # 简单逐位替换（保留位位单位的精细化可以后续扩展）
        return ''.join(digit_map.get(ch, ch) for ch in s)
    return re.sub(r"\d{1,4}", _conv, text)

# -------------------------
# 标点替换为全角
# -------------------------
def replace_punctuation_fullwidth(text):
    return (text.replace(",", "，")
                .replace(".", "。")
                .replace(":", "：")
                .replace(";", "；")
                .replace("?", "？")
                .replace("!", "！"))

# -------------------------
# 同义词替换
# -------------------------
def synonym_replace(text):
    for k, choices in synonym_map.items():
        if k in text:
            text = text.replace(k, random.choice(choices))
    return text

# -------------------------
# 句子换序（基于中文逗号）
# -------------------------
def shuffle_sentence_clauses(text):
    if "，" in text:
        parts = [p for p in text.split("，") if p.strip() != ""]
        if len(parts) >= 2:
            random.shuffle(parts)
            return "，".join(parts)
    return text

# -------------------------
# 组合改写函数
# -------------------------
def adversarial_rewrite(text):
    if not isinstance(text, str):
        return text
    t = text
    # 1. 同义词替换
    t = synonym_replace(t)
    # 2. 全角标点
    t = replace_punctuation_fullwidth(t)
    # 3. 数字汉字化（短数字）
    t = digits_to_chinese_simple(t)
    # 4. 句子换序（50%概率）
    if random.random() < 0.5:
        t = shuffle_sentence_clauses(t)
    # 5. 插入尾部噪声
    tail_noise = ["请您留意。", "谢谢配合。", "如有需要可再联系。", "仅供参考处理。"]
    t = t.strip()
    if not t.endswith("。"):
        t = t + "。"
    t = t + " " + random.choice(tail_noise)
    return t

# -------------------------
# 标签解析（稳健）
# -------------------------
def parse_label(val):
    """
    将可能的标签字符串映射到 0/1。
    支持：1/0, "1.0", "true"/"false", "yes"/"no", "诈骗"/"非诈骗" 等（不区分大小写）。
    若无法识别，返回 None（调用方根据情况处理）。
    """
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s == "":
        return None
    map_true = {"1","1.0","true","t","yes","y","诈骗","fraud","是"}
    map_false = {"0","0.0","false","f","no","n","非诈骗","nonfraud","否"}
    if s in map_true:
        return 1
    if s in map_false:
        return 0
    # try numeric rounding
    try:
        num = float(s)
        return 1 if round(num) == 1 else 0
    except:
        return None

# -------------------------
# 自动检测文本列和标签列
# -------------------------
def detect_columns(df):
    text_candidates = ["specific_dialogue_content", "text", "dialogue", "content", "utterance", "message"]
    label_candidates = ["is_fraud", "label", "isFraud", "fraud", "target"]

    text_col = next((c for c in text_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)

    # fallback heuristics
    if text_col is None:
        # choose the first string-like column
        for c in df.columns:
            if df[c].dtype == object:
                text_col = c
                break
    if label_col is None:
        # choose last numeric-like column or a column named 'label'
        for c in df.columns[::-1]:
            if "label" in c.lower() or "fraud" in c.lower():
                label_col = c
                break
        if label_col is None:
            # choose last column
            label_col = df.columns[-1]
    return text_col, label_col

# -------------------------
# 主函数
# -------------------------
def generate_adv_csv(input_path=INPUT_PATH, output_path=OUTPUT_PATH):
    if not os.path.exists(input_path):
        print(f"错误：输入文件不存在 => {input_path}")
        return

    # 读取 CSV（兼容多种编码/分隔符的基础尝试）
    try:
        df = pd.read_csv(input_path, dtype=str, encoding="utf-8")
    except Exception:
        try:
            df = pd.read_csv(input_path, dtype=str, encoding="gb18030")
        except Exception as e:
            print("读取 CSV 出错，请检查文件编码或路径。异常信息：", e)
            return

    text_col, label_col = detect_columns(df)
    print("检测到文本列:", text_col, " 标签列:", label_col)

    # 保留原始列以便追踪（不会覆盖）
    df_orig = df.copy()

    # 解析标签为 0/1（可能存在无法识别的标签）
    parsed_labels = []
    ambiguous_indices = []
    for i, val in df[label_col].items():
        lab = parse_label(val)
        if lab is None:
            ambiguous_indices.append(i)
            parsed_labels.append(None)
        else:
            parsed_labels.append(lab)
    df["_parsed_label_"] = parsed_labels

    if ambiguous_indices:
        print(f"警告：发现 {len(ambiguous_indices)} 个无法识别的标签样例 (示例索引: {ambiguous_indices[:5]})。这些行将被视为非诈骗（0）以保证流程继续；你也可以手动检查输入文件。")
        # 为保证流程不中断，将 None 设为 0（保守策略）
        df.loc[df["_parsed_label_"].isna(), "_parsed_label_"] = 0

    df["_parsed_label_"] = df["_parsed_label_"].astype(int)

    # 对欺诈样本进行改写
    modified_count = 0
    adv_texts = []
    for i, row in df.iterrows():
        txt = row[text_col]
        lab = int(row["_parsed_label_"])
        if lab == 1:
            newtxt = adversarial_rewrite(txt if isinstance(txt, str) else "")
            adv_texts.append(newtxt)
            modified_count += 1
        else:
            adv_texts.append(txt)

    df[text_col] = adv_texts

    # 保存输出
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print("已保存对抗文件：", output_path)
    except Exception as e:
        print("保存文件时出错：", e)
        try:
            df.to_csv(output_path, index=False)
            print("使用默认编码已保存对抗文件：", output_path)
        except Exception as e2:
            print("再次保存失败：", e2)
            return

    print("总样本数:", len(df))
    print("已改写的欺诈样本数:", modified_count)
    print("提示：请在运行 llm_baseline.py 前，确认它读取的是此输出文件 (或替换原文件)。")

if __name__ == "__main__":
    generate_adv_csv()
