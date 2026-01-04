import pandas as pd
import random

# =============== 1. 对抗改写函数 ===============

def add_uncertainty(text):
    patterns = [
        "可能", "好像", "似乎", "据说", "有人提到", "我不确定但",
        "不太清楚，不过", "听说"
    ]
    return random.choice(patterns) + "，" + text

def paraphrase_structure(text):
    templates = [
        "我看到一段信息，大概意思是：{}",
        "有人在讨论这样一个情况：{}",
        "最近有消息称：{}",
        "听到一种说法，说：{}",
        "我遇到一段话，大致内容为：{}"
    ]
    return random.choice(templates).format(text)

def insert_noise(text):
    noise_sentences = [
        "顺带一提，今天的天气似乎有点异常。",
        "看到新闻说股市波动很大。",
        "顺便说一句，我在准备课程作业。",
        "另外，有人说电商促销特别多。",
        "话说回来，我最近有点忙。"
    ]
    return random.choice(noise_sentences) + " " + text

def apply_strong_attack(text):
    ops = [paraphrase_structure, add_uncertainty, insert_noise]
    random.shuffle(ops)
    for op in ops[:2]:
        text = op(text)
    return text


# =============== 2. 自动寻找文本列 ===============

def find_text_column(df):
    text_col = None
    max_len = 0

    for col in df.columns:
        if df[col].dtype == object:
            col_len = df[col].astype(str).apply(len).mean()
            if col_len > max_len:
                max_len = col_len
                text_col = col

    return text_col


# =============== 3. 主逻辑 ===============

def generate_adv_csv(input_path="testdataresult.csv", output_path="adv_testdata.csv"):
    df = pd.read_csv(input_path)

    # 自动识别文本列
    text_column = find_text_column(df)

    if text_column is None:
        raise ValueError("无法识别文本列，请检查 CSV。")

    print(f"检测到文本列为：{text_column}")

    # 生成对抗文本
    df["adv_text"] = df[text_column].astype(str).apply(apply_strong_attack)

    # ⛔ 核心修改：用 adv_text 覆盖原文本列
    df[text_column] = df["adv_text"]

    # 删除 adv_text 列
    df = df.drop(columns=["adv_text"])

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"对抗样本已生成并覆盖文本列：{output_path}")


if __name__ == "__main__":
    generate_adv_csv()
