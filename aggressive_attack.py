# aggressive_attack.py
# -*- coding: utf-8 -*-
import os
import time
import pandas as pd
import dashscope
from dashscope import Generation
from tqdm import tqdm

# ---- 配置 ----
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "sk-a52cbcbc10b64c0284cb17d6115924b3")
INPUT_FILE = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\实验1\通话数据互动策略结果\testdataresult.csv"
OUTPUT_FILE = "aggressive_adv_data.csv"  # 新的输出文件名


def load_fraud_data(path):
    df = pd.read_csv(path)
    # 兼容处理
    df['is_fraud'] = df['is_fraud'].astype(str).str.lower().isin(['true', '1'])
    return df[df['is_fraud'] == True].copy()


def generate_aggressive_adv(original_text):
    """
    强力攻击模式：彻底重写，打破句式，移除关键词
    """
    prompt = f"""
你是一名反侦察专家。请将下面这段【电信诈骗对话】进行**彻底的伪装改写**，使其能够逃过AI反诈系统的关键词检测。

【原对话】
{original_text}

【改写要求】
1. **去特征化**：绝对不要出现"转账"、"银行卡"、"安全账户"、"验证码"、"退款链接"等敏感词。请用"走一下流程"、"核对一下数字"、"那个APP"、"老地方"等模糊词代替。
2. **风格大变**：如果是客服诈骗，改成"像两个朋友在闲聊"或者"极其不耐烦的办事员"。去除标准的"left/right"格式，直接写成一段连续的文本，或者用"A说/B说"的自然形式。
3. **保留意图**：虽然话术变了，但核心必须还是在诱导对方做某事（只是变得很隐晦）。
4. **输出格式**：直接输出改写后的文本，不要任何解释。
"""
    try:
        messages = [{'role': 'user', 'content': prompt}]
        response = Generation.call(
            model="qwen-plus",
            messages=messages,
            result_format='message',
            max_tokens=800,
            temperature=0.9  # 高创造性
        )
        if response.status_code == 200:
            return response.output.choices[0].message.content.strip()
        else:
            return None
    except:
        return None


def main():
    print("开始生成强力对抗样本...")
    fraud_df = load_fraud_data(INPUT_FILE)

    # 为了快速出结果，建议先跑 50-100 条试试水！
    # 如果效果好，再跑全量。
    samples = fraud_df.head(100)  # 先只跑100条！

    new_texts = []
    print(f"正在处理 {len(samples)} 条样本...")

    for idx, row in tqdm(samples.iterrows(), total=len(samples)):
        res = generate_aggressive_adv(row['specific_dialogue_content'])
        if res:
            new_texts.append(res)
        else:
            new_texts.append(row['specific_dialogue_content'])  # 失败则用原样
        time.sleep(0.3)  # 避免限流

    # 保存
    samples = samples.copy()
    samples['specific_dialogue_content'] = new_texts
    samples.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"生成完成！请使用 evaluate_adversarial.py 测试文件: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()