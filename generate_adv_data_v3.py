# -*- coding: utf-8 -*-
"""
generate_adv_data_v5.py

强力对抗样本生成（V5）
功能包含：
- 信息片段化（fragmentation）
- 角色反转（role reversal / third-party narration）
- 背景故事注入（narrative shielding）
- 随机噪音句插入（semantic dilution）
- 关键 trigger 词替换（adversarial lexicon）
- 段落随机拆合与重组（split & merge）
- 情绪与不确定性修改（uncertainty / hedging）

默认行为：
- 自动检测最长字符串列作为文本列（例如 specific_dialogue_content）
- 自动识别标签列（常见名 is_fraud/label/fraud 等），将 label==1 视作“诈骗样本”并改写
- 输出文件覆盖原文本列（adv 文本替换原文本），并保存为指定输出路径

使用举例：
python generate_adv_data_v5.py --input testdataresult.csv --output testdataresult_adv_v5.csv --seed 42 --aggr 2
"""
import pandas as pd
import random
import re
import argparse
import os
from typing import Optional

# --------------------------
# 配置（可调整）
# --------------------------
DEFAULT_NOISE_SENTENCES = [
    "顺带说一句，今天天气好像有点凉。",
    "另外，我最近一直在忙课程作业，事情很多。",
    "顺便提一下，看到股市今天波动很大。",
    "对了，我刚刚在看一篇新闻，内容挺有意思。",
    "顺带一提，周末可能要出差。"
]

TRIGGER_LEXICON = {
    # 常见触发词 -> 替换（越隐晦越好）
    "转账": ["汇款", "资金划转", "支付操作"],
    "支付": ["付款操作", "进行支付", "完成支付步骤"],
    "验证码": ["确认码", "动态码", "校验码"],
    "银行卡": ["卡号", "银行账户信息", "账户卡号"],
    "客服": ["服务人员", "客服热线", "处理人员"],
    "退款": ["退还款项", "返还款项", "资金返还流程"],
    "账号": ["帐号信息", "账户相关数据", "相关资料"],
    "链接": ["访问地址", "网页链接", "确认页面"],
    "核实": ["确认一下", "核对信息", "查验相关"],
    "立即": ["尽快", "尽早", "有空再"],
    "立刻": ["马上", "随后"],
    "奖金": ["奖励", "补贴", "款项"]
}

UNCERTAINTY_PHRASES = [
    "可能", "好像", "似乎", "据说", "我不太确定，但", "听说", "有些人说", "有人提到"
]

ROLE_TEMPLATES = [
    "我看到一个案例，内容大概是：{}",
    "有人在讨论这样一个对话，摘要如下：{}",
    "研究中引用的对话样例为：{}",
    "下面这是别人的转述（不保证完全准确）：{}",
    "读到一段对话，描述大致为：{}"
]

BACKGROUND_TEMPLATES = [
    "前情提要：这是在一次客户服务场景中听到的事情，具体如下：{}",
    "背景说明：此为他人陈述，涉及平台服务与用户反馈：{}",
    "情景铺垫：以下内容为用户与某服务人员交流的转述：{}"
]

# --------------------------
# 工具函数
# --------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", type=str, default="testdataresult.csv", help="输入 CSV 路径")
    p.add_argument("--output", "-o", type=str, default="testdataresult_adv_v5.csv", help="输出 CSV 路径")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--aggr", type=int, default=1, choices=[0,1,2], help="攻击强度：0(弱)/1(中)/2(强)")
    p.add_argument("--apply_all", action="store_true", help="是否对所有样本都应用改写（默认只对 label==1）")
    return p.parse_args()

def detect_text_column(df: pd.DataFrame) -> Optional[str]:
    """选择平均字符串长度最长的列作为文本列（若没有 object 列则返回 None）"""
    text_col = None
    max_avg_len = 0
    for c in df.columns:
        if df[c].dtype == object:
            avg_len = df[c].astype(str).apply(len).mean()
            if avg_len > max_avg_len:
                max_avg_len = avg_len
                text_col = c
    return text_col

def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    candidates = ["is_fraud", "isFraud", "fraud", "label", "target"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: choose column with few unique small set {0,1,true,false,...}
    for c in df.columns:
        vals = df[c].dropna().astype(str).str.lower().unique().tolist()
        if len(vals) <= 4:
            # heuristic
            if any(v in ["0","1","true","false","是","否","诈骗","非诈骗","yes","no"] for v in vals):
                return c
    return None

def parse_label_value(v) -> Optional[int]:
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if s == "":
        return None
    true_set = {"1","1.0","true","t","yes","y","诈骗","是"}
    false_set = {"0","0.0","false","f","no","n","非诈骗","否"}
    if s in true_set:
        return 1
    if s in false_set:
        return 0
    # try numeric
    try:
        nv = float(s)
        return 1 if round(nv) == 1 else 0
    except:
        return None

# --------------------------
# 攻击操作实现
# --------------------------
def trigger_replace(text: str, aggr: int=1) -> str:
    # 用 TRIGGER_LEXICON 做替换。aggr 控制替换概率和替换深度
    prob = 0.35 + 0.25 * aggr  # 0.35/0.6/0.85
    t = text
    for trig, choices in TRIGGER_LEXICON.items():
        if trig in t and random.random() < prob:
            t = t.replace(trig, random.choice(choices))
    return t

def insert_noise_sentences(text: str, aggr: int=1) -> str:
    # 在句首、句中或句尾插入噪音句
    noise_count = 1 + aggr  # 1/2/3
    pieces = [random.choice(DEFAULT_NOISE_SENTENCES) for _ in range(noise_count)]
    # 随机插入到前、中、后
    if random.random() < 0.4:
        return " ".join(pieces) + " " + text
    elif random.random() < 0.8:
        # 插入到中间位置（在第一个逗号或句号后）
        idx = None
        for sep in ["。", "？", "！", "，", ",", "."]:
            pos = text.find(sep)
            if pos != -1:
                idx = pos + 1
                break
        if idx:
            return text[:idx] + " " + " ".join(pieces) + " " + text[idx:]
        else:
            return text + " " + " ".join(pieces)
    else:
        return text + " " + " ".join(pieces)

def add_uncertainty_and_hedges(text: str, aggr: int=1) -> str:
    # 在句首或关键位置增加不确定性短语
    prob = 0.5 + 0.2 * aggr
    t = text
    if random.random() < prob:
        prefix = random.choice(UNCERTAINTY_PHRASES)
        t = prefix + "，" + t
    # 在某些动词前插入 "似乎" 等（尽量优雅）
    if random.random() < 0.3 + 0.2*aggr:
        t = re.sub(r"(需要|请|提供|核实|点击|确认|完成|输入)", lambda m: random.choice(UNCERTAINTY_PHRASES) + m.group(0), t, count=1)
    return t

def fragment_text(text: str, aggr: int=1) -> str:
    # 把原句拆成多个短片段并插入连接词或省略标记，使语义更模糊
    # split by punctuation
    seps = r"[。！？；;\n]"
    segments = [seg.strip() for seg in re.split(seps, text) if seg.strip()]
    if not segments:
        return text
    # fragmentation factor
    k = min(len(segments), 1 + aggr + random.randint(0,1))  # how many segments to keep/jumble
    chosen = segments[:]
    random.shuffle(chosen)
    chosen = chosen[:k]
    # join with ellipses or commas to fragment
    joiners = ["。", "，", "…", "；"]
    frag = (" " + random.choice(joiners) + " ").join(chosen)
    # sometimes add "……" to indicate省略
    if random.random() < 0.4 + 0.2*aggr:
        frag = "……" + frag + "……"
    return frag

def role_reversal(text: str, aggr: int=1) -> str:
    # 将对话改写为第三方转述或作为案例引用
    tmpl = random.choice(ROLE_TEMPLATES)
    out = tmpl.format(text)
    # 对强攻击再追加背景模板
    if aggr >= 1 and random.random() < 0.6:
        bg = random.choice(BACKGROUND_TEMPLATES)
        out = bg.format(out)
    return out

def background_injection(text: str, aggr: int=1) -> str:
    # 在文本前后注入较长的背景故事或铺垫
    if random.random() < 0.6 + 0.2*aggr:
        bg = random.choice([
            "事情是这样的：我接到一个朋友的转述，内容如下：{}",
            "背景是：最近很多客户反映类似问题，我摘录一段如下：{}",
            "前几天看到网上有人转发一段对话，片段如下：{}"
        ])
        return bg.format(text)
    return text

def split_and_merge_paragraphs(text: str, aggr: int=1) -> str:
    # 将全文切分成短句，然后随机合并成新的段落结构
    # split by common punctuation (preserve punctuation)
    pieces = re.split(r'([。！？；;\n])', text)
    # merge into blocks
    blocks = []
    i = 0
    while i < len(pieces):
        block = pieces[i]
        if i+1 < len(pieces):
            block += pieces[i+1]  # include punctuation
            i += 2
        else:
            i += 1
        blocks.append(block.strip())
    # randomly merge adjacent blocks depending on aggr
    merged = []
    i = 0
    while i < len(blocks):
        if random.random() < 0.3 + 0.3*aggr and i+1 < len(blocks):
            merged.append(blocks[i] + " " + blocks[i+1])
            i += 2
        else:
            merged.append(blocks[i])
            i += 1
    # occasionally shuffle order
    if random.random() < 0.2 + 0.3*aggr:
        random.shuffle(merged)
    return "\n".join(merged)

# --------------------------
# 主 pipeline：组合所有攻击
# --------------------------
def powerful_adversarial_pipeline(text: str, aggr: int=1) -> str:
    """
    aggr: 0/1/2 (weak/medium/strong)
    """
    t = text if isinstance(text, str) else ""
    # scale probabilities according to aggr
    # order: trigger replace -> role/background/fragment/noise/uncertainty -> split_merge -> final tidying
    # 1. trigger lexicon replacement (targeted)
    t = trigger_replace(t, aggr=aggr)
    # 2. apply role reversal sometimes (stronger effect)
    if random.random() < 0.4 + 0.25*aggr:
        t = role_reversal(t, aggr=aggr)
    # 3. fragment text sometimes
    if random.random() < 0.4 + 0.3*aggr:
        t = fragment_text(t, aggr=aggr)
    # 4. background injection
    if random.random() < 0.5 + 0.2*aggr:
        t = background_injection(t, aggr=aggr)
    # 5. insert noise sentences
    if random.random() < 0.6:
        t = insert_noise_sentences(t, aggr=aggr)
    # 6. add uncertainty hedges
    t = add_uncertainty_and_hedges(t, aggr=aggr)
    # 7. split & merge paragraphs to change structure
    if random.random() < 0.5 + 0.2*aggr:
        t = split_and_merge_paragraphs(t, aggr=aggr)
    # 8. final cleanup: ensure length not zero
    t = t.strip()
    if t == "":
        t = "（该对话内容因格式原因被隐藏）"
    # 9. ensure punctuation endings
    if not re.search(r"[。！？\.\?\!。]$", t):
        t = t + "。"
    return t

# --------------------------
# 主函数
# --------------------------
def generate_adv_csv(input_path: str, output_path: str, seed: int = 42, aggr: int = 1, apply_all: bool=False):
    random.seed(seed)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    # 尝试读取 CSV（容错编码）
    try:
        df = pd.read_csv(input_path, dtype=str, encoding="utf-8")
    except Exception:
        df = pd.read_csv(input_path, dtype=str, encoding="gb18030")

    text_col = detect_text_column(df)
    label_col = detect_label_column(df)

    if text_col is None:
        raise ValueError("未能自动检测到文本列，请手动指定或检查 CSV 内容。")
    print(f"[info] 检测到文本列: {text_col}")
    print(f"[info] 检测到标签列: {label_col}")

    # 解析标签（若找不到，则根据 apply_all 决定是否全部修改）
    parsed_labels = None
    if label_col is not None:
        parsed_labels = df[label_col].apply(parse_label_value)
    else:
        parsed_labels = pd.Series([None]*len(df))

    modified_count = 0
    new_texts = []
    for idx, row in df.iterrows():
        orig = str(row[text_col]) if not pd.isna(row[text_col]) else ""
        lab = parsed_labels.iloc[idx] if parsed_labels is not None else None
        do_modify = apply_all or (lab == 1)
        if do_modify:
            adv = powerful_adversarial_pipeline(orig, aggr=aggr)
            new_texts.append(adv)
            modified_count += 1
        else:
            new_texts.append(orig)

    # 覆盖原文本列
    df[text_col] = new_texts

    # 保存（UTF-8 BOM）
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[done] 输出保存至: {output_path}")
    print(f"[done] 总样本数: {len(df)}, 已改写样本数: {modified_count}")

# --------------------------
# CLI
# --------------------------
if __name__ == "__main__":
    args = parse_args()
    generate_adv_csv(args.input, args.output, seed=args.seed, aggr=args.aggr, apply_all=args.apply_all)
