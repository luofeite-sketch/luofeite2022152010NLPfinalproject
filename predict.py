# predict.py
# -*- coding: utf-8 -*-
import os, argparse, pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.nn.functional import softmax

BASE_DIR = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\实验1\通话数据互动策略结果"
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

def load_model():
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR if os.path.isdir(MODEL_DIR) else "bert-base-chinese")
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR if os.path.isdir(MODEL_DIR) else "bert-base-chinese")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

def predict_text(tokenizer, model, device, text):
    enc = tokenizer(text, truncation=True, padding=True, max_length=256, return_tensors="pt")
    enc = {k: v.to(device) for k,v in enc.items()}
    model.eval()
    with torch.no_grad():
        out = model(**enc)
        probs = softmax(out.logits, dim=-1).cpu().numpy()[0]
    label = int(probs.argmax())
    return label, probs.tolist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, help="single text")
    parser.add_argument("--csv", type=str, help="csv file")
    args = parser.parse_args()

    tokenizer, model, device = load_model()

    if args.text:
        label, probs = predict_text(tokenizer, model, device, args.text)
        print("text:", args.text)
        print("pred_label:", label, "probs:", probs)
        return

    if args.csv:
        df = pd.read_csv(args.csv, dtype=str)
        text_cols = ["specific_dialogue_content", "text", "dialogue", "content"]
        text_col = next((c for c in text_cols if c in df.columns), None)
        if text_col is None:
            raise ValueError("CSV 中未找到文本列")
        results = []
        for t in df[text_col].fillna("").astype(str).tolist():
            label, probs = predict_text(tokenizer, model, device, t)
            results.append({"text": t, "pred": label, "probs": probs})
        out = pd.DataFrame(results)
        out_csv = os.path.join(BASE_DIR, "predictions_from_csv.csv")
        out.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print("批量预测已保存:", out_csv)
        return

    print("请使用 --text 或 --csv 参数")

if __name__ == "__main__":
    main()
