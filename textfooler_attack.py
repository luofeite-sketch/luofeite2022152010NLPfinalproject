# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification, AutoModel, AutoTokenizer
import jieba.posseg as pseg
from gensim.models import KeyedVectors
import numpy as np

class TextFoolerAttack:
    def __init__(
        self,
        classifier_path,
        word2vec_path,
        sim_model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        lm_name="uer/gpt2-chinese-cluecorpussmall",
        device="cuda"
    ):
        self.device = device

        # Victim classifier
        self.tokenizer = BertTokenizer.from_pretrained(classifier_path)
        self.model = BertForSequenceClassification.from_pretrained(classifier_path).to(device)
        self.model.eval()

        # Word2vec 同义词库
        print("Loading word2vec...")
        self.w2v = KeyedVectors.load_word2vec_format(word2vec_path, binary=False)

        # SimCSE similarity model
        print("Loading SimCSE...")
        self.sim_tokenizer = AutoTokenizer.from_pretrained(sim_model_name)
        self.sim_model = AutoModel.from_pretrained(sim_model_name).to(device)
        self.sim_model.eval()

        # GPT2 LM scoring
        print("Loading GPT2 LM...")
        self.lm_tokenizer = AutoTokenizer.from_pretrained(lm_name)
        self.lm_model = AutoModel.from_pretrained(lm_name).to(device)
        self.lm_model.eval()

    # ===============================
    # 分类器预测
    # ===============================
    def predict(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        outputs = self.model(**inputs)
        prob = F.softmax(outputs.logits, dim=-1)
        label = torch.argmax(prob, dim=-1).item()
        return label, prob[0].detach().cpu()

    # ===============================
    # 计算梯度重要性
    # ===============================
    def get_word_gradients(self, text, true_label):
        self.model.zero_grad()

        inputs = self.tokenizer(
            text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256
        ).to(self.device)
        inputs_embeds = self.model.bert.embeddings.word_embeddings(inputs["input_ids"])
        inputs_embeds.retain_grad()

        outputs = self.model(inputs_embeds=inputs_embeds, attention_mask=inputs["attention_mask"])
        loss = F.cross_entropy(outputs.logits, torch.tensor([true_label]).to(self.device))
        loss.backward()

        grads = inputs_embeds.grad.norm(dim=-1).squeeze(0)
        token_ids = inputs["input_ids"][0]
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)

        # 去掉 special tokens
        valid = []
        for i, tok in enumerate(tokens):
            if tok not in ["[CLS]", "[SEP]"]:
                valid.append((tok, grads[i].item(), i))

        # 按梯度从大到小排序
        valid_sorted = sorted(valid, key=lambda x: x[1], reverse=True)
        return valid_sorted, tokens, token_ids

    # ===============================
    # SimCSE embeddings
    # ===============================
    def get_sim(self, text1, text2):
        inputs = self.sim_tokenizer([text1, text2], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            out = self.sim_model(**inputs)
        emb = out.pooler_output
        cos = F.cosine_similarity(emb[0], emb[1], dim=0).item()
        return cos

    # ===============================
    # GPT2 流畅度评分（越高越好）
    # ===============================
    def lm_score(self, text):
        inputs = self.lm_tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            outputs = self.lm_model(**inputs)
        # 用 hidden state 均值作为简化评分
        return outputs.last_hidden_state.mean().item()

    # ===============================
    # 获取同义词候选
    # ===============================
    def get_synonyms(self, word, pos_tag):
        if word not in self.w2v:
            return []

        candidates = self.w2v.most_similar(word, topn=20)
        words = [w for w, sim in candidates if sim > 0.6]

        # 只保留同 POS 的词
        filtered = []
        for w in words:
            p = pseg.cut(w)
            p = list(p)[0].flag if p else "n"
            if p == pos_tag:
                filtered.append(w)

        return filtered[:10]

    # ===============================
    # 主攻击流程
    # ===============================
    def attack(self, text):
        orig_label, orig_prob = self.predict(text)
        grad_info, tokens, token_ids = self.get_word_gradients(text, orig_label)
        original_text = text

        print(f"[Original Label] {orig_label}")
        print(f"[Original Text] {text}")

        # Jieba 分词 + POS
        words = list(pseg.cut(text))
        word_list = [w.word for w in words]
        pos_list = [w.flag for w in words]

        adv_text = text

        # 遍历重要词（前10）
        for tok, score, token_idx in grad_info[:10]:
            if tok.startswith("##"):
                continue  # 跳过子词
            if tok not in word_list:
                continue

            # 获取词性
            word_idx = word_list.index(tok)
            pos_tag = pos_list[word_idx]

            # 同义词候选
            synonyms = self.get_synonyms(tok, pos_tag)
            if not synonyms:
                continue

            for syn in synonyms:
                new_text = adv_text.replace(tok, syn)

                # 语义相似度
                sim = self.get_sim(text, new_text)
                if sim < 0.7:
                    continue

                # LM 分数过滤
                if self.lm_score(new_text) < -1:  # 简单阈值
                    continue

                # 测试模型预测
                new_label, _ = self.predict(new_text)

                if new_label != orig_label:
                    print(f"\n[Attack Success]")
                    print(f"Word replaced: {tok} → {syn}")
                    print(f"Original label: {orig_label}, New label: {new_label}")
                    print(f"Adversarial text: {new_text}")
                    return new_text, True

        print("\n[Attack Failed]")
        return adv_text, False
