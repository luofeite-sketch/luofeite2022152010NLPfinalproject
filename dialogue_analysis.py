# -*- coding: utf-8 -*-
"""
实验2：对话行为与交互策略联合分析
"""
import numpy as np
import pandas as pd
import os
import time
from tqdm import tqdm
import re
import dashscope
from dashscope import Generation
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 设置API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "sk-a52cbcbc10b64c0284cb17d6115924b3")


class DialogueAnalysis:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.left_sentences = []
        self.speech_categories = []

    def load_and_preprocess_data(self):
        """加载并预处理数据"""
        print("正在加载数据...")
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"数据加载成功，共{len(self.df)}条记录")

            # 处理is_fraud的NaN值
            self.df['is_fraud'] = self.df['is_fraud'].fillna(0).astype(int)

            # 显示数据基本信息
            print(f"\n数据概览:")
            print(f"诈骗样本数: {self.df['is_fraud'].sum()}")
            print(f"非诈骗样本数: {len(self.df) - self.df['is_fraud'].sum()}")
            print(f"交互策略分布:")
            print(self.df['interaction_strategy'].value_counts())

            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False

    def extract_left_sentences(self):
        """提取对话中的left端句子"""
        print("\n正在提取left端句子...")

        for idx, row in tqdm(self.df.iterrows(), total=len(self.df), desc="提取进度"):
            dialogue = row['specific_dialogue_content']
            if pd.isna(dialogue):
                continue

            # 使用正则表达式提取left端的发言
            left_pattern = r'left:\s*([^right]*?(?=right:|$))'
            matches = re.findall(left_pattern, dialogue, re.IGNORECASE)

            for match in matches:
                sentence = match.strip()
                if len(sentence) > 5:  # 过滤掉太短的句子
                    self.left_sentences.append({
                        'dialogue_id': idx,
                        'sentence': sentence,
                        'interaction_strategy': row['interaction_strategy'],
                        'is_fraud': row['is_fraud'],
                        'fraud_type': row.get('fraud_type', '未知')
                    })

        print(f"共提取到{len(self.left_sentences)}个left端句子")
        return self.left_sentences

    def classify_speech_behavior(self, sample_size=None):
        """使用大模型进行对话行为分类"""
        if not self.left_sentences:
            print("请先提取left端句子")
            return False

        if sample_size and sample_size < len(self.left_sentences):
            sentences_to_process = self.left_sentences[:sample_size]
        else:
            sentences_to_process = self.left_sentences

        print(f"\n开始对{len(sentences_to_process)}个句子进行对话行为分类...")

        categories = []
        success_count = 0

        for i, sentence_data in tqdm(enumerate(sentences_to_process),
                                     total=len(sentences_to_process),
                                     desc="分类进度"):

            sentence = sentence_data['sentence']
            prompt = f"""
请判断以下句子的对话行为类别，并只输出类别名称（请求、陈述、确认、拒绝、其他）：

句子：「{sentence}」

对话行为类别说明：
- 请求类：询问、索取信息、提出要求
- 陈述类：提供信息、描述事实
- 确认类：肯定、确认对方观点
- 拒绝类：否定、拒绝请求或提议
- 其他类：不属于以上类别的发言

请只输出单个类别名称：
"""

            try:
                resp = Generation.call(
                    model="qwen-plus",
                    prompt=prompt,
                    max_tokens=10,
                    temperature=0.1
                )

                category_text = resp.output.text.strip()
                # 简化处理，提取关键词
                if '请求' in category_text:
                    category = '请求'
                elif '陈述' in category_text:
                    category = '陈述'
                elif '确认' in category_text:
                    category = '确认'
                elif '拒绝' in category_text:
                    category = '拒绝'
                else:
                    category = '其他'

                categories.append({
                    'dialogue_id': sentence_data['dialogue_id'],
                    'sentence': sentence,
                    'speech_category': category,
                    'interaction_strategy': sentence_data['interaction_strategy'],
                    'is_fraud': sentence_data['is_fraud'],
                    'fraud_type': sentence_data['fraud_type']
                })
                success_count += 1

                # 添加延迟避免API限制
                time.sleep(0.3)

            except Exception as e:
                print(f"第{i + 1}个句子分类失败: {e}")
                # 失败时默认设为其他类
                categories.append({
                    'dialogue_id': sentence_data['dialogue_id'],
                    'sentence': sentence,
                    'speech_category': '其他',
                    'interaction_strategy': sentence_data['interaction_strategy'],
                    'is_fraud': sentence_data['is_fraud'],
                    'fraud_type': sentence_data['fraud_type']
                })

        self.speech_categories = categories
        print(f"对话行为分类完成，成功处理{success_count}/{len(sentences_to_process)}个句子")

        # 保存结果
        results_df = pd.DataFrame(categories)
        results_df.to_csv('result/speech_categories.csv', index=False, encoding='utf-8-sig')

        return True

    def manual_classification_fallback(self):
        """手动规则分类作为备用方案"""
        print("\n使用规则方法进行对话行为分类...")

        categories = []
        for sentence_data in self.left_sentences:
            sentence = sentence_data['sentence']

            # 简单的规则分类
            if any(word in sentence for word in ['吗', '怎么', '如何', '能不能', '可以吗', '请问']):
                category = '请求'
            elif any(word in sentence for word in ['是', '有', '在', '需要', '应该', '可以']):
                category = '陈述'
            elif any(word in sentence for word in ['好的', '是的', '对', '没错', '同意']):
                category = '确认'
            elif any(word in sentence for word in ['不', '没有', '不行', '不能', '拒绝']):
                category = '拒绝'
            else:
                category = '其他'

            categories.append({
                'dialogue_id': sentence_data['dialogue_id'],
                'sentence': sentence,
                'speech_category': category,
                'interaction_strategy': sentence_data['interaction_strategy'],
                'is_fraud': sentence_data['is_fraud'],
                'fraud_type': sentence_data['fraud_type']
            })

        self.speech_categories = categories
        results_df = pd.DataFrame(categories)
        results_df.to_csv('result/speech_categories_rule_based.csv', index=False, encoding='utf-8-sig')
        print("规则分类完成")
        return True

    def analyze_co_occurrence(self):
        """分层共现统计分析（修复版）"""
        if not self.speech_categories:
            print("请先进行对话行为分类")
            return False

        print("\n开始分层共现统计分析...")

        # 创建分析数据框
        analysis_df = pd.DataFrame(self.speech_categories)

        # 首先检查数据
        print("对话行为类别分布:")
        print(analysis_df['speech_category'].value_counts())
        print("可用的行为类别:", analysis_df['speech_category'].unique())

        # 按对话ID分组，计算每个对话的行为占比
        dialogue_stats = []
        for dialogue_id in analysis_df['dialogue_id'].unique():
            dialogue_data = analysis_df[analysis_df['dialogue_id'] == dialogue_id]

            # 安全检查
            if len(dialogue_data) == 0:
                continue

            fraud_label = dialogue_data['is_fraud'].iloc[0]
            strategy = dialogue_data['interaction_strategy'].iloc[0]
            fraud_type = dialogue_data.get('fraud_type', '未知').iloc[0]

            # 计算各类行为的数量 - 使用更安全的方法
            category_counts = dialogue_data['speech_category'].value_counts()
            total_sentences = len(dialogue_data)

            # 定义所有可能的行为类别
            all_categories = ['请求', '陈述', '确认', '拒绝', '其他']

            # 为每个类别计算占比，确保所有类别都有对应的列
            category_ratios = {}
            for category in all_categories:
                ratio = category_counts.get(category, 0) / total_sentences
                # 使用英文列名避免编码问题
                eng_column_name = {
                    '请求': 'request_ratio',
                    '陈述': 'statement_ratio',
                    '确认': 'confirmation_ratio',
                    '拒绝': 'rejection_ratio',
                    '其他': 'other_ratio'
                }[category]
                category_ratios[eng_column_name] = ratio

            dialogue_stats.append({
                'dialogue_id': dialogue_id,
                'is_fraud': fraud_label,
                'interaction_strategy': strategy,
                'fraud_type': fraud_type,
                **category_ratios,  # 展开所有比例
                'total_sentences': total_sentences
            })

        if not dialogue_stats:
            print("没有有效的对话统计数据")
            return None, None

        stats_df = pd.DataFrame(dialogue_stats)

        # 检查生成的列名
        print("生成的统计表列名:", stats_df.columns.tolist())

        # 分析诈骗/非诈骗组的组合分布
        co_occurrence_results = []

        # 使用英文列名进行分析
        behavior_mapping = {
            '请求': 'request_ratio',
            '陈述': 'statement_ratio',
            '确认': 'confirmation_ratio',
            '拒绝': 'rejection_ratio',
            '其他': 'other_ratio'
        }

        strategies = stats_df['interaction_strategy'].unique()

        for behavior_zh, behavior_en in behavior_mapping.items():
            ratio_col = behavior_en  # 使用英文列名

            # 安全检查列是否存在 [1,2](@ref)
            if ratio_col not in stats_df.columns:
                print(f"警告: 列 {ratio_col} 不存在，跳过该行为")
                continue

            for strategy in strategies:
                # 诈骗组
                fraud_data = stats_df[(stats_df['is_fraud'] == 1) &
                                      (stats_df['interaction_strategy'] == strategy)]
                fraud_ratio = fraud_data[ratio_col].mean() if len(fraud_data) > 0 else 0

                # 非诈骗组
                nonfraud_data = stats_df[(stats_df['is_fraud'] == 0) &
                                         (stats_df['interaction_strategy'] == strategy)]
                nonfraud_ratio = nonfraud_data[ratio_col].mean() if len(nonfraud_data) > 0 else 0

                # 计算提升率（避免除以0）
                if nonfraud_ratio > 0:
                    lift_ratio = fraud_ratio / nonfraud_ratio
                else:
                    lift_ratio = float('inf') if fraud_ratio > 0 else 0

                co_occurrence_results.append({
                    'behavior': behavior_zh,  # 显示用中文
                    'strategy': strategy,
                    'fraud_ratio': fraud_ratio,
                    'nonfraud_ratio': nonfraud_ratio,
                    'lift_ratio': lift_ratio,
                    'fraud_count': len(fraud_data),
                    'nonfraud_count': len(nonfraud_data)
                })

        if not co_occurrence_results:
            print("没有生成共现分析结果")
            return None, None

        results_df = pd.DataFrame(co_occurrence_results)
        # 在 return 语句前添加文件保存代码
        results_df.to_csv('result/co_occurrence_analysis.csv', index=False, encoding='utf-8-sig')
        stats_df.to_csv('result/dialogue_statistics.csv', index=False, encoding='utf-8-sig')

        print("共现分析结果已保存至 result/co_occurrence_analysis.csv")
        print("对话统计已保存至 result/dialogue_statistics.csv")
        # 后续分析代码保持不变...
        return results_df, stats_df

    def visualize_results(self, co_occurrence_df, stats_df):
        """可视化分析结果"""
        print("\n生成可视化图表...")

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 1. 行为分布对比图
        plt.figure(figsize=(12, 8))

        # 诈骗组和非诈骗组的行为分布
        fraud_ratios = stats_df[stats_df['is_fraud'] == 1][['request_ratio', 'statement_ratio',
                                                            'confirmation_ratio', 'rejection_ratio',
                                                            'other_ratio']].mean()
        nonfraud_ratios = stats_df[stats_df['is_fraud'] == 0][['request_ratio', 'statement_ratio',
                                                               'confirmation_ratio', 'rejection_ratio',
                                                               'other_ratio']].mean()

        behaviors = ['请求', '陈述', '确认', '拒绝', '其他']
        x = np.arange(len(behaviors))

        plt.subplot(2, 2, 1)
        plt.bar(x - 0.2, fraud_ratios.values, 0.4, label='诈骗对话', alpha=0.7)
        plt.bar(x + 0.2, nonfraud_ratios.values, 0.4, label='真实对话', alpha=0.7)
        plt.xlabel('对话行为')
        plt.ylabel('平均占比')
        plt.title('诈骗vs真实对话的行为分布对比')
        plt.xticks(x, behaviors)
        plt.legend()

        # 2. 提升率热力图
        plt.subplot(2, 2, 2)
        pivot_df = co_occurrence_df.pivot(index='behavior', columns='strategy', values='lift_ratio')
        sns.heatmap(pivot_df, annot=True, cmap='RdBu_r', center=1, fmt='.2f')
        plt.title('行为×策略组合的提升率热力图')
        plt.tight_layout()

        # 3. 策略分布对比
        plt.subplot(2, 2, 3)
        strategy_fraud = stats_df[stats_df['is_fraud'] == 1]['interaction_strategy'].value_counts()
        strategy_nonfraud = stats_df[stats_df['is_fraud'] == 0]['interaction_strategy'].value_counts()

        strategies = list(set(strategy_fraud.index) | set(strategy_nonfraud.index))
        fraud_counts = [strategy_fraud.get(s, 0) for s in strategies]
        nonfraud_counts = [strategy_nonfraud.get(s, 0) for s in strategies]

        x = np.arange(len(strategies))
        plt.bar(x - 0.2, fraud_counts, 0.4, label='诈骗对话', alpha=0.7)
        plt.bar(x + 0.2, nonfraud_counts, 0.4, label='真实对话', alpha=0.7)
        plt.xlabel('交互策略')
        plt.ylabel('对话数量')
        plt.title('交互策略分布对比')
        plt.xticks(x, strategies, rotation=45)
        plt.legend()

        # 4. 典型组合分析
        plt.subplot(2, 2, 4)
        top_combinations = co_occurrence_df.nlargest(5, 'lift_ratio')
        combinations = [f"{row['behavior']}×{row['strategy']}" for _, row in top_combinations.iterrows()]
        lift_ratios = top_combinations['lift_ratio'].values

        plt.bar(combinations, lift_ratios, color='red', alpha=0.7)
        plt.xlabel('行为×策略组合')
        plt.ylabel('提升率')
        plt.title('最偏向诈骗的组合')
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig('result/analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("可视化图表已保存至 result/analysis_results.png")

    def run_full_analysis(self, use_api=True, sample_size=None):
        """运行完整分析流程"""
        # 创建结果目录
        os.makedirs("result", exist_ok=True)

        # 1. 加载数据
        if not self.load_and_preprocess_data():
            return False

        # 2. 提取left端句子
        self.extract_left_sentences()

        if len(self.left_sentences) == 0:
            print("未提取到有效的left端句子")
            return False

        # 3. 对话行为分类
        if use_api:
            success = self.classify_speech_behavior(sample_size)
            if not success:
                print("API分类失败，使用规则分类")
                self.manual_classification_fallback()
        else:
            self.manual_classification_fallback()

        # 4. 联合分析
        results_df, stats_df = self.analyze_co_occurrence()
        if results_df is not None and stats_df is not None:
            self.visualize_results(results_df, stats_df)
        print("\n=== 实验总结 ===")
        print(f"分析完成！共处理{len(self.speech_categories)}个句子")
        print(f"发现{len(results_df[results_df['lift_ratio'] > 1.5])}个偏向诈骗的组合")
        print(f"发现{len(results_df[results_df['lift_ratio'] < 0.67])}个偏向真实的组合")

        return True


# 主程序
def main():
    # 数据文件路径
    data_path = r"C:\Users\26345\Desktop\COMPUTER_LSSONS\自然语言处理\实验1\通话数据互动策略结果\testdataresult.csv"

    # 创建分析器实例
    analyzer = DialogueAnalysis(data_path)

    # 询问用户处理方式
    print("实验2：对话行为与交互策略联合分析")
    print("=" * 50)

    use_api = input("是否使用API进行对话行为分类？(y/n, 建议选n使用规则分类): ").lower() == 'y'
    sample_size = None

    if use_api:
        try:
            sample_size = int(input("请输入要处理的句子数量（回车则处理全部）: ") or "0")
            if sample_size == 0:
                sample_size = None
        except:
            sample_size = None

    # 运行分析
    success = analyzer.run_full_analysis(use_api=use_api, sample_size=sample_size)

    if success:
        print("\n实验完成！结果文件已保存至result目录")
        print("主要输出文件：")
        print("- speech_categories.csv: 对话行为分类结果")
        print("- co_occurrence_analysis.csv: 共现分析结果")
        print("- dialogue_statistics.csv: 对话级统计信息")
        print("- analysis_results.png: 可视化图表")
    else:
        print("实验执行过程中出现错误")


if __name__ == "__main__":
    main()