import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class MultiDimensionalEvaluator:
    def __init__(self, config):
        self.config = config
        self.device = config.device

        print(f"加载QA模型: {config.qa_model_name}")
        self.qa_tokenizer = AutoTokenizer.from_pretrained(config.qa_model_name)
        self.qa_model = AutoModelForQuestionAnswering.from_pretrained(
            config.qa_model_name
        ).to(self.device)

        self.qa_pipeline = pipeline(
            "question-answering",
            model=self.qa_model,
            tokenizer=self.qa_tokenizer,
            device=0 if self.device == "cuda" else -1
        )

        print(f"加载句子编码器: {config.embedding_model}")
        self.embedder = SentenceTransformer(config.embedding_model)

        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

    def calculate_fact_coverage(self, rationale: str, support_facts: List[str]) -> float:
        if not support_facts:
            return 0.0

        fact_embeddings = self.embedder.encode(support_facts, convert_to_tensor=True)
        rationale_embedding = self.embedder.encode(rationale, convert_to_tensor=True)

        similarities = util.cos_sim(rationale_embedding, fact_embeddings)[0]

        covered = (similarities >= self.config.coverage_threshold).sum().item()
        coverage_score = covered / len(support_facts)

        return coverage_score

    def calculate_round_trip_consistency(self, question: str, context: str,
                                         answer: str) -> float:
        try:
            qa_result = self.qa_pipeline({
                'question': question,
                'context': context
            })
            predicted_answer = qa_result['answer']

            f1_score = self._calculate_f1(predicted_answer, answer)
            return f1_score

        except Exception as e:
            print(f"往返一致性计算错误: {e}")
            return 0.0

    def _calculate_f1(self, pred: str, gold: str) -> float:
        pred_tokens = pred.lower().split()
        gold_tokens = gold.lower().split()

        common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
        num_common = sum(common.values())

        if num_common == 0:
            return 0.0

        precision = num_common / len(pred_tokens) if pred_tokens else 0.0
        recall = num_common / len(gold_tokens) if gold_tokens else 0.0

        if precision + recall == 0:
            return 0.0

        f1 = 2 * precision * recall / (precision + recall)
        return f1

    def calculate_multi_hop_penalty(self, question: str, context: str,
                                    answer: str, support_facts: List[str]) -> float:
        if not support_facts or len(support_facts) <= 1:
            return 0.0

        max_single_fact_score = 0.0

        for fact in support_facts:
            try:
                qa_result = self.qa_pipeline({
                    'question': question,
                    'context': fact
                })
                predicted_answer = qa_result['answer']

                f1_score = self._calculate_f1(predicted_answer, answer)
                max_single_fact_score = max(max_single_fact_score, f1_score)

            except Exception as e:
                continue

        penalty_score = 1.0 - max_single_fact_score
        return max(0.0, penalty_score)

    def evaluate_candidate(self, candidate: Dict[str, Any]) -> Dict[str, float]:
        scores = {}

        coverage_score = self.calculate_fact_coverage(
            candidate['rationale'],
            candidate.get('support_facts', [])
        )
        scores['coverage'] = coverage_score

        consistency_score = self.calculate_round_trip_consistency(
            candidate['question'],
            candidate['context'],
            candidate['answer']
        )
        scores['consistency'] = consistency_score

        penalty_score = self.calculate_multi_hop_penalty(
            candidate['question'],
            candidate['context'],
            candidate['answer'],
            candidate.get('support_facts', [])
        )
        scores['penalty'] = penalty_score

        total_score = (
                self.config.alpha * coverage_score +
                self.config.beta * consistency_score +
                self.config.gamma * penalty_score
        )
        scores['total'] = total_score

        return scores

    def evaluate_candidate_pool(self, candidate_pool: List[Dict]) -> List[Dict]:

        evaluated_pool = []

        for candidate in tqdm(candidate_pool, desc="评估候选样本"):
            scores = self.evaluate_candidate(candidate)
            candidate_with_scores = candidate.copy()
            candidate_with_scores.update(scores)
            evaluated_pool.append(candidate_with_scores)

        return evaluated_pool