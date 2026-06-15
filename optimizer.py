import json
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, util
import torch


class FewShotOptimizer:
    def __init__(self, config):
        self.config = config
        self.device = config.device

        self.embedder = SentenceTransformer(config.embedding_model)
        self.example_pool = []
        self.example_embeddings = None

    def load_and_prepare_examples(self, example_pool: List[Dict]) -> None:
        self.example_pool = example_pool

        print("计算样例嵌入向量...")
        example_texts = []
        for example in self.example_pool:
            text = f"{example['context']} {example['answer']}"
            example_texts.append(text)

        self.example_embeddings = self.embedder.encode(
            example_texts,
            convert_to_tensor=True,
            show_progress_bar=True
        )

        print(f"已准备 {len(self.example_pool)} 个样例的嵌入向量")

    def retrieve_similar_examples(self, context: str, answer: str,
                                  top_k: int = 3) -> List[Dict]:
        if not self.example_pool or self.example_embeddings is None:
            return []

        query_text = f"{context} {answer}"
        query_embedding = self.embedder.encode(query_text, convert_to_tensor=True)
        similarities = util.cos_sim(query_embedding, self.example_embeddings)[0]
        if top_k > len(similarities):
            top_k = len(similarities)

        top_indices = torch.topk(similarities, k=top_k).indices.cpu().tolist()
        similar_examples = []
        for idx in top_indices:
            example = self.example_pool[idx].copy()
            example['similarity'] = similarities[idx].item()
            similar_examples.append(example)

        return similar_examples

    def build_few_shot_prompt(self, context: str, answer: str,
                              similar_examples: List[Dict]) -> str:
        prompt_parts = []
        for i, example in enumerate(similar_examples):
            example_text = f"""示例 {i + 1}:

上下文: {example['context']}
答案: {example['answer']}
思维链: {example['rationale']}
问题: {example['question']}
"""
            prompt_parts.append(example_text)
        current_task = f"""基于以下上下文和答案，生成思维链和多跳问题。

上下文: {context}
答案: {answer}

请先生成详细的思维链推理过程，然后基于推理生成多跳问题。

思维链:"""

        prompt_parts.append(current_task)

        return "\n\n".join(prompt_parts)

    def adaptive_optimization(self, context: str, answer: str) -> str:
        similar_examples = self.retrieve_similar_examples(
            context, answer,
            top_k=self.config.num_few_shot_examples
        )
        prompt = self.build_few_shot_prompt(context, answer, similar_examples)
        return prompt
