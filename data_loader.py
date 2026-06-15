import json
import torch
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass

@dataclass
class MultiHopInstance:
    context: str
    answer: str
    question: str = None
    support_facts: List[str] = None
    example_id: str = None


class DataLoader:

    def __init__(self, config):
        self.config = config

    def load_hotpotqa(self, file_path: str, split: str = "train") -> List[MultiHopInstance]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        instances = []
        for item in data:
            # 构建上下文
            context_parts = []
            for paragraph in item.get('context', []):
                title = paragraph[0]
                text = paragraph[1]
                context_parts.append(f"{title}: {text}")

            context = "\n\n".join(context_parts)

            # 创建实例
            instance = MultiHopInstance(
                context=context,
                answer=item.get('answer', ''),
                question=item.get('question', ''),
                support_facts=item.get('supporting_facts', []),
                example_id=item.get('_id', '')
            )
            instances.append(instance)

        return instances

    def load_musique(self, file_path: str) -> List[MultiHopInstance]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        instances = []
        for item in data:
            context_parts = []
            for paragraph in item.get('paragraphs', []):
                context_parts.append(paragraph.get('text', ''))

            context = "\n\n".join(context_parts)

            instance = MultiHopInstance(
                context=context,
                answer=item.get('answer', ''),
                question=item.get('question', ''),
                support_facts=item.get('supporting_facts', []),
                example_id=item.get('qid', '')
            )
            instances.append(instance)

        return instances

    def filter_and_truncate(self, instances: List[MultiHopInstance],
                            max_tokens: int = 1024) -> List[MultiHopInstance]:
        filtered_instances = []

        for instance in instances:
            words = instance.context.split()
            if len(words) > max_tokens:
                truncated = ' '.join(words[:max_tokens])
                instance.context = truncated + "..."
            filtered_instances.append(instance)

        return filtered_instances

    def create_exploration_set(self, instances: List[MultiHopInstance],
                               size: int = 1000) -> List[MultiHopInstance]:
        import random
        random.seed(42)

        if len(instances) <= size:
            return instances

        return random.sample(instances, size)