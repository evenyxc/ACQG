import json
from typing import List, Dict, Any
from collections import defaultdict
import numpy as np
from tqdm import tqdm

class ExampleConstructor:
    def __init__(self, config):
        self.config = config

    def filter_high_quality_examples(self, evaluated_pool: List[Dict],
                                     threshold: float = 0.75) -> List[Dict]:
        high_quality = []

        for candidate in evaluated_pool:
            if candidate.get('total', 0) >= threshold:
                high_quality.append(candidate)

        print(f"从 {len(evaluated_pool)} 个候选样本中筛选出 {len(high_quality)} 个高质量样例")
        return high_quality

    def select_best_per_instance(self, high_quality_examples: List[Dict]) -> List[Dict]:
        instance_groups = defaultdict(list)

        for example in high_quality_examples:
            instance_id = example.get('example_id', '')
            instance_groups[instance_id].append(example)

        best_examples = []

        for instance_id, examples in instance_groups.items():
            best_example = max(examples, key=lambda x: x.get('total', 0))
            best_examples.append(best_example)

        print(f"选择了 {len(best_examples)} 个最佳样例（每个实例一个）")
        return best_examples

    def construct_example_pool(self, best_examples: List[Dict],
                               output_path: str) -> None:
        example_pool = []

        for example in best_examples:
            structured_example = {
                'context': example['context'],
                'answer': example['answer'],
                'rationale': example['rationale'],
                'question': example['question'],
                'scores': {
                    'total': example.get('total', 0),
                    'coverage': example.get('coverage', 0),
                    'consistency': example.get('consistency', 0),
                    'penalty': example.get('penalty', 0)
                },
                'embedding': None
            }
            example_pool.append(structured_example)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(example_pool, f, ensure_ascii=False, indent=2)

        print(f"样例池已保存到: {output_path}")

        return example_pool

    def load_example_pool(self, file_path: str) -> List[Dict]:
        with open(file_path, 'r', encoding='utf-8') as f:
            example_pool = json.load(f)

        return example_pool