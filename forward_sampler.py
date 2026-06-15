import torch
from typing import List, Dict, Any, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from tqdm import tqdm
import re


class ForwardSampler:
    def __init__(self, config):
        self.config = config
        self.device = config.device

        print(f"加载大语言模型: {config.llm_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )

        self.declarative_signature = "context, answer -> rationale, question"

    def build_prompt(self, context: str, answer: str,
                     few_shot_examples: List[Dict] = None) -> str:
        prompt_parts = []

        if few_shot_examples:
            for example in few_shot_examples:
                example_text = f"""上下文: {example['context']}
答案: {example['answer']}
思维链: {example['rationale']}
问题: {example['question']}
"""
                prompt_parts.append(example_text)

        # 添加当前任务
        task_text = f"""基于以下上下文和答案，生成思维链和多跳问题。

上下文: {context}
答案: {answer}

请先生成详细的思维链推理过程，然后基于推理生成多跳问题。

思维链:"""

        prompt_parts.append(task_text)
        return "\n\n".join(prompt_parts)

    def generate_candidates(self, context: str, answer: str,
                            num_samples: int = 5) -> List[Dict[str, str]]:
        prompt = self.build_prompt(context, answer)

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=self.config.max_input_tokens)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        candidates = []

        for _ in range(num_samples):
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    repetition_penalty=self.config.repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                                   skip_special_tokens=True)

            rationale, question = self.parse_output(generated_text)

            if rationale and question:
                candidates.append({
                    'rationale': rationale,
                    'question': question,
                    'full_output': generated_text
                })

        return candidates

    def parse_output(self, text: str) -> Tuple[str, str]:
        rationale_pattern = r"思维链:?(.*?)(?:问题:|\n\n|$)"
        question_pattern = r"问题:?(.*?)(?:$|\n\n)"

        rationale_match = re.search(rationale_pattern, text, re.DOTALL)
        question_match = re.search(question_pattern, text, re.DOTALL)

        rationale = rationale_match.group(1).strip() if rationale_match else ""
        question = question_match.group(1).strip() if question_match else ""

        if not rationale or not question:
            parts = text.split('\n\n')
            if len(parts) >= 2:
                rationale = parts[0].strip()
                question = parts[1].replace('问题:', '').replace('Question:', '').strip()

        return rationale, question

    def sample_exploration_set(self, instances: List[Any],
                               num_instances: int = 1000) -> List[Dict]:
        import random
        random.seed(42)

        if len(instances) > num_instances:
            instances = random.sample(instances, num_instances)

        candidate_pool = []

        for instance in tqdm(instances, desc="前向采样"):
            candidates = self.generate_candidates(
                context=instance.context,
                answer=instance.answer,
                num_samples=self.config.num_samples_per_input
            )

            for cand in candidates:
                candidate_pool.append({
                    'example_id': getattr(instance, 'example_id', ''),
                    'context': instance.context,
                    'answer': instance.answer,
                    'reference_question': getattr(instance, 'question', ''),
                    'support_facts': getattr(instance, 'support_facts', []),
                    'rationale': cand['rationale'],
                    'question': cand['question']
                })

        return candidate_pool