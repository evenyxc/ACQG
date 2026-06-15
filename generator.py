import torch
from typing import Dict, Any, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
import re


class ACQGGenerator:
    def __init__(self, config, few_shot_optimizer=None):
        self.config = config
        self.device = config.device
        self.few_shot_optimizer = few_shot_optimizer

        print(f"加载生成模型: {config.llm_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        self.model.eval()

    def generate(self, context: str, answer: str) -> Dict[str, str]:
        if self.few_shot_optimizer:
            prompt = self.few_shot_optimizer.adaptive_optimization(context, answer)
        else:
            prompt = f"""基于以下上下文和答案，生成思维链和多跳问题。

上下文: {context}
答案: {answer}

请先生成详细的思维链推理过程，然后基于推理生成多跳问题。

思维链:"""

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=self.config.max_input_tokens)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature_inference,
                top_p=self.config.top_p,
                repetition_penalty=self.config.repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                               skip_special_tokens=True)
        rationale, question = self._parse_output(generated_text)

        result = {
            'context': context,
            'answer': answer,
            'prompt': prompt,
            'generated_text': generated_text,
            'rationale': rationale,
            'question': question,
            'few_shot_used': self.few_shot_optimizer is not None
        }

        return result

    def _parse_output(self, text: str) -> Tuple[str, str]:
        patterns = [
            (r"思维链:?(.*?)(?:问题:|\n\n|$)", r"问题:?(.*?)(?:$|\n\n)"),
            (r"Rationale:?(.*?)(?:Question:|\n\n|$)", r"Question:?(.*?)(?:$|\n\n)"),
            (r"推理过程:?(.*?)(?:问题:|\n\n|$)", r"问题:?(.*?)(?:$|\n\n)")
        ]

        for rationale_pattern, question_pattern in patterns:
            rationale_match = re.search(rationale_pattern, text, re.DOTALL | re.IGNORECASE)
            question_match = re.search(question_pattern, text, re.DOTALL | re.IGNORECASE)

            if rationale_match and question_match:
                rationale = rationale_match.group(1).strip()
                question = question_match.group(1).strip()
                return rationale, question

        lines = text.strip().split('\n')
        if len(lines) >= 2:
            rationale = lines[0].strip()
            question = lines[-1].strip()

            question = question.replace('问题:', '').replace('Question:', '').strip()

            return rationale, question

        return "", ""

    def batch_generate(self, instances: List[Dict]) -> List[Dict]:
        results = []

        for instance in instances:
            result = self.generate(instance['context'], instance['answer'])
            results.append(result)

        return results