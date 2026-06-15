import argparse
import json
from typing import List, Dict, Any
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import ACQGConfig
from data_loader import DataLoader, MultiHopInstance
from forward_sampler import ForwardSampler
from evaluator import MultiDimensionalEvaluator
from example_constructor import ExampleConstructor
from few_shot_optimizer import FewShotOptimizer
from generator import ACQGGenerator
import utils


class ACQGPlusPipeline:
    def __init__(self, config_path: str = None):
        # 加载配置
        self.config = ACQGConfig()
        if config_path and os.path.exists(config_path):
            self._load_config(config_path)

        self.logger = utils.setup_logging()
        self.data_loader = DataLoader(self.config)
        self.forward_sampler = None
        self.evaluator = None
        self.example_constructor = None
        self.few_shot_optimizer = None
        self.generator = None

    def _load_config(self, config_path: str):
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        for key, value in config_data.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

    def run_phase1_forward_sampling(self, data_path: str, dataset_type: str = "hotpotqa"):
        self.logger.info("开始阶段1：前向采样")

        if dataset_type.lower() == "hotpotqa":
            instances = self.data_loader.load_hotpotqa(data_path)
        elif dataset_type.lower() == "musique":
            instances = self.data_loader.load_musique(data_path)
        else:
            raise ValueError(f"不支持的数据集类型: {dataset_type}")

        instances = self.data_loader.filter_and_truncate(instances, self.config.max_input_tokens)

        exploration_set = self.data_loader.create_exploration_set(
            instances, self.config.exploration_set_size
        )
        self.forward_sampler = ForwardSampler(self.config)

        candidate_pool = self.forward_sampler.sample_exploration_set(
            exploration_set, len(exploration_set)
        )

        output_path = os.path.join(self.config.output_dir, "candidate_pool.json")
        utils.save_results(candidate_pool, output_path)

        return candidate_pool

    def run_phase2_evaluation(self, candidate_pool: List[Dict]):
        self.logger.info("开始阶段2：多维评估")
        self.evaluator = MultiDimensionalEvaluator(self.config)
        evaluated_pool = self.evaluator.evaluate_candidate_pool(candidate_pool)
        output_path = os.path.join(self.config.output_dir, "evaluated_pool.json")
        utils.save_results(evaluated_pool, output_path)
        self.logger.info(f"阶段2完成，评估了 {len(evaluated_pool)} 个样本")
        return evaluated_pool

    def run_phase3_example_construction(self, evaluated_pool: List[Dict]):
        self.logger.info("开始阶段3：样例构造")
        self.example_constructor = ExampleConstructor(self.config)
        high_quality = self.example_constructor.filter_high_quality_examples(
            evaluated_pool, self.config.alignment_threshold
        )
        best_examples = self.example_constructor.select_best_per_instance(high_quality)
        example_pool = self.example_constructor.construct_example_pool(
            best_examples, self.config.example_pool_path
        )

        self.logger.info(f"阶段3完成，构造了 {len(example_pool)} 个样例")
        return example_pool

    def run_phase4_few_shot_generation(self, test_instances: List[Dict],
                                       example_pool: List[Dict] = None):
        self.logger.info("开始阶段4：少样本生成")
        if example_pool is None and os.path.exists(self.config.example_pool_path):
            example_pool = self.example_constructor.load_example_pool(
                self.config.example_pool_path
            )

        if not example_pool:
            raise ValueError("未找到样例池")

        self.few_shot_optimizer = FewShotOptimizer(self.config)
        self.few_shot_optimizer.load_and_prepare_examples(example_pool)
        self.generator = ACQGGenerator(self.config, self.few_shot_optimizer)
        results = self.generator.batch_generate(test_instances)

        output_path = os.path.join(self.config.output_dir, "generation_results.json")
        utils.save_results(results, output_path)

        if all('reference_question' in inst and inst['reference_question'] for inst in test_instances):
            predictions = [r['question'] for r in results]
            references = [inst.get('reference_question', '') for inst in test_instances]

            metrics = utils.calculate_metrics(predictions, references)
            self.logger.info(f"评估指标: {metrics}")

            metrics_path = os.path.join(self.config.output_dir, "metrics.json")
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2)

        self.logger.info(f"阶段4完成，生成了 {len(results)} 个问题")
        return results

    def run_zero_shot_generation(self, test_instances: List[Dict]):
        self.logger.info("运行零样本生成")

        zero_shot_generator = ACQGGenerator(self.config, few_shot_optimizer=None)

        results = zero_shot_generator.batch_generate(test_instances)
        output_path = os.path.join(self.config.output_dir, "zero_shot_results.json")
        utils.save_results(results, output_path)

        return results

    def run_full_pipeline(self, train_data_path: str, test_data_path: str,
                          dataset_type: str = "hotpotqa"):
        self.logger.info("开始运行完整流程")

        candidate_pool = self.run_phase1_forward_sampling(train_data_path, dataset_type)
        evaluated_pool = self.run_phase2_evaluation(candidate_pool)
        example_pool = self.run_phase3_example_construction(evaluated_pool)
        if dataset_type.lower() == "hotpotqa":
            test_instances = self.data_loader.load_hotpotqa(test_data_path)
        else:
            test_instances = self.data_loader.load_musique(test_data_path)

        test_instances = self.data_loader.filter_and_truncate(
            test_instances, self.config.max_input_tokens
        )

        test_data_for_generation = []
        for inst in test_instances:
            test_data_for_generation.append({
                'context': inst.context,
                'answer': inst.answer,
                'reference_question': inst.question
            })

        few_shot_results = self.run_phase4_few_shot_generation(
            test_data_for_generation, example_pool
        )

        zero_shot_results = self.run_zero_shot_generation(test_data_for_generation)
        self.logger.info("完整流程完成！")

        return {
            'few_shot': few_shot_results,
            'zero_shot': zero_shot_results,
            'example_pool': example_pool
        }


def main():
    parser = argparse.ArgumentParser(description="ACQG+ 多跳问题生成")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "sample", "evaluate", "construct", "generate"],
                        help="运行模式")
    parser.add_argument("--train_data", type=str, help="训练数据路径")
    parser.add_argument("--test_data", type=str, help="测试数据路径")
    parser.add_argument("--dataset", type=str, default="hotpotqa",
                        choices=["hotpotqa", "musique"], help="数据集类型")
    parser.add_argument("--config", type=str, help="配置文件路径")
    args = parser.parse_args()
    pipeline = ACQGPlusPipeline(args.config)

    if args.mode == "full":
        if not args.train_data or not args.test_data:
            print("完整模式需要提供训练数据和测试数据")
            return

        pipeline.run_full_pipeline(args.train_data, args.test_data, args.dataset)

    elif args.mode == "sample":
        if not args.train_data:
            print("采样模式需要提供训练数据")
            return

        pipeline.run_phase1_forward_sampling(args.train_data, args.dataset)

    elif args.mode == "evaluate":
        candidate_pool_path = os.path.join(pipeline.config.output_dir, "candidate_pool.json")
        if os.path.exists(candidate_pool_path):
            candidate_pool = utils.load_results(candidate_pool_path)
            pipeline.run_phase2_evaluation(candidate_pool)
        else:
            print(f"未找到候选池文件: {candidate_pool_path}")

    elif args.mode == "construct":
        evaluated_pool_path = os.path.join(pipeline.config.output_dir, "evaluated_pool.json")
        if os.path.exists(evaluated_pool_path):
            evaluated_pool = utils.load_results(evaluated_pool_path)
            pipeline.run_phase3_example_construction(evaluated_pool)
        else:
            print(f"未找到已评估的候选池文件: {evaluated_pool_path}")

    elif args.mode == "generate":
        if not args.test_data:
            print("生成模式需要提供测试数据")
            return

        # 加载测试数据
        if args.dataset.lower() == "hotpotqa":
            test_instances = pipeline.data_loader.load_hotpotqa(args.test_data)
        else:
            test_instances = pipeline.data_loader.load_musique(args.test_data)

        test_instances = pipeline.data_loader.filter_and_truncate(
            test_instances, pipeline.config.max_input_tokens
        )

        test_data_for_generation = []
        for inst in test_instances:
            test_data_for_generation.append({
                'context': inst.context,
                'answer': inst.answer,
                'reference_question': inst.question
            })
        pipeline.run_phase4_few_shot_generation(test_data_for_generation)

if __name__ == "__main__":
    main()