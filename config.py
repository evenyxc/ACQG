class ACQGConfig:

    def __init__(self):
        # 模型配置
        self.llm_model_name = "deepseek-ai/DeepSeek-7B-Instruct"
        self.qa_model_name = "microsoft/deberta-v3-large"
        self.embedding_model = "sentence-transformers/all-mpnet-base-v2"

        # 生成参数
        self.max_input_tokens = 1024
        self.max_new_tokens = 512
        self.temperature = 0.75  # 前向采样温度
        self.temperature_inference = 0.6  # 推理温度
        self.top_p = 0.95
        self.repetition_penalty = 1.15

        # 前向采样参数
        self.num_samples_per_input = 5  # K值
        self.exploration_set_size = 1000  # N值

        # 评估参数
        self.coverage_threshold = 0.7  # τ值
        self.alignment_threshold = 0.75  # δ值

        # 评估权重
        self.alpha = 0.3  # 事实覆盖度权重
        self.beta = 0.4  # 往返一致性权重
        self.gamma = 0.3  # 多跳惩罚权重

        # 少样本参数
        self.num_few_shot_examples = 3

        # 路径配置
        self.example_pool_path = "data/example_pool.json"
        self.output_dir = "outputs"

        # 设备配置
        self.device = "cuda"

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}