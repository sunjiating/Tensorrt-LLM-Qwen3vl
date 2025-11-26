import argparse
import json
import os
import torch
from tensorrt_llm.inputs import default_multimodal_input_loader
from tensorrt_llm.llmapi import LLM, SamplingParams
from PIL import Image

# 设置随机种子以固定输出
import random
import numpy as np
seed = 42  # 可以设置为任意固定值
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
# device = "cuda:0"

class Qwen3VLPyTorchDeploy:
    """Qwen3-VL PyTorch 后端部署类"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        max_seq_len: int = 4096,
        max_batch_size: int = 1,
        max_num_tokens: int = 16384,
    ):
        """
        初始化模型
        
        Args:
            model_path: 模型路径
            device: 设备
            max_seq_len: 最大序列长度
            max_batch_size: 最大批次大小
            max_num_tokens: 最大 token 数
        """
        self.model_path = model_path
        self.device = device
        self.max_seq_len = max_seq_len
        self.max_batch_size = max_batch_size
        
        print(f"正在加载模型: {model_path}")
        
        # 使用 TensorRT-LLM 的 LLM API（PyTorch 后端）
        # 使用 float16 以支持 FlashAttention
        self.llm = LLM(
            model=model_path,
            backend="pytorch",
            dtype="bf16",  # FlashAttention 需要 fp16 或 bf16
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            trust_remote_code=True,
        )
        
        self.tokenizer = self.llm.tokenizer
        
        print("模型加载完成")
    
    def generate(
        self,
        image_paths: list,
        text_prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.5,
    ):
        """
        生成文本（使用 TensorRT-LLM LLM API 的生成方法）
        
        Args:
            image_paths: 图像路径列表
            text_prompt: 文本提示
            max_new_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: top-p 采样参数
            
        Returns:
            生成的文本列表
        """
        # 加载图像
        images = []
        for img_path in image_paths:
            image = Image.open(img_path).convert('RGB')
            image = image.resize((1024, 1024))
            images.append(image)
        
        # 构建 messages 格式
        # messages = [{
        #     "role": "user",
        #     "content": [
        #         {
        #             "type": "image",
        #             "image": image,
        #         },
        #         {
        #             "type": "text",
        #             "text": text_prompt,
        #         },
        #     ],
        # } for image in images]

        media_inputs = [[img] for img in images]
        
        # 使用 default_multimodal_input_loader 准备输入
        inputs = default_multimodal_input_loader(
            tokenizer=self.tokenizer,
            model_dir=self.model_path,
            model_type="qwen3_vl",
            modality="image",
            prompts=[text_prompt] * len(image_paths),
            media=media_inputs,
            image_data_format="pt",
            device=self.device,  # 确保在 GPU 上
        )
        
        # 确保多模态数据是 float16（FlashAttention 需要）
        # for input_dict in inputs:
        #     if "multi_modal_data" in input_dict:
        #         for key, value in input_dict["multi_modal_data"].items():
        #             if isinstance(value, torch.Tensor):
        #                 input_dict["multi_modal_data"][key] = value.to(torch.float16)
        def recursive_to_fp16(obj):
            if isinstance(obj, torch.Tensor):
                return obj.to(torch.float16)
            elif isinstance(obj, dict):
                return {k: recursive_to_fp16(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [recursive_to_fp16(v) for v in obj]
            else:
                return obj

        inputs = recursive_to_fp16(inputs)
        
        # 创建采样参数
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,            
        )
        
        # 使用 LLM API 的 generate 方法
        outputs = self.llm.generate(
            inputs=inputs,
            sampling_params=sampling_params,
        )
        
        # 提取生成的文本
        generated_texts = []
        for output in outputs:
            if hasattr(output, 'outputs') and len(output.outputs) > 0:
                generated_texts.append(output.outputs[0].text)
            else:
                generated_texts.append("")
        
        return generated_texts


# 82类目标定义
TARGET_CLASSES = [
    "人", "人-头", "人-头顶", "人-手", "人-腿", "人-躺", "人-趴", 
    "美团外卖员", "饿了么外卖员", 
    "小汽车", "皮卡", "面包车", "面包车-救护车", "房车",
    "卡车", "卡车-厢式", "卡车-牵引车", "卡车-渣土车", "卡车-栏板式", 
    "卡车-平板式", "卡车-仓栅式", "卡车-救援拖车", "卡车-运输拖车", 
    "卡车-工程车拖车", "卡车-道路救援", "卡车-厢式-危化车",
    "工程车", "叉车", "推土机", "吊车", "压路机", "挖掘机", 
    "应用类车", "水泥罐车", "油罐车", "洒水车", "清扫车", "雾炮车", 
    "抑尘车", "混凝土车-搅拌式", "混凝土车-土泵式",
    "消防车", "垃圾车", "公共交通类车", "农用拖拉机", 
    "自行车", "非机动车", "非机动车堆", "手推车", "电动滑板车", 
    "摩托车", "摩托车-四轮", "电动摩托车", "电动自行车",
    "三轮车", "人力三轮车", "货三轮车", "客三轮车", 
    "火车", "其他车", "塔吊", "轮胎", "反光镜",
    "猫", "狗", "鸡", "鸭", "鹅", "牛", "羊", "猪", "马",
    "驴", "兔", "鹿", "狐", "猴", "狼", "熊", "象", "鸟", 
    "遛狗牵绳"
]

# 生成提示词
DETECTION_PROMPT = f"""请仔细分析提供的图像，并尝试找出图片中{json.dumps(TARGET_CLASSES, ensure_ascii=False)}这82类所有目标,若存在则以json的格式输出它们的二维坐标位置，若不存在则输出为空列表。"""


def main():
    parser = argparse.ArgumentParser(description="Qwen3-VL PyTorch 后端部署")
    parser.add_argument(
        "--model_path", type=str, 
        default="/code/tensorrt_llm/models/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203",
        help="模型路径"
    )
    parser.add_argument(
        "--image_path",
        type=str,
        nargs="+",
        default=["/code/tensorrt_llm/image_000220.jpg"],
        help="图像路径（可多个）",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=DETECTION_PROMPT,
        # default="Question: Describe this image. Answer:",
        help="文本提示",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="最大生成 token 数",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="设备",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=3072,
        help="最大序列长度",
    )
    parser.add_argument(
        "--max_batch_size",
        type=int,
        default=1,
        help="最大批次大小",
    )
    parser.add_argument(
        "--max_num_tokens",
        type=int,
        default=3072,
        help="最大 token 数",
    )
    
    args = parser.parse_args()
    
    # 设置环境变量
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # 初始化部署类
    deploy = Qwen3VLPyTorchDeploy(
        model_path=args.model_path,
        device=args.device,
        max_seq_len=args.max_seq_len,
        max_batch_size=args.max_batch_size,
        max_num_tokens=args.max_num_tokens,
    )
    
    # 执行生成
    print(f"\n图像路径: {args.image_path}")
    print(f"文本提示: {args.text}")
    print("\n正在生成...")
    
    outputs = deploy.generate(
        image_paths=args.image_path,
        text_prompt=args.text,
        max_new_tokens=args.max_new_tokens,
        temperature=0.1,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.1,
    )
    
    print("\n生成结果:")
    print("-" * 50)
    for i, text in enumerate(outputs):
        print(f"输出 {i+1}: {text}")
    print("-" * 50)


if __name__ == "__main__":
    main()