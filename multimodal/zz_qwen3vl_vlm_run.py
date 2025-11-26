import json
import torch
from vllm import LLM, SamplingParams  
from PIL import Image  
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

import os
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'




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

# 构造 Prompt 内容
DETECTION_PROMPT = f"请仔细分析提供的图像，并尝试找出图片中{json.dumps(TARGET_CLASSES, ensure_ascii=False)}这82类所有目标,若存在则以json的格式输出它们的二维坐标位置，若不存在则输出为空列表。"


def prepare_inputs_for_vllm(messages, processor):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # qwen_vl_utils 0.0.14+ reqired
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True
    )
    print(f"video_kwargs: {video_kwargs}")

    mm_data = {}
    if image_inputs is not None:
        mm_data['image'] = image_inputs
    if video_inputs is not None:
        mm_data['video'] = video_inputs

    return {
        'prompt': text,
        'multi_modal_data': mm_data,
        'mm_processor_kwargs': video_kwargs
    }



def qwen3_vl_vlm(image_path=r'/workspace/image_000220.jpg', input_text="Question: Describe this image. Answer:"):

    # 设置随机种子以固定输出
    import random
    import numpy as np
    seed = 42  # 可以设置为任意固定值
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    checkpoint_path = "/code/tensorrt_llm/models/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203"
    processor = AutoProcessor.from_pretrained(checkpoint_path)


    llm = LLM(
        model=checkpoint_path,
        # max_num_tokens=3072,
        max_model_len=3072, # 最大序列长度（输入+输出）
        max_num_seqs=1, # 最大批次大小（每次迭代的最大序列数）
        # max_batch_size=1,
        # max_input_len=2048,
        # max_prompt_embedding_table_size=1296,
        trust_remote_code=True,
        dtype="float16",
        seed=seed,
        mm_encoder_tp_mode="data",
        # enable_expert_parallel=True,
        # tensor_parallel_size=torch.cuda.device_count(),
        )

    #设置初始化采样参数
    sampling_params = SamplingParams(
        temperature=0.1, 
        top_k=50,
        top_p=0.9, 
        max_tokens=1024,
        repetition_penalty=1.1,
        stop_token_ids=[],
        )

    image = Image.open(image_path)  
    image = image.resize((1024, 1024))
    image = image.convert("RGB")
    # 修正：使用字典格式传递 prompt 和 multi_modal_data
    # 构造 Chat 消息列表
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": DETECTION_PROMPT},
            ],
        }
    ]

    
    inputs = [prepare_inputs_for_vllm(message, processor) for message in [messages]]
    # 4. 执行推理 (使用 llm.chat)
    # vLLM v0.6.3+ 支持 llm.chat，是处理 Instruct 模型最稳健的方式
    outputs = llm.generate(inputs, sampling_params=sampling_params)

    for o in outputs:  
        print(o.outputs[0].text)

if __name__ == "__main__":
    qwen3_vl_vlm()