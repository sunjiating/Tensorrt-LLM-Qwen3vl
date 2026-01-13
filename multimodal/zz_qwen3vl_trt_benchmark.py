import argparse
import json
import os
import time
from typing import Iterable, Optional, List, Tuple

import torch

from tensorrt_llm import logger
# from tensorrt_llm.runtime import MultimodalModelRunner
from tensorrt_llm.runtime.qwen3_vl_multimodal_model_runner import Qwen3VlMultimodalModelRunner
import qwen3_vl

from utils import add_common_args


def _validate_args(args: argparse.Namespace) -> None:
    if args.engine_dir is None:
        raise ValueError("请通过 --engine_dir 指定TensorRT-LLM导出的引擎目录")
    if not os.path.isdir(args.engine_dir):
        raise ValueError(f"未找到引擎目录: {args.engine_dir}")

    if args.hf_model_dir is None:
        raise ValueError("请通过 --hf_model_dir 指定Qwen2-VL分词器和配置所在目录")
    if not os.path.isdir(args.hf_model_dir):
        raise ValueError(f"未找到分词器目录: {args.hf_model_dir}")

    if not args.image_path:
        raise ValueError("请通过 --image_path 指定至少一张待分析图片")

    missing_images = [p for p in args.image_path if not os.path.exists(p)]
    if missing_images:
        raise ValueError(f"以下图片文件不存在: {missing_images}")


    # if args.batch_size != 1:
    #     logger.warning("基准脚本仅支持 batch_size=1, 已强制设为1")
    #     args.batch_size = 1
    # if len(args.input_text) != args.batch_size:
    #     args.input_text = [args.input_text[0]] * args.batch_size


def _patch_tokenizer(model: Qwen3VlMultimodalModelRunner) -> None:
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None or getattr(tokenizer, "_safe_convert_patched", False):
        return

    original_convert = tokenizer.convert_tokens_to_string
    original_id_to_token = getattr(tokenizer, "_convert_id_to_token", None)

    def safe_convert(tokens: Optional[Iterable[str]]):
        if tokens is None:
            return ""
        if isinstance(tokens, (list, tuple)):
            tokens = [t for t in tokens if t is not None]
        return original_convert(tokens)

    tokenizer.convert_tokens_to_string = safe_convert  # type: ignore[assignment]

    if callable(original_id_to_token):

        def safe_convert_id(index):
            token = original_id_to_token(index)
            if token is None:
                unk = getattr(tokenizer, "unk_token", None)
                return unk if isinstance(unk, str) else ""
            return token

        tokenizer._convert_id_to_token = safe_convert_id  # type: ignore[assignment]

    setattr(tokenizer, "_safe_convert_patched", True)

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



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen3-VL-2B TensorRT-LLM 推理帧率测试")
    parser = add_common_args(parser)
    parser.add_argument('--prompt',
                        type=str,
                        default="Question: Describe this image. Answer:",
                        help='当未指定 --input_text 时使用的默认文本提示')
    parser.add_argument('--warmup',
                        type=int,
                        default=5,
                        help='正式计时前的预热次数')
    parser.add_argument('--iterations',
                        type=int,
                        default=50,
                        help='统计帧率的推理轮数')

    args = parser.parse_args()
    args.input_text = ["Question: Describe this image. Answer:"]
    args.image_path = ["/code/tensorrt_llm/image_000220.jpg"]
    _validate_args(args)

    
    args.input_text = [DETECTION_PROMPT]

    # os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    logger.set_level(args.log_level)

    model = Qwen3VlMultimodalModelRunner(args)

    visual_data = model.load_test_data(args.image_path, args.video_path)
    audio_data = model.load_test_audio(args.audio_path)

    for _ in range(args.warmup):
        model.run(args.input_text, visual_data, audio_data, args.max_new_tokens)
    torch.cuda.synchronize()

    start = time.perf_counter()
    results = []
    timings = []
    for _ in range(args.iterations):
        output = model.run(args.input_text, visual_data, audio_data, args.max_new_tokens,timing=True)
        if len(output) == 3:  # 包含计时信息
            input_text, output_text, timing_info = output
            results.append(output_text)
            timings.append(timing_info)
        else:  # 不包含计时信息（兼容性）
            input_text, output_text = output
            results.append(output_text)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start

    latency_ms = (duration / args.iterations) * 1000
    fps = args.iterations / duration if duration > 0 else float('inf')

    # 计算setup_inputs和generate的平均耗时
    if timings:
        import numpy as np
        setup_inputs_time = [t['setup_inputs_time'] for t in timings]
        preprocess_time = [t['preprocess_time'] for t in timings]
        llm_time = [t['llm_time'] for t in timings]
        tokenizer_decode_time = [t['tokenizer_decode_time'] for t in timings]
        total_time = [t['total_time'] for t in timings]

        avg_setup_inputs_time = np.mean(setup_inputs_time)
        avg_preprocess_time = np.mean(preprocess_time)
        avg_llm_time = np.mean(llm_time)
        avg_tokenizer_decode_time = np.mean(tokenizer_decode_time)
        avg_total_time = np.mean(total_time)

        logger.info("========= Qwen3-VL-2B 推理性能详细分析 =========")
        logger.info(f"平均单次推理耗时: {latency_ms:.2f} ms")
        logger.info(f"单张图片推理帧率: {fps:.2f} FPS")
        logger.info("")
        logger.info("【详细耗时分析】")
        logger.info(f"setup_inputs 平均耗时: {avg_setup_inputs_time*1000:.2f} ms ({avg_setup_inputs_time/avg_total_time*100:.1f}%)")
        logger.info(f"preprocess 平均耗时: {avg_preprocess_time*1000:.2f} ms ({avg_preprocess_time/avg_total_time*100:.1f}%)")
        logger.info(f"llm 平均耗时:     {avg_llm_time*1000:.2f} ms ({avg_llm_time/avg_total_time*100:.1f}%)")
        logger.info(f"tokenizer_decode 平均耗时:     {avg_tokenizer_decode_time*1000:.2f} ms ({avg_tokenizer_decode_time/avg_total_time*100:.1f}%)")
        logger.info(f"总计耗时 (setup+gen):  {avg_total_time*1000:.2f} ms")
        logger.info("")
        logger.info("【性能统计】")
        logger.info(f"setup_inputs P95: {np.percentile(setup_inputs_time, 95)*1000:.2f} ms")
        logger.info(f"preprocess P50: {np.percentile(preprocess_time, 50)*1000:.2f} ms")
        logger.info(f"preprocess P95: {np.percentile(preprocess_time, 95)*1000:.2f} ms")
        logger.info(f"llm P50:     {np.percentile(llm_time, 50)*1000:.2f} ms")
        logger.info(f"llm P95:     {np.percentile(llm_time, 95)*1000:.2f} ms")
        logger.info(f"tokenizer_decode P50:     {np.percentile(tokenizer_decode_time, 50)*1000:.2f} ms")
        logger.info(f"tokenizer_decode P95:     {np.percentile(tokenizer_decode_time, 95)*1000:.2f} ms")
    else:
        logger.info("========= Qwen3-VL-2B 推理性能 =========")
        logger.info(f"平均单次推理耗时: {latency_ms:.2f} ms")
        logger.info(f"单张图片推理帧率: {fps:.2f} FPS")

    # 输出最后一次推理结果
    print("\n最后一次推理结果:")
    print("-" * 50)
    for i, text in enumerate(results[-1]):
        print(f"输出 {i+1}: {text}")
    print("-" * 50)



if __name__ == '__main__':
    main()

