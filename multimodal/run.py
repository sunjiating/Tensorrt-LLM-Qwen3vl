import argparse
import json
import os

from utils import add_common_args, compute_str_match_rate

import tensorrt_llm
import tensorrt_llm.profiler as profiler
from tensorrt_llm import logger
# from tensorrt_llm.runtime import MultimodalModelRunner
from tensorrt_llm.runtime.qwen3_vl_multimodal_model_runner import Qwen3VlMultimodalModelRunner
# import qwen3_vl


def print_result(model, input_text, output_text, args):
    logger.info("---------------------------------------------------------")
    if model.model_type != 'nougat':
        logger.info(f"\n[Q] {input_text}")
    for i in range(len(output_text)):
        logger.info(f"\n[A]: {output_text[i]}")

    if args.num_beams == 1:
        output_ids = model.tokenizer(output_text[0][0],
                                     add_special_tokens=False)['input_ids']
        logger.info(f"Generated {len(output_ids)} tokens")

    if args.check_accuracy:
        if model.model_type != 'nougat':
            if model.model_type == "vila":
                for i in range(len(args.image_path.split(args.path_sep))):
                    if i % 2 == 0:
                        assert output_text[i][0].lower(
                        ) == "the image captures a bustling city intersection teeming with life. from the perspective of a car's dashboard camera, we see"
                    else:
                        assert output_text[i][0].lower(
                        ) == "the image captures the iconic merlion statue in singapore, a renowned worldwide landmark. the merlion, a mythical"
            elif model.model_type == "llava":
                for i in range(len(args.image_path.split(args.path_sep))):
                    assert output_text[i][0].lower() == 'singapore'
            elif model.model_type == 'fuyu':
                assert output_text[0][0].lower() == '4'
            elif model.model_type == "pix2struct":
                assert "characteristic | cat food, day | cat food, wet | cat treats" in output_text[
                    0][0].lower()
            elif model.model_type in [
                    'blip2', 'neva', 'phi-3-vision', 'llava_next',
                    'phi-4-multimodal', 'pixtral'
            ]:
                assert 'singapore' in output_text[0][0].lower()
            elif model.model_type == 'video-neva':
                assert 'robot' in output_text[0][0].lower()
            elif model.model_type == 'kosmos-2':
                assert 'snowman' in output_text[0][0].lower()
            elif model.model_type == "mllama":
                if "If I had to write a haiku for this one" in input_text:
                    ref_1 = ", it would be:.\\nPeter Rabbit is a rabbit.\\nHe lives in a cozy little house.\\nHe's a very good rabbit.\\"
                    ref_2 = "Here is a haiku for the image:\n\n"

                elif "Answer:" in input_text:
                    ref_1 = "2,173. <OCR/> A 1 2 3 4 5 6 Date Income 2005-12-17"
                    ref_2 = "Answer: 2,173. <OCR/> 1 2 3 4 5 6 Date Income 2005-12-17"

                elif "The key to life is" in input_text:
                    ref_1 = "to find your passion and pursue it with all your heart. For me, that passion is photography. I love capturing the beauty of the world around me"
                    ref_2 = "not to be found in the external world,"
                output = output_text[0][0]
                match_rate = max(compute_str_match_rate(ref_1, output),
                                 compute_str_match_rate(ref_2, output))
                logger.info(f"match rate: {match_rate}")
                assert match_rate >= 50, \
                    f"expected results: '{ref_1}' or '{ref_2}', generated results: '{output}'"

            elif model.model_type == 'llava_onevision':
                if args.video_path is None:
                    assert 'singapore' in output_text[0][0].lower()
                else:
                    assert 'the video is funny because the child\'s actions are' in output_text[
                        0][0].lower()
            elif model.model_type == "qwen2_vl":
                assert 'dog' in output_text[0][0].lower()
            else:
                assert output_text[0][0].lower() == 'singapore'

    if args.run_profiling:
        msec_per_batch = lambda name: 1000 * profiler.elapsed_time_in_sec(
            name) / args.profiling_iterations
        logger.info('Latencies per batch (msec)')
        logger.info('e2e generation: %.1f' % (msec_per_batch('Generate')))
        logger.info(' ' * 2 + 'Preprocessing: %.1f' %
                    (msec_per_batch('Preprocess')))
        logger.info(' ' * 4 + 'Vision encoder: %.1f' %
                    (msec_per_batch('Vision encoder')))
        if profiler.elapsed_time_in_sec('Feature transform') is not None:
            logger.info(' ' * 4 + 'Feature transform: %.1f' %
                        (msec_per_batch('Feature transform')))
        logger.info(' ' * 2 + 'LLM generate: %.1f' % (msec_per_batch('LLM')))
        logger.info(' ' * 2 + 'Tokenizer decode: %.1f' %
                    (msec_per_batch('Tokenizer decode')))

    logger.info("---------------------------------------------------------")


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


if __name__ == '__main__':
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser()
    parser = add_common_args(parser)
    args = parser.parse_args()
    logger.set_level(args.log_level)

    args.image_path = ['/code/tensorrt_llm/image_000220.jpg']
    # args.input_text = ["Question: Describe this image. Answer:"]
    args.input_text = [DETECTION_PROMPT]
    # print(args)

    model = Qwen3VlMultimodalModelRunner(args)
    visual_data = model.load_test_data(args.image_path, args.video_path)
    audio_data = model.load_test_audio(args.audio_path)

    if args.run_profiling:
        num_warmup_iters = 3  # Multiple iterations to load both vision and LLM engines into memory
        for _ in range(num_warmup_iters):
            input_text, output_text = model.run(args.input_text, visual_data,
                                                audio_data, args.max_new_tokens)
        profiler.reset()

    num_iters = args.profiling_iterations if args.run_profiling else 1

    for _ in range(num_iters):
        input_text, output_text = model.run(args.input_text, visual_data,
                                            audio_data, args.max_new_tokens)

    runtime_rank = tensorrt_llm.mpi_rank()
    if runtime_rank == 0:
        print_result(model, input_text, output_text, args)

# TODO: raise error if VILA mode 1 with C++ runtime
