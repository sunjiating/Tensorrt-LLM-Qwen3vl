import argparse
import math
import os
from tensorrt_llm.runtime.session import Session
import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorrt as trt
from time import time
import shutil
# import qwen3_vl
from transformers import AutoConfig, AutoProcessor
from tensorrt_llm._utils import torch_dtype_to_str
from tensorrt_llm.builder import Builder
from tensorrt_llm.tools.multimodal_builder import (
    compute_rotary_pos_emb, export_onnx, 
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration, Qwen3VLVisionRotaryEmbedding, Qwen3VLVisionModel,Qwen3VLVisionBlock,
    Qwen3VLVisionAttention,
)
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from qwen_vl_utils import process_vision_info  # 保持你原来用的工具函数
# from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

def fast_pos_embed_interpolate(grid_thw, num_grid_per_side, pos_embed, spatial_merge_size):
        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]
        device = grid_thw.device

        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, num_grid_per_side - 1, h)
            w_idxs = torch.linspace(0, num_grid_per_side - 1, w)

            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * num_grid_per_side
            base_h_ceil = h_idxs_ceil * num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
        weight_tensor = torch.tensor(weight_list, dtype=pos_embed.weight.dtype, device=device)
        pos_embeds = pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

        patch_pos_embeds_permute = []
        merge_size = spatial_merge_size
        for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            pos_embed = pos_embed.repeat(t, 1)
            pos_embed = (
                pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
            patch_pos_embeds_permute.append(pos_embed)
        patch_pos_embeds = torch.cat(patch_pos_embeds_permute)
        return patch_pos_embeds

def build_trt_engine(model_type,
                     input_sizes,
                     onnx_dir,
                     engine_dir,
                     max_batch_size,
                     dtype=torch.float16,
                     model_params=None,
                     onnx_name='model.onnx',
                     engine_name='model.engine',
                     delete_onnx=True,
                     logger=trt.Logger(trt.Logger.INFO)):
    """Build TensorRT engine from ONNX model.

    Args:
        model_params (dict): Optional model specific parameters, e.g.:
            - qwen2_vl_dim (int): Dimension for Qwen2-VL model
            - min_hw_dims (int): Minimum HW dimensions
            - max_hw_dims (int): Maximum HW dimensions
            - num_frames (int): Number of frames for video models
    """
    model_params = model_params or {}
    onnx_file = f'{onnx_dir}/{onnx_name}'
    engine_file = f'{engine_dir}/{engine_name}'
    config_file = f'{engine_dir}/config.json'
    logger.log(trt.Logger.INFO, f"Building TRT engine to {engine_file}")

    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    profile = builder.create_optimization_profile()

    config_args = {
        "precision": torch_dtype_to_str(dtype),
        "model_type": model_type,
        "strongly_typed": False,
        "max_batch_size": max_batch_size,
        "model_name": "multiModal"
    }

    if "num_frames" in model_params:
        config_args["num_frames"] = model_params["num_frames"]

    config_wrapper = Builder().create_builder_config(**config_args)
    config = config_wrapper.trt_builder_config

    parser = trt.OnnxParser(network, logger)

    with open(onnx_file, 'rb') as model:
        if not parser.parse(model.read(), os.path.abspath(onnx_file)):
            logger.log(trt.Logger.ERROR, "Failed parsing %s" % onnx_file)
            for error in range(parser.num_errors):
                logger.log(trt.Logger.ERROR, parser.get_error(error))
        logger.log(trt.Logger.INFO, "Succeeded parsing %s" % onnx_file)

    nBS = -1
    nMinBS = 1
    nOptBS = max(nMinBS, int(max_batch_size / 2))
    nMaxBS = max_batch_size

    # input sizes can be:
    # - integer list, when inputs are constant size images. e.g. [3, H, W]
    # - list of integer lists, when inputs are dynamic size images. e.g. [[1, 1, 2700], [1, 500, 2700], [1, 4096, 2700]]
    # - list of list of integer lists, when there are many inputs and each input have dynamic size. e.g.
    #   [[[1, 1, 2700], [1, 500, 2700], [1, 4096, 2700]], [[1, 1], [1, 1], [1,1]]]
    assert isinstance(input_sizes, list), "input_sizes must be a list"
    if model_type == "qwen2_vl":
        input_images = network.get_input(0)
        inputT = network.get_input(1)
        attenstion_mask = network.get_input(2)

        qwen2_vl_dim = model_params.get('qwen2_vl_dim', 0)
        min_hw_dims = model_params.get('min_hw_dims', 0)
        max_hw_dims = model_params.get('max_hw_dims', 0)

        assert min_hw_dims > 0, "min_hw_dims must be positive for qwen2_vl"
        assert max_hw_dims > 0, "max_hw_dims must be positive for qwen2_vl"

        multi_size_min = min_hw_dims
        multi_size_max = max_hw_dims * max_batch_size
        multi_size_opt = max(multi_size_min, int(multi_size_max / 2))

        inputT.shape = [-1, *input_sizes]
        profile.set_shape(inputT.name, [multi_size_min, *input_sizes],
                          [multi_size_opt, *input_sizes],
                          [multi_size_max, *input_sizes])

        input_images.shape = [-1, qwen2_vl_dim]
        profile.set_shape(input_images.name, [multi_size_min, qwen2_vl_dim],
                          [multi_size_opt, qwen2_vl_dim],
                          [multi_size_max, qwen2_vl_dim])

        attenstion_mask.shape = [1, -1, -1]
        profile.set_shape(attenstion_mask.name,
                          [1, multi_size_min, multi_size_min],
                          [1, multi_size_opt, multi_size_opt],
                          [1, multi_size_max, multi_size_max])
    if model_type == "qwen3_vl":
        input_images = network.get_input(0)
        pos_embeds = network.get_input(1)
        rotary_pos_emb = network.get_input(2)
        attention_mask = network.get_input(3)

        qwen3_vl_dim = model_params.get('qwen3_vl_dim', 0)
        vision_hidden_dim = model_params.get('vision_hidden_dim', 0)
        rotary_pos_emb_dim = model_params.get('rotary_pos_emb_dim', 0)
        min_hw_dims = model_params.get('min_hw_dims', 0)
        max_hw_dims = model_params.get('max_hw_dims', 0)

        assert qwen3_vl_dim > 0, "qwen3_vl_dim must be positive for qwen3_vl"
        assert vision_hidden_dim > 0, "vision_hidden_dim must be positive for qwen3_vl"
        assert rotary_pos_emb_dim > 0, "rotary_pos_emb_dim must be positive for qwen3_vl"
        assert min_hw_dims > 0, "min_hw_dims must be positive for qwen3_vl"
        assert max_hw_dims > 0, "max_hw_dims must be positive for qwen3_vl"

        multi_size_min = min_hw_dims
        multi_size_max = max_hw_dims * max_batch_size
        multi_size_opt = max(multi_size_min, int(multi_size_max / 2))

        input_images.shape = [-1, qwen3_vl_dim]
        profile.set_shape(
            input_images.name,
            [multi_size_min, qwen3_vl_dim],
            [multi_size_opt, qwen3_vl_dim],
            [multi_size_max, qwen3_vl_dim],
        )

        pos_embeds.shape = [-1, vision_hidden_dim]
        profile.set_shape(
            pos_embeds.name,
            [multi_size_min, vision_hidden_dim],
            [multi_size_opt, vision_hidden_dim],
            [multi_size_max, vision_hidden_dim],
        )

        rotary_pos_emb.shape = [-1, rotary_pos_emb_dim]
        profile.set_shape(
            rotary_pos_emb.name,
            [multi_size_min, rotary_pos_emb_dim],
            [multi_size_opt, rotary_pos_emb_dim],
            [multi_size_max, rotary_pos_emb_dim],
        )

        attention_mask.shape = [1, -1, -1]
        profile.set_shape(
            attention_mask.name,
            [1, multi_size_min, multi_size_min],
            [1, multi_size_opt, multi_size_opt],
            [1, multi_size_max, multi_size_max],
        )
    elif model_type == "qwen2_audio":
        inputT = network.get_input(0)
        mask = network.get_input(1)

        num_mul_bins = model_params.get('num_mul_bins', 0)
        max_mel_seq_len = model_params.get('max_mel_seq_len', 0)

        assert num_mul_bins > 0, "num_mul_bins must be positive for qwen2_audio"
        assert max_mel_seq_len > 0, "max_mel_seq_len must be positive for qwen2_audio"

        inputT.shape = [nBS, num_mul_bins, max_mel_seq_len]
        max_seq_len = (max_mel_seq_len - 2) // 2 + 1
        mask.shape = [nBS, 1, max_seq_len, max_seq_len]

        profile.set_shape(
            inputT.name,
            [nMinBS, num_mul_bins, max_mel_seq_len],
            [nOptBS, num_mul_bins, max_mel_seq_len],
            [nMaxBS, num_mul_bins, max_mel_seq_len],
        )
        profile.set_shape(
            mask.name,
            [nMinBS, 1, max_seq_len, max_seq_len],
            [nOptBS, 1, max_seq_len, max_seq_len],
            [nMaxBS, 1, max_seq_len, max_seq_len],
        )
    else:
        if isinstance(input_sizes[0], int):
            logger.log(trt.Logger.INFO, f"Processed input sizes {input_sizes}")
            inputT = network.get_input(0)
            inputT.shape = [nBS, *input_sizes]
            min_size = opt_size = max_size = input_sizes
            profile.set_shape(inputT.name, [nMinBS, *min_size],
                              [nOptBS, *opt_size], [nMaxBS, *max_size])
        elif isinstance(input_sizes[0], list) and isinstance(
                input_sizes[0][0], list):
            for idx, input_size in enumerate(input_sizes):
                assert len(input_size) == 3
                inputT = network.get_input(idx)
                min_size, opt_size, max_size = input_size
                profile.set_shape(inputT.name, [nMinBS, *min_size],
                                  [nOptBS, *opt_size], [nMaxBS, *max_size])
        elif len(input_sizes) == 3 and isinstance(input_sizes[0], list):
            inputT = network.get_input(0)
            min_size, opt_size, max_size = input_sizes
            profile.set_shape(inputT.name, [nMinBS, *min_size],
                              [nOptBS, *opt_size], [nMaxBS, *max_size])
            logger.log(
                trt.Logger.INFO,
                f"Processed min/opt/max input sizes {min_size}/{opt_size}/{max_size}"
            )
        else:
            raise ValueError(f"invalid input sizes: {input_sizes}")

    config.add_optimization_profile(profile)

    t0 = time()
    engine_string = builder.build_serialized_network(network, config)
    t1 = time()
    if engine_string is None:
        raise RuntimeError("Failed building %s" % (engine_file))
    else:
        logger.log(trt.Logger.INFO,
                   "Succeeded building %s in %d s" % (engine_file, t1 - t0))

        logger.log(trt.Logger.INFO, 'Recording engine output shape in config')
        engine_session = Session.from_serialized_engine(engine_string)
        output_tensor_name = network.get_output(0).name
        output_shape = engine_session.engine.get_tensor_shape(
            output_tensor_name)
        output_shape = list(output_shape)
        config_wrapper.output_shape = output_shape

        os.makedirs(engine_dir, exist_ok=True)
        with open(engine_file, 'wb') as f:
            f.write(engine_string)

        # Clear onnx files since we no longer need them after a successful engine build
        if delete_onnx:
            shutil.rmtree(onnx_dir)

    Builder.save_config(config_wrapper, config_file)

def build_qwen3_vl_engine(args):
    """Build TensorRT engine for Qwen3-VL visual encoder (修正版)"""
    import transformers

    # Load full multimodal model (Qwen3-VL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.float16 if args.fp16 else torch.float32,
        device_map="cpu",
        trust_remote_code=True,
        attn_implementation="eager"  # 保证不依赖 flash-attn 的特殊张量行为（可改）
    )
    model.eval()

    hf_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    qwen3_vl_dim = hf_config.vision_config.in_channels * hf_config.vision_config.patch_size * hf_config.vision_config.patch_size * hf_config.vision_config.temporal_patch_size
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    # Prepare dummy messages & vision inputs（复用你的 process_vision_info）
    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            },
            {"type": "text", "text": "Describe this picture?"}
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    for i in range(len(image_inputs)):
        image_inputs[i] = image_inputs[i].resize((image_inputs[i].size[0] // 2, image_inputs[i].size[1] // 2))

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    # pixel values -> float16 用于 fp16 导出
    image = inputs['pixel_values'].to(torch.float16 if args.fp16 else torch.float32)
    image_grid_thw = inputs.get('image_grid_thw')  # (n_images, 3)
    if image_grid_thw is None:
        raise RuntimeError("processor 未返回 image_grid_thw，无法计算 rotary pos emb")

    # attention mask 计算（保持你原有逻辑）
    cu_seqlens = torch.repeat_interleave(
        image_grid_thw[:, 1] * image_grid_thw[:, 2],
        image_grid_thw[:, 0]
    ).cumsum(dim=0, dtype=torch.int32)
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
    seq_length = image.shape[0]
    attention_mask = torch.full(
        [1, seq_length, seq_length],
        torch.finfo(image.dtype).min,
        device=image.device,
        dtype=image.dtype
    )
    for i in range(1, len(cu_seqlens)):
        attention_mask[..., cu_seqlens[i - 1]:cu_seqlens[i],
                       cu_seqlens[i - 1]:cu_seqlens[i]] = 0

    pos_embeds = fast_pos_embed_interpolate(image_grid_thw, 
                                            int(hf_config.vision_config.num_position_embeddings**0.5), 
                                            model.visual.pos_embed, 
                                            hf_config.vision_config.spatial_merge_size)
    
    # Qwen3VLVisionModel 需要 grid_thw 参数，不需要单独计算 rotary_pos_emb
    # grid_thw 的形状是 (n_images, 3)，其中 3 代表 [temporal, height, width]
    rotary_pos_emb = compute_rotary_pos_emb(image_grid_thw, hf_config,
                                            Qwen3VLVisionRotaryEmbedding)
    
    # --- 构造 wrapper，调用 Qwen3VL 视觉模型的 forward ---
    class Qwen3VLVisionAttentionOpt(Qwen3VLVisionAttention):

        def __init__(self, config: Qwen3VLVisionConfig):
            # Fallback for compatibility with older transformers versions (for certain nvbugs/tests)
            if transformers.__version__ >= '4.53.0':
                super().__init__(config)
                self.head_dim = config.hidden_size // config.num_heads
            else:
                num_heads = config.num_heads
                dim = config.embed_dim
                super().__init__(dim, num_heads)
                self.head_dim = dim // num_heads

        def forward(self,
                    hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor,
                    rotary_pos_emb: torch.Tensor = None) -> torch.Tensor:
            seq_length = hidden_states.shape[0]
            q, k, v = self.qkv(hidden_states).reshape(seq_length, 3,
                                                      self.num_heads,
                                                      -1).permute(1, 0, 2,
                                                                  3).unbind(0)

            # Copied from transformers.models.llama.modeling_qwen2_vl in v4.48
            def rotate_half(x):
                x1 = x[..., :x.shape[-1] // 2]
                x2 = x[..., x.shape[-1] // 2:]
                return torch.cat((-x2, x1), dim=-1)

            def apply_rotary_pos_emb_vision(
                    tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
                orig_dtype = tensor.dtype
                tensor = tensor.float()
                cos = freqs.cos()
                sin = freqs.sin()
                cos = cos.unsqueeze(1).repeat(1, 1, 2).unsqueeze(0).float()
                sin = sin.unsqueeze(1).repeat(1, 1, 2).unsqueeze(0).float()
                output = (tensor * cos) + (rotate_half(tensor) * sin)
                output = output.to(orig_dtype)
                return output

            q = apply_rotary_pos_emb_vision(q.unsqueeze(0),
                                            rotary_pos_emb).squeeze(0)
            k = apply_rotary_pos_emb_vision(k.unsqueeze(0),
                                            rotary_pos_emb).squeeze(0)
            q = q.transpose(0, 1)
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)
            attn_weights = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(
                self.head_dim)
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights,
                                                 dim=-1,
                                                 dtype=torch.float32).to(
                                                     q.dtype)
            attn_output = torch.matmul(attn_weights, v)
            attn_output = attn_output.transpose(0, 1)
            attn_output = attn_output.reshape(seq_length, -1)
            attn_output = self.proj(attn_output)
            return attn_output

    class Qwen3VLVisionBlockOpt(Qwen3VLVisionBlock):

        def __init__(self, config, attn_implementation: str = "eager") -> None:
            super().__init__(config)
            self.attn = Qwen3VLVisionAttentionOpt(config)

        def forward(self, hidden_states, attention_mask,
                    rotary_pos_emb) -> torch.Tensor:
            hidden_states = hidden_states + self.attn(
                self.norm1(hidden_states),
                attention_mask=attention_mask,
                rotary_pos_emb=rotary_pos_emb)
            hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
            return hidden_states

    class Qwen3VLVisionModelOpt(
            Qwen3VLVisionModel):

        def __init__(self, config) -> None:
            super().__init__(config)
            self.blocks = nn.ModuleList([
                Qwen3VLVisionBlockOpt(config, config._attn_implementation)
                for _ in range(config.depth)
            ])

        def forward(self, hidden_states: torch.Tensor,
                    pos_embeds: torch.Tensor,
                    rotary_pos_emb: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
            hidden_states = self.patch_embed(hidden_states)
            print(f"pos_embeds shape: {pos_embeds.shape}")
            print(f"hidden_states shape: {hidden_states.shape}")
            hidden_states = hidden_states + pos_embeds
            deepstack_feature_lists = []
            for layer_num, blk in enumerate(self.blocks):
                hidden_states = blk(hidden_states,
                                    attention_mask=attention_mask,
                                    rotary_pos_emb=rotary_pos_emb)
                if layer_num in self.deepstack_visual_indexes:
                    deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                        hidden_states
                    )
                    deepstack_feature_lists.append(deepstack_feature)
            res = self.merger(hidden_states)
            deepstack_feature_lists = torch.stack(deepstack_feature_lists)
            return res, deepstack_feature_lists

    class VisionEncoderWrapper(torch.nn.Module):

        def __init__(self, model):
            super().__init__()
            self.visual = Qwen3VLVisionModelOpt._from_config(
                model.config.vision_config,
                dtype=torch.float32,
            )
            self.visual.load_state_dict(model.visual.state_dict())

        def forward(self, images, pos_embeds, rotary_pos_emb, attention_mask):
            img_features, deepstack_feature_lists = self.visual(images, pos_embeds, rotary_pos_emb, attention_mask)
            return img_features, deepstack_feature_lists

    wrapper = VisionEncoderWrapper(model)
    dynamic_axes = {
        'input': {
            0: 'hw'
        },
        'pos_embeds': {
            0: 'hw'
        },
        'rotary_pos_emb': {
            0: 'hw'
        },
        'attention_mask': {
            1: 'hw',
            2: 'hw'
        }
    }
    
    export_onnx(wrapper, (image, pos_embeds, rotary_pos_emb, attention_mask),
                f'{args.output_dir}/onnx',
                input_names=['input', 'pos_embeds', 'rotary_pos_emb', 'attention_mask'],
                output_names=['encoder_output', 'deepstack_feature_lists'],
                dynamic_axes=dynamic_axes)
    rotary_pos_emb_dim = hf_config.vision_config.hidden_size // hf_config.vision_config.num_heads // 2
    vision_hidden_dim = hf_config.vision_config.hidden_size

    print(f"rotary_pos_emb_dim: {rotary_pos_emb_dim}")
    build_trt_engine(args.model_type, [],
                     f'{args.output_dir}/onnx',
                     args.output_dir,
                     args.max_batch_size,
                     model_params={
                         'qwen3_vl_dim': qwen3_vl_dim,
                         'vision_hidden_dim': vision_hidden_dim,
                         'rotary_pos_emb_dim': rotary_pos_emb_dim,
                         'min_hw_dims': args.min_hw_dims,
                         'max_hw_dims': args.max_hw_dims
                     })
    
    print(f"✓ Qwen3-VL vision engine built successfully at {args.output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build Qwen3-VL vision encoder TRT engine (fixed)')
    parser.add_argument('--model_type', type=str, 
                        default="qwen3_vl",
                        )
    parser.add_argument('--model_path', type=str, 
                        default="/code/tensorrt_llm/models/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203",
                        help='Path to Qwen3-VL model')
    parser.add_argument('--output_dir', type=str, 
                        default="/code/tensorrt_llm/models/trt_engines/vision",
                        help='Output directory for TRT engine')
    parser.add_argument('--max_batch_size', type=int, default=4,
                        help='Maximum batch size')
    parser.add_argument('--max_hw_dims', type=int, default=5184,
                        help='Maximum multiply of h and w after patching')
    parser.add_argument('--min_hw_dims', type=int, default=128,
                        help='Minimum multiply of h and w after patching')
    parser.add_argument('--fp16', 
                        default=True,
                        # action='store_true', 
                        help='Export ONNX as fp16')
    args = parser.parse_args()
    args.device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    build_qwen3_vl_engine(args)