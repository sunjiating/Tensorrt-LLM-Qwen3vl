from typing import Optional, TypedDict
from functools import partial, wraps
import warnings
from collections import OrderedDict, UserDict, defaultdict
from transformers import is_torch_available
from dataclasses import dataclass, fields, is_dataclass

from transformers.utils.import_utils import is_mlx_available, is_torch_available, is_torch_fx_proxy, requires

from transformers.configuration_utils import PretrainedConfig

_is_torch_available = False
if is_torch_available():
    # required for @can_return_tuple decorator to work with torchdynamo
    import torch

    from transformers.model_debugging_utils import model_addition_debugger_context

    _is_torch_available = True


from transformers.utils import logging


logger = logging.get_logger(__name__)

_CAN_RECORD_REGISTRY = {}

@dataclass
@requires(backends=("torch",))
class OutputRecorder:
    """
    Configuration for recording outputs from a model via hooks.

    Attributes:
        target_class (Type): The class (e.g., nn.Module) to which the hook will be attached.
        index (Optional[int]): If the output is a tuple/list, optionally record only at a specific index.
        layer_name (Optional[str]): Name of the submodule to target (if needed), e.g., "transformer.layer.3.attn".
        class_name (Optional[str]): Name of the class to which the hook will be attached. Could be the suffix of class name in some cases.
    """

    target_class: "type[torch.nn.Module]"
    index: int = 0
    layer_name: str | None = None
    class_name: str | None = None

def check_model_inputs(tie_last_hidden_states=True):
    """
    Decorator to intercept specific layer outputs without using hooks.
    Compatible with torch.compile (Dynamo tracing).

    Args:
        tie_last_hidden_states (`bool`, *optional*, defaults to `True`):
            Whether to overwrite `out.hidden_states[-1]` with the `out.last_hidden_state`.
            This is true for all language models and should be toggled off only if
            `out.hidden_states[-1]` has to be the hidden state before last layer norm, which
            is needed for some vision models (e.g. CLIP, SigLIP)
    """

    def wrapped_fn(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            use_cache_arg_index = None
            if "use_cache" in func.__code__.co_varnames:
                use_cache_arg_index = func.__code__.co_varnames.index("use_cache") - 1  # -1 for self

            if (
                use_cache_arg_index is not None
                and len(args) > use_cache_arg_index
                and args[use_cache_arg_index] is not None
            ):
                use_cache = args[use_cache_arg_index]
            elif kwargs.get("use_cache") is not None:
                use_cache = kwargs["use_cache"]
            else:
                use_cache = getattr(self.config, "use_cache", None)

            if use_cache is not None:
                if getattr(self, "gradient_checkpointing", False) and self.training and use_cache:
                    logger.warning_once(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
                    )
                    use_cache = False

                if use_cache_arg_index is not None and len(args) > use_cache_arg_index:
                    args = list(args)
                    args[use_cache_arg_index] = use_cache
                    args = tuple(args)
                else:
                    kwargs["use_cache"] = use_cache

            return_dict = kwargs.pop("return_dict", None)
            if return_dict is None:
                return_dict = getattr(self.config, "return_dict", True)

            all_args = kwargs.copy()
            if "kwargs" in all_args:
                for k, v in all_args["kwargs"].items():
                    all_args[k] = v

            # _can_record_outputs is None by default
            capture_flags = _CAN_RECORD_REGISTRY.get(str(self.__class__)) or {}  # there is a weak ref for executorch
            recordable_keys = {
                f"output_{k}": all_args.get(
                    f"output_{k}",
                    getattr(
                        self.config,
                        f"output_{k}",
                        all_args.get("output_attentions", getattr(self.config, "output_attentions", False)),
                    ),
                )
                for k in capture_flags
            }

            # We let cross attentions to be saved separately because some models add `cross-attn` layer
            # when certain condtions are met. Let's output cross attention if attentions are requested (for BC)
            if "output_attentions" in recordable_keys:
                recordable_keys["output_cross_attentions"] = recordable_keys["output_attentions"]

            collected_outputs = defaultdict(tuple)
            monkey_patched_layers = []

            # Check attention implementation is properly set for capturing attention outputs
            if recordable_keys.get("output_attentions", False):
                supported_attn = ["eager", "eager_paged", "flex_attention"]
                config_attn = getattr(self.config, "_attn_implementation", None)
                sub_configs = [getattr(self.config, key, None) for key in self.config.sub_configs]
                sub_configs_attn = [
                    getattr(config, "_attn_implementation", None) for config in sub_configs if config is not None
                ]
                if config_attn not in supported_attn or any(attn not in supported_attn for attn in sub_configs_attn):
                    warnings.warn(
                        f"`output_attentions=True` is not supported with `attn_implementation` other than {supported_attn}. "
                        "Please use `model.set_attn_implementation('eager')` to enable capturing attention outputs.",
                        UserWarning,
                    )

            def make_capture_wrapper(module, orig_forward, key, index):
                @wraps(orig_forward)
                def wrapped_forward(*args, **kwargs):
                    if key == "hidden_states" and len(collected_outputs[key]) == 0:
                        collected_outputs[key] += (args[0],)
                    if kwargs.get("debug_io", False):
                        with model_addition_debugger_context(
                            module, kwargs.get("debug_io_dir", "~/model_debug"), kwargs.get("prune_layers")
                        ):
                            output = orig_forward(*args, **kwargs)
                    else:
                        output = orig_forward(*args, **kwargs)
                    if not isinstance(output, tuple):
                        collected_outputs[key] += (output,)
                    elif output[index] is not None:
                        if key not in collected_outputs:
                            collected_outputs[key] = (output[index],)
                        else:
                            collected_outputs[key] += (output[index],)
                    return output

                return wrapped_forward

            if any(recordable_keys.values()):
                capture_tasks = []
                for key, layer_specs in capture_flags.items():
                    if not recordable_keys.get(f"output_{key}", False):
                        continue
                    if not isinstance(layer_specs, list):
                        layer_specs = [layer_specs]
                    for specs in layer_specs:
                        if not isinstance(specs, OutputRecorder):
                            index = 0 if "hidden_states" in key else 1
                            class_name = None if not isinstance(specs, str) else specs
                            target_class = specs if not isinstance(specs, str) else None
                            specs = OutputRecorder(target_class=target_class, index=index, class_name=class_name)
                        capture_tasks.append((key, specs))

                for name, module in self.named_modules():
                    for key, specs in capture_tasks:
                        # The second check is for multimodals where only backbone layer suffix is available
                        if (specs.target_class is not None and isinstance(module, specs.target_class)) or (
                            specs.class_name is not None and name.endswith(specs.class_name)
                        ):
                            if specs.layer_name is not None and specs.layer_name not in name:
                                continue
                            # Monkey patch forward
                            original_forward = module.forward
                            module.forward = make_capture_wrapper(module, original_forward, key, specs.index)
                            monkey_patched_layers.append((module, original_forward))

            try:
                outputs = func(self, *args, **kwargs)
            except TypeError as original_exception:
                # If we get a TypeError, it's possible that the model is not receiving the recordable kwargs correctly.
                # Get a TypeError even after removing the recordable kwargs -> re-raise the original exception
                # Otherwise -> we're probably missing `**kwargs` in the decorated function
                kwargs_without_recordable = {k: v for k, v in kwargs.items() if k not in recordable_keys}
                try:
                    outputs = func(self, *args, **kwargs_without_recordable)
                except TypeError:
                    raise original_exception
                raise TypeError(
                    "Missing `**kwargs` in the signature of the `@check_model_inputs`-decorated function "
                    f"({func.__qualname__})"
                )

            # Restore original forward methods
            for module, original_forward in monkey_patched_layers:
                module.forward = original_forward

            # Inject collected outputs into model output
            for key in collected_outputs:
                if key == "hidden_states":
                    if not tie_last_hidden_states:
                        pass
                    elif hasattr(outputs, "vision_hidden_states"):
                        collected_outputs[key] = collected_outputs[key][:-1]
                        collected_outputs[key] += (outputs.vision_hidden_states,)
                    elif hasattr(outputs, "last_hidden_state"):
                        collected_outputs[key] = collected_outputs[key][:-1]
                        collected_outputs[key] += (outputs.last_hidden_state,)

                    outputs[key] = collected_outputs[key]
                elif key == "attentions":
                    if isinstance(capture_flags[key], list) and len(capture_flags[key]) == 2:
                        outputs[key] = collected_outputs[key][0::2]
                        outputs["cross_" + key] = collected_outputs[key][1::2]
                    else:
                        outputs[key] = collected_outputs[key]
                else:
                    outputs[key] = collected_outputs[key]
            if return_dict is False:
                outputs = outputs.to_tuple()
            return outputs

        return wrapper

    return wrapped_fn


def standardize_rope_params(config, rope_theta: float | dict[str, float] | None = None):
    """
    Helper to standardize the config's rope params field by ensuring the params are defined for each
    later type. For old model the fn will duplicate a single rope param in each layer type (backward compatibility)
    """
    rope_parameters = getattr(config, "rope_parameters", None)
    layer_types = getattr(config, "layer_types", None)
    if rope_theta is None:
        rope_theta = getattr(config, "rope_theta", None)

    # Case 1: one RoPE theat = one RoPE param per model without nesting
    if not isinstance(rope_theta, dict):
        if rope_parameters is None:
            rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}
        else:
            # BC: if there is a 'type' field, copy it it to 'rope_type'.
            rope_type = rope_parameters.get("rope_type", rope_parameters.get("type", "default"))
            rope_theta = rope_parameters.get("rope_theta") or rope_theta
            rope_parameters.update({"rope_theta": rope_theta, "rope_type": rope_type})
        config.rope_parameters = rope_parameters

    # Case 2: different RoPE for each layer as nested dict
    else:
        rope_parameters_per_layer_type = {}
        for layer_type in layer_types:
            if rope_parameters is None:
                rope_parameters_per_layer_type[layer_type] = {
                    "rope_type": "default",
                    "rope_theta": rope_theta[layer_type],
                }
            else:
                is_field_in_new_format = any(layer_type in rope_parameters for layer_type in layer_types)
                if not is_field_in_new_format:
                    curr_rope_type = rope_parameters.get("rope_type", rope_parameters.get("type"))
                    rope_parameters_per_layer_type[layer_type] = {
                        **rope_parameters,
                        "rope_type": curr_rope_type,
                        "rope_theta": rope_theta[layer_type],
                    }
                else:
                    curr_rope_type = rope_parameters[layer_type].get(
                        "rope_type", rope_parameters[layer_type].get("type")
                    )
                    rope_parameters_per_layer_type[layer_type] = {
                        **rope_parameters[layer_type],
                        "rope_type": curr_rope_type,
                        "rope_theta": rope_theta[layer_type],
                    }
            config.rope_parameters = rope_parameters_per_layer_type

class RopeParameters(TypedDict):
    """
    Args:
        rope_theta (`float`):
            The base period of the RoPE embeddings.
        rope_type (`str`, *optional*, defaults to "default"):
            The sub-variant of RoPE to use. Can be one of ['default', 'linear', 'dynamic', 'yarn', 'longrope',
            'llama3'], with 'default' being the original RoPE implementation.
        factor (`float`, *optional*):
            Used with all rope types except 'default'. The scaling factor to apply to the RoPE embeddings. In
            most scaling types, a `factor` of x will enable the model to handle sequences of length x *
            original maximum pre-trained length.
        original_max_position_embeddings (`int`, *optional*):
            Used with 'dynamic', 'longrope' and 'llama3'. The original max position embeddings used during
            pretraining.
        attention_factor (`float`, *optional*):
            Used with 'yarn' and 'longrope'. The scaling factor to be applied on the attention
            computation. If unspecified, it defaults to value recommended by the implementation, using the
            `factor` field to infer the suggested value.
        beta_fast (`float`, *optional*):
            Only used with 'yarn'. Parameter to set the boundary for extrapolation (only) in the linear
            ramp function. If unspecified, it defaults to 32.
        beta_slow (`float`, *optional*):
            Only used with 'yarn'. Parameter to set the boundary for interpolation (only) in the linear
            ramp function. If unspecified, it defaults to 1.
        short_factor (`list[float]`, *optional*):
            Only used with 'longrope'. The scaling factor to be applied to short contexts (<
            `original_max_position_embeddings`). Must be a list of numbers with the same length as the hidden
            size divided by the number of attention heads divided by 2
        long_factor (`list[float]`, *optional*):
            Only used with 'longrope'. The scaling factor to be applied to long contexts (<
            `original_max_position_embeddings`). Must be a list of numbers with the same length as the hidden
            size divided by the number of attention heads divided by 2
        low_freq_factor (`float`, *optional*):
            Only used with 'llama3'. Scaling factor applied to low frequency components of the RoPE
        high_freq_factor (`float`, *optional*):
            Only used with 'llama3'. Scaling factor applied to high frequency components of the RoPE
    """

    rope_theta: float
    rope_type: Optional[str]
    factor: Optional[float]
    original_max_position_embeddings: Optional[int]
    attention_factor: Optional[float]
    beta_fast: Optional[float]
    beta_slow: Optional[float]
    short_factor: Optional[list[float]]
    long_factor: Optional[list[float]]
    low_freq_factor: Optional[float]
    high_freq_factor: Optional[float]

def _check_received_keys(
    rope_type: str,
    received_keys: set,
    required_keys: set,
    optional_keys: Optional[set] = None,
    ignore_keys: Optional[set] = None,
):
    """Compare the received keys in `config.rope_parameters` against the expected and optional keys"""
    # BC: "rope_type" was originally "type" -- let's check for "rope_type" when "type" is present
    if "type" in received_keys:
        received_keys -= {"type"}
        required_keys.add("rope_type")

    # Some models need to store model-specific keys, and we don't want to throw warning at them
    if ignore_keys is not None:
        received_keys -= ignore_keys

    missing_keys = required_keys - received_keys
    if missing_keys:
        raise KeyError(f"Missing required keys in `rope_parameters` for 'rope_type'='{rope_type}': {missing_keys}")

    if optional_keys is not None:
        unused_keys = received_keys - required_keys - optional_keys
    else:
        unused_keys = received_keys - required_keys
    if unused_keys:
        logger.warning(f"Unrecognized keys in `rope_parameters` for 'rope_type'='{rope_type}': {unused_keys}")

def _validate_default_rope_parameters(
    rope_parameters: dict, config: Optional[PretrainedConfig] = None, ignore_keys: Optional[set] = None
):
    required_keys = {"rope_type", "rope_theta"}
    received_keys = set(rope_parameters.keys())
    rope_type = rope_parameters["rope_type"]
    _check_received_keys(rope_type, received_keys, required_keys, ignore_keys=ignore_keys)


def _validate_linear_scaling_rope_parameters(
    rope_parameters: dict, config: Optional[PretrainedConfig] = None, ignore_keys: Optional[set] = None
):
    required_keys = {"rope_type", "factor", "rope_theta"}
    received_keys = set(rope_parameters.keys())
    rope_type = rope_parameters["rope_type"]
    _check_received_keys(rope_type, received_keys, required_keys, ignore_keys=ignore_keys)

    factor = rope_parameters["factor"]
    if factor is None or not isinstance(factor, float) or factor < 1.0:
        logger.warning(f"`rope_parameters`'s factor field must be a float >= 1, got {factor}")


def _validate_dynamic_scaling_rope_parameters(
    rope_parameters: dict, config: Optional[PretrainedConfig] = None, ignore_keys: Optional[set] = None
):
    # TODO (joao): update logic for the inclusion of `original_max_position_embeddings`
    optional_keys = {"original_max_position_embeddings"}
    required_keys = {"rope_type", "factor"}
    received_keys = set(rope_parameters.keys())
    rope_type = rope_parameters["rope_type"]
    _check_received_keys(rope_type, received_keys, required_keys, optional_keys, ignore_keys=ignore_keys)

    factor = rope_parameters["factor"]
    if factor is None or not isinstance(factor, float) or factor < 1.0:
        logger.warning(f"`rope_parameters`'s factor field must be a float >= 1, got {factor}")


def _validate_yarn_parameters(
    rope_parameters: dict, config: Optional[PretrainedConfig] = None, ignore_keys: Optional[set] = None
):
    required_keys = {"rope_type", "factor", "rope_theta"}
    optional_keys = {
        "attention_factor",
        "beta_fast",
        "beta_slow",
        "original_max_position_embeddings",
        "mscale",
        "mscale_all_dim",
    }
    received_keys = set(rope_parameters.keys())
    rope_type = rope_parameters["rope_type"]
    _check_received_keys(rope_type, received_keys, required_keys, optional_keys, ignore_keys=ignore_keys)

    factor = rope_parameters["factor"]
    if factor is None or not isinstance(factor, float) or factor < 1.0:
        logger.warning(f"`rope_parameters`'s factor field must be a float >= 1, got {factor}")

    attention_factor = rope_parameters.get("attention_factor")
    if attention_factor is not None and (not isinstance(attention_factor, float) or attention_factor < 0):
        logger.warning(
            f"`rope_parameters`'s attention_factor field must be a float greater than 0, got {attention_factor}"
        )
    beta_fast = rope_parameters.get("beta_fast")
    if beta_fast is not None and not isinstance(beta_fast, float):
        logger.warning(f"`rope_parameters`'s beta_fast field must be a float, got {beta_fast}")
    beta_slow = rope_parameters.get("beta_slow")
    if beta_slow is not None and not isinstance(beta_slow, float):
        logger.warning(f"`rope_parameters`'s beta_slow field must be a float, got {beta_slow}")

    if (beta_fast or 32) < (beta_slow or 1):
        logger.warning(
            f"`rope_parameters`'s beta_fast field must be greater than beta_slow, got beta_fast={beta_fast} "
            f"(defaults to 32 if None) and beta_slow={beta_slow} (defaults to 1 if None)"
        )

    # Models should set `config.rope_parameters["original_max_position_embeddings"]` to their original (pre-yarn) context
    # length, with `config.max_position_embeddings` corresponding to their post-yarn context length.
    # However, for BC purposes, we allow the former to be unset.
    original_max_position_embeddings = config.rope_parameters.get("original_max_position_embeddings")
    if original_max_position_embeddings is not None:
        # Double-check: `factor` should be the ratio between the pre-yarn and post-yarn context lengths.
        implicit_factor = config.max_position_embeddings / original_max_position_embeddings
        if implicit_factor != factor:
            logger.warning_once(
                f"The explicitly set RoPE scaling factor (config.rope_parameters['factor'] = {factor}) does not match "
                "the ratio implicitly set by other parameters (implicit factor = "
                "post-yarn context length / pre-yarn context length = "
                "config.max_position_embeddings / config.rope_parameters['original_max_position_embeddings'] = "
                f"{implicit_factor}). Using the explicit factor ({factor}) in YaRN. This may cause unexpected "
                "behaviour in model usage, please correct the 'max_position_embeddings' fields in the model config."
            )
    # No `config.rope_parameters["original_max_position_embeddings"]`. Is `config.max_position_embeddings` the
    # pre-yarn or the post-yarn context length?
    # BC: we assume it is the pre-yarn context length.
    else:
        logger.warning_once(
            "config.rope_parameters['original_max_position_embeddings'], the pre-yarn context length, is unset. We will "
            "**assume** config.max_position_embeddings holds the pre-yarn context length. Some use cases may expect "
            "config.max_position_embeddings to hold the post-yarn context length (pre-yarn context length * "
            "factor) -- we recommend updating both fields for optimal downstream model usage."
        )


def _validate_longrope_parameters(rope_parameters: dict, config: PretrainedConfig, ignore_keys: Optional[set] = None):
    required_keys = {"rope_type", "short_factor", "long_factor", "rope_theta"}
    # TODO (joao): update logic for the inclusion of `original_max_position_embeddings`
    optional_keys = {"attention_factor", "factor", "original_max_position_embeddings"}
    received_keys = set(rope_parameters.keys())
    rope_type = rope_parameters["rope_type"]
    _check_received_keys(rope_type, received_keys, required_keys, optional_keys, ignore_keys=ignore_keys)

    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    dim = int(head_dim * partial_rotary_factor)

    short_factor = rope_parameters.get("short_factor")
    if not isinstance(short_factor, list) and all(isinstance(x, (int, float)) for x in short_factor):
        logger.warning(f"`rope_parameters`'s short_factor field must be a list of numbers, got {short_factor}")
    if len(short_factor) != dim // 2:
        logger.warning(f"`rope_parameters`'s short_factor field must have length {dim // 2}, got {len(short_factor)}")

    long_factor = rope_parameters.get("long_factor")
    if not isinstance(long_factor, list) and all(isinstance(x, (int, float)) for x in long_factor):
        logger.warning(f"`rope_parameters`'s long_factor field must be a list of numbers, got {long_factor}")
    if len(long_factor) != dim // 2:
        logger.warning(f"`rope_parameters`'s long_factor field must have length {dim // 2}, got {len(long_factor)}")

    # Handle Phi3 divergence: prefer the use of `attention_factor` and/or `factor` over
    # `original_max_position_embeddings` to compute internal variables. The latter lives outside `rope_parameters` and is
    # unique to longrope (= undesirable)
    if hasattr(config, "original_max_position_embeddings"):
        logger.warning_once(
            "This model has set a `original_max_position_embeddings` field, to be used together with "
            "`max_position_embeddings` to determine a scaling factor. Please set the `factor` field of `rope_parameters`"
            "with this ratio instead -- we recommend the use of this field over `original_max_position_embeddings`, "
            "as it is compatible with most model architectures."
        )
    else:
        factor = rope_parameters.get("factor")
        if factor is None:
            logger.warning("Missing required keys in `rope_parameters`: 'factor'")
        elif not isinstance(factor, float) or factor < 1.0:
            logger.warning(f"`rope_parameters`'s factor field must be a float >= 1, got {factor}")

        attention_factor = rope_parameters.get("attention_factor")
        if attention_factor is not None:
            if not isinstance(attention_factor, float) or attention_factor < 0.0:
                logger.warning(
                    f"`rope_parameters`'s attention_factor field must be a float greater than 0, got {attention_factor}"
                )


def _validate_llama3_parameters(rope_parameters: dict, config: PretrainedConfig, ignore_keys: Optional[set] = None):
    required_keys = {
        "rope_type",
        "factor",
        "original_max_position_embeddings",
        "low_freq_factor",
        "high_freq_factor",
        "rope_theta",
    }
    rope_type = rope_parameters["rope_type"]
    received_keys = set(rope_parameters.keys())
    _check_received_keys(rope_type, received_keys, required_keys, ignore_keys=ignore_keys)

    factor = rope_parameters["factor"]
    if factor is None or not isinstance(factor, float) or factor < 1.0:
        logger.warning(f"`rope_parameters`'s factor field must be a float >= 1, got {factor}")

    low_freq_factor = rope_parameters["low_freq_factor"]
    high_freq_factor = rope_parameters["high_freq_factor"]
    if low_freq_factor is None or not isinstance(low_freq_factor, float):
        logger.warning(f"`rope_parameters`'s low_freq_factor field must be a float, got {low_freq_factor}")
    if high_freq_factor is None or not isinstance(high_freq_factor, float):
        logger.warning(f"`rope_parameters`'s high_freq_factor field must be a float, got {high_freq_factor}")
    if high_freq_factor <= low_freq_factor:
        logger.warning(
            "`rope_parameters`'s high_freq_factor field must be greater than low_freq_factor, got high_freq_factor="
            f"{high_freq_factor} and low_freq_factor={low_freq_factor}"
        )

    original_max_position_embeddings = rope_parameters["original_max_position_embeddings"]
    if original_max_position_embeddings is None or not isinstance(original_max_position_embeddings, int):
        logger.warning(
            "`rope_parameters`'s original_max_position_embeddings field must be an integer, got "
            f"{original_max_position_embeddings}"
        )
    if original_max_position_embeddings >= config.max_position_embeddings:
        logger.warning(
            "`rope_parameters`'s original_max_position_embeddings field must be less than max_position_embeddings, got "
            f"{original_max_position_embeddings} and max_position_embeddings={config.max_position_embeddings}"
        )

ROPE_VALIDATION_FUNCTIONS = {
    "default": _validate_default_rope_parameters,
    "linear": _validate_linear_scaling_rope_parameters,
    "dynamic": _validate_dynamic_scaling_rope_parameters,
    "yarn": _validate_yarn_parameters,
    "longrope": _validate_longrope_parameters,
    "llama3": _validate_llama3_parameters,
}

def rope_config_validation(config: PretrainedConfig, ignore_keys: Optional[set] = None):
    """
    Validate the RoPE config arguments, given a `PreTrainedConfig` object
    """
    rope_parameters_dict = getattr(config, "rope_parameters", None)  # not a default parameter in `PreTrainedConfig`
    if rope_parameters_dict is None:
        return

    if getattr(config, "layer_types", None) is not None and all(
        key in config.layer_types for key in rope_parameters_dict.keys()
    ):
        pass
    else:
        rope_parameters_dict = {"full_attention": rope_parameters_dict}

    for rope_parameters in rope_parameters_dict.values():
        rope_type = rope_parameters.get("rope_type", rope_parameters.get("type", "default"))
        validation_fn = ROPE_VALIDATION_FUNCTIONS.get(rope_type)

        rope_parameters["rope_type"] = rope_type
        # BC: "rope_theta" was originally saved in config
        rope_parameters["rope_theta"] = rope_parameters.get("rope_theta", getattr(config, "rope_theta", None))

        if validation_fn is not None:
            validation_fn(rope_parameters, config=config, ignore_keys=ignore_keys)
        else:
            logger.warning(
                f"Missing validation function mapping in `ROPE_VALIDATION_FUNCTIONS` for 'rope_type'='{rope_type}'"
            )