# TensorRT-LLM Qwen3-VL

基于 TensorRT-LLM 的 Qwen3-VL 多模态大语言模型部署实现，支持 TensorRT 后端、PyTorch 后端和 vLLM 后端。

## 项目简介

本项目提供了 Qwen3-VL 模型在 TensorRT-LLM 框架下的完整部署方案，包括：

- **TensorRT 后端**：高性能推理引擎，支持 FP16 精度
- **PyTorch 后端**：用于验证和对比测试
- **vLLM 后端**：支持高效推理服务

## 环境要求

- **操作系统**：Linux（推荐 Ubuntu 20.04+）
- **GPU**：NVIDIA GPU（支持 CUDA）
- **Docker**：支持 GPU 的 Docker 环境
- **Python**：3.8+（vLLM 需要 3.12）
- **依赖工具**：git, git-lfs

## 项目结构

```
TensorRT_LLM-Demo/
├── multimodal/                    # Qwen3-VL 部署脚本目录
│   ├── build_qwen3_vl_engine.py  # Visual Encoder 构建脚本
│   ├── convert_checkpoint.py     # LLM 权重抽取脚本
│   ├── zz_qwen3vl_trt_run.py     # TensorRT 后端运行脚本
│   ├── zz_qwen3vl_trt_benchmark.py  # TensorRT 后端性能测试脚本
│   ├── zz_qwen3vl_pytorch_run.py    # PyTorch 后端运行脚本
│   ├── zz_qwen3vl_pytorch_benchmark.py  # PyTorch 后端性能测试脚本
│   ├── zz_qwen3vl_vlm_run.py     # vLLM 后端运行脚本
│   └── zz_qwen3vl_vlm_benchmark.py  # vLLM 后端性能测试脚本
├── cpp/                          # C++ 相关修改文件
├── tensorrt_llm/                 # TensorRT-LLM 核心修改文件
└── README.md                     # 本文档
```

## 快速开始

### 1. 环境准备

#### 1.1 安装 Git LFS

TensorRT-LLM 使用 git-lfs 管理大文件，需要提前安装：

```bash
apt-get update && apt-get -y install git git-lfs
git lfs install
```

#### 1.2 克隆 TensorRT-LLM 仓库

```bash
git clone https://github.com/NVIDIA/TensorRT-LLM.git
cd TensorRT-LLM
git submodule update --init --recursive
git lfs pull
```

注意TensorRT-LLM使用版本为1.2.0rc4，若后续出现编译失败，可使用如下fork仓库
git clone https://github.com/sunjiating/TensorRT-LLM.git

### 2. Docker 环境构建

#### 2.1 构建 Docker 镜像

```bash
cd TensorRT-LLM

docker build --pull \
    --target devel \
    --file docker/Dockerfile.multi \
    --tag tensorrt_llm/devel:latest \
    .
```

#### 2.2 运行 Docker 容器

**方式一：使用 docker-compose（推荐）**

```bash
cd TensorRT_LLM-Demo
docker-compose up -d
```

**方式二：使用 docker run**

```bash
cd TensorRT-LLM
docker run --rm -it \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --gpus=all \
    --volume ${PWD}:/code/tensorrt_llm \
    --workdir /code/tensorrt_llm \
    tensorrt_llm/devel:latest
```

> **重要提示**：务必设置 `--ipc=host` 参数，否则可能出现共享内存相关问题。

### 3. 编译 TensorRT-LLM

进入容器后，在工作目录 `/code/tensorrt_llm` 执行：

```bash
# 构建 wheel 包
python3 ./scripts/build_wheel.py

# 安装 TensorRT-LLM
pip install -e .
```

#### 应用项目修改

将 `TensorRT_LLM-Demo` 目录下已修改的文件复制到 `TensorRT-LLM/` 目录进行覆盖：

- `cpp/`
- `multimodal/`
- `tensorrt_llm/`

执行:
```bash
cp -rf {cpp,tensorrt_llm,multimodal,models}/ TensorRT-LLM/

python3 ./scripts/build_wheel.py

pip install transformers==4.57.1

pip install --upgrade torchao

pip install qwen_vl_utils
```

此脚本为增量修改，即修改完c++源码或python代码后，仅执行python3 ./scripts/build_wheel.py即可
无需再执行pip install -e .


## 部署流程

### 方案一：TensorRT 后端部署

TensorRT 后端提供最佳推理性能，适合生产环境。

#### 步骤 1：构建 Visual Encoder 引擎

```bash
python3 multimodal/build_qwen3_vl_engine.py
```

#### 步骤 2：抽取 LLM 模型权重

```bash
python3 multimodal/convert_checkpoint.py
```

#### 步骤 3：构建 LLM 引擎

```bash
trtllm-build \
    --checkpoint_dir /code/tensorrt_llm/models/trt_models \
    --output_dir /code/tensorrt_llm/models/trt_engines/llm \
    --gemm_plugin=float16 \
    --gpt_attention_plugin=float16 \
    --max_batch_size=1 \
    --max_input_len=2048 \
    --max_seq_len=3072 \
    --max_multimodal_len=1296
```
然后在主机中将TensorRT_LLM-Demo目录下的visual_pos_embed_weights.pth文件复制到/TensorRT-LLM/models/trt_engines下。

#### 步骤 4：验证模型

```bash
python3 multimodal/zz_qwen3vl_trt_run.py
```

#### 步骤 5：性能测试

```bash
python3 multimodal/zz_qwen3vl_trt_benchmark.py
```

### 方案二：PyTorch 后端部署

PyTorch 后端用于验证和对比测试，代码已配置完成，可直接运行。

#### 步骤 1：验证模型

```bash
python3 multimodal/zz_qwen3vl_pytorch_run.py
```

#### 步骤 2：性能测试

```bash
python3 multimodal/zz_qwen3vl_pytorch_benchmark.py
```

### 方案三：vLLM 后端部署

vLLM 后端提供高效的推理服务能力。

#### 步骤 1：安装 uv 包管理器

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

source $HOME/.local/bin/env
```

#### 步骤 2：创建独立的 Python 环境

> **重要提示**：必须在独立环境中安装 vLLM，避免与现有 PyTorch 版本冲突。

```bash
# 创建新的虚拟环境（Python 3.12）
uv venv vllm --python 3.12 --seed

# 激活环境
source vllm/bin/activate

# 安装 vLLM
uv pip install vllm

uv pip install qwen_vl_utils
```

#### 步骤 3：验证模型

```bash
python3 multimodal/zz_qwen3vl_vlm_run.py
```

#### 步骤 4：性能测试

```bash
python3 multimodal/zz_qwen3vl_vlm_benchmark.py
```

## 重要注意事项

### vLLM 环境隔离

vLLM 必须安装在独立的 Python 环境中，避免与 TensorRT-LLM 的 PyTorch 版本产生冲突。不要在主 Python 环境中直接安装 vLLM。

## 常见问题

### Q1: Docker 容器启动失败

**解决方案**：
- 确保已安装 NVIDIA Container Toolkit
- 检查 `--gpus=all` 参数是否正确
- 确认 `--ipc=host` 参数已设置

### Q2: 模型转换失败

**解决方案**：

- 确认模型路径和权限正确
- 查看错误日志定位具体问题


### 执行python scripts/build_wheel.py出现缺少 pybind11 、 nanobind 等目录报错，那么就是手动下载

执行
rm -rf /code/tensorrt_llm/cpp/build



# 克隆 pybind11（因为 BUILD_DEEP_EP 和 BUILD_DEEP_GEMM 都是 ON）
cd /code/tensorrt_llm/3rdparty
git clone --depth 1 --branch v2.13.0 https://github.com/pybind/pybind11.git

# 克隆 nanobind（因为 BINDING_TYPE 是 nanobind）
git clone --recursive --depth 1 --branch v1.9.2 https://github.com/wjakob/nanobind.git

git clone --recursive https://github.com/rapidsai/ucxx.git

# 1. CUTLASS（当前缺失）
git clone --recursive --depth 1 https://github.com/NVIDIA/cutlass.git

git clone --recursive https://github.com/zeromq/cppzmq.git

git clone --recursive https://github.com/jarro2783/cxxopts.git

git clone --recursive https://github.com/ruoqianguo/DeepGEMM.git


git clone --recursive https://github.com/deepseek-ai/FlashMLA.git flash-mla

git clone --recursive https://github.com/nlohmann/json.git

git clone --recursive https://github.com/NVIDIA/NVTX.git

git clone --recursive https://github.com/mlc-ai/xgrammar.git


执行python scripts/build_wheel.py

## 许可证

请参考 TensorRT-LLM 项目的许可证要求。

## 参考资源

- [TensorRT-LLM 官方文档](https://nvidia.github.io/TensorRT-LLM/)
- [Qwen3-VL 模型文档](https://github.com/QwenLM/Qwen3-VL)
