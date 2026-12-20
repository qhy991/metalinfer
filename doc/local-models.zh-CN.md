# 在本机使用已有权重

MetalInfer 可以替换已加载的 MLX-LM 模型中的部分算子。模型结构、分词和生成仍由 MLX-LM 管理。以下命令在仓库根目录运行。

## 找到能用的模型

```bash
PYTHONPATH=python python3 -m metalinfer models /path/to/models ~/.cache/huggingface/hub
uv run --locked --extra mlx-lm --python 3.12 metalinfer doctor --backend mlx-lm
export MODEL=/path/to/checkpoint
uv run --locked --extra mlx-lm --python 3.12 metalinfer inspect "$MODEL"
```

把示例路径换成本地目录。第一条命令只读配置、索引和权重文件头，也能发现部分下载中可用的专家层。输出中的 `complete` 表示权重分片齐全。最后一条命令用 MLX-LM 严格检查单个文本模型，可以查看这些字段。

| 字段 | 如何判断 |
| --- | --- |
| `gdn_layers`、`swiglu_layers` | 可替换的层号，从 0 开始。 |
| `reason` | 未找到可用优化时的原因，包括设备、版本或模型结构不匹配。 |
| `pack_eligible` | 该配置能否额外准备无损 BF16 权重。 |
| `pack_min_nbytes`、`pack_max_nbytes` | 打包后额外常驻字节数的上下界。另需为原模型、缓存和临时张量留出内存。 |

当前推理视图使用 MLX 0.32.5 和 MLX-LM 0.32.2。Apple M5 Ultra（`applegpu_g17d`）按层选择算子。普通 Apple M4（`applegpu_g16g`）支持下方的 Qwen3-0.6B 无损打包。其他设备或版本保留原有模型调用。独立算子的支持范围见[英文指南](local-models.md)。

在 Mac mini M4 上加载 Qwen3-0.6B BF16 后，检查 `pack_eligible`。为真时，在请求循环外执行一次 `fast = optimize(model, pack=True)`，之后复用 `fast`。它会打包全部 28 层的门控和上投影，以及与输入嵌入共享的词表矩阵。[实测](../evidence/checkpoints.md#mac-mini-m4-text-generation)额外常驻 488.76 MiB。默认调用、`pack="shared"`、仅部分层符合要求或使用 M4 Pro、Max 时，均保留原模型。

## 接入现有生成代码

如果已经有 MLX-LM 的 `model` 和 `tokenizer`，可直接从 `model.eval()` 开始。

```python
import os
from pathlib import Path
from mlx_lm import generate, load
from metalinfer.mlx_lm import optimize, packed_nbytes

path = Path(os.environ["MODEL"]).resolve(strict=True)
model, tokenizer = load(str(path))
model.eval()
fast = optimize(model)
print(generate(fast, tokenizer, prompt="用两句话解释前缀缓存。", max_tokens=64))
```

只使用预先分好的文本 token 时，可以调用 `from metalinfer.mlx_lm import load_text_model` 和 `model = load_text_model(path)`。它只接受本地目录，跳过分词器，不运行权重目录里的 Python 代码。D3-Lite、MiniCPM-OCR-1.0 和 Qwen3-ASR 可按配置自动选择语言骨干。输入 ID 需要与各自的词表一致，图像、音频等前处理由调用方完成。

| 使用场景 | 推荐用法 |
| --- | --- |
| 首次尝试、短任务、内存紧张 | `fast = optimize(model)` 共享现有权重。 |
| 在同一模型上反复解码，需要完整词表分数 | `fast = optimize(model, pack=True)`。在请求循环外准备一次，用 `packed_nbytes(fast) / 2**20` 查看额外常驻 MiB。 |
| 冻结后的原权重常驻内存，想减少打包耗时 | `fast = optimize(model, pack="shared")`。在原模型或尚未打包的视图上调用。`metalinfer inspect` 中的 `pack_shared_nbytes` 给出额外编码字节数。 |
| 已有固定的系统提示词或文档 | 用 `PromptPrefix` 保存缓存，每个请求调用一次 `fork()`。 |
| 只需贪心选出的 ID | 使用[独立的输出投影](local-models.md#select-only-the-greedy-token)。它不返回概率。 |
| 需要可复现的 top-k、top-p 采样 | 给每个请求单独创建 [`make_sampler`](local-models.md#sample-one-request)，传给 MLX-LM 的生成接口。 |

无损打包保留原始 BF16 权重的全部位。它会额外分配内存，适用于冻结后的模型。训练、修改适配器或更新权重后，应从原模型重新创建优化视图和缓存。

在 M5 Ultra 上，`pack="shared"` 与 `pack=True` 支持同一批模型。每 128 个权重额外存储 193 字节，指数跨度过大的组直接读取原矩阵，省去扫描和复制。已打包的投影会保留原布局。要切换布局，请从原模型重新创建视图。[本机对照](../evidence/checkpoints.md#reuse-resident-weights)分别列出了准备时间、预热后的整段请求和每次重新打包的开销。

Clef Flash 4-bit 的分组线性注意力可以直接用 `optimize(model)`。原有 4 位投影权重保持不变，优化作用在投影之间的卷积、递推和门控上。这个配置不需要额外的 BF16 权重副本。单层 128 个输入时测到过回退，建议按自己的输入长度对照[完整请求结果](../evidence/checkpoints.md#clef-flash-4-bit)。

同一模型有多份权重时，给 `tools/bench_mlx_lm.py` 加上 `--weight-id` 可以把权重摘要写入结果文件名。用 `--case gdn_gates --prompt 1` 单测门控投影和解码，用 `--case gates_request --prompt 32 --tokens 32` 只切换这项融合并比较完整请求。默认视图保留单独的门控投影。

## 复现采样结果

每个请求创建一个新的采样器，传给 MLX-LM。省略 `top_k` 时，只按累计概率决定候选数。模型的生成配置如果还指定了 `top_k`，也应一并传入。

```python
from metalinfer.mlx_lm import make_sampler

sampler = make_sampler(seed=42, temperature=1.0, top_p=0.95)
answer = generate(fast, tokenizer, prompt="用两句话解释前缀缓存。",
                  sampler=sampler, max_tokens=64)
```

同一模型和输入下，比较前后两次运行时请保持种子、起始位置和采样参数一致。MetalInfer 使用 SplitMix64，和 MLX-LM 内置采样器的随机序列不同。`selection="full"` 会用完整排序做对照。没有 top-k 上限且词表大小不超过 262144 时，可用 `selection="radix"` 按字节稳定排序并行打分。BF16 和 FP16 需要两轮，FP32 需要四轮。两条路径都按词表 ID 从小到大处理同分，保留跨过概率阈值的那个词。与 MLX 的 Metal 排序一致，正零、负零和转换到 FP32 后仍是次正规数的分数视为同分。

在 `applegpu_g17d` 和 MLX 0.32.5 上，省略 `top_k` 时，单行 BF16、FP16 或 FP32 输入可按[成对实测](../evidence/receipts/nucleus-g17d.md)自动启用按字节排序。支持的词表大小为 130560、151936、201024、248100、248320。已验证的 `(top_p, temperature)` 组合为 `(0.95, 1.0)`、`(0.95, 0.6)`、`(0.9, 0.7)`。

`metalinfer inspect` 中的 `selection_uncapped_p095_bf16` 和 `selection_uncapped_p095_f32` 显示第一种配置的选择。词表大小相同的模型也会有不同的生成收益，可查看[逐模型对照](../evidence/checkpoints.md#uncapped-top-p-sampling)。

用 [采样复测命令](local-models.md#uncapped-top-p) 区分三种耗时。`nucleus` 只测预先算好的一行分数，`nucleus_request` 在同一个优化视图上只切换采样器，`nucleus_optimized` 比较包含算子优化的整段请求。命令均使用合成输入 ID，不记录提示词或生成内容。

## 只接入投影算子

如果已有自己的推理代码，可以直接传入 `[N, K]` 形状的 BF16 矩阵。输入宽度 K 须为 128 的倍数。下例中两种投影的 K 相同，`x` 是形状为 `[1, 1, K]` 的 BF16 向量。

```python
from metalinfer import LosslessBF16

ffn, logits = LosslessBF16.prepare_many([(gate, up), output_weight])
hidden = ffn(x)
scores = logits(x)
print((ffn.nbytes + logits.nbytes) / 2**20, "MiB")
```

`prepare_many` 保留输入顺序，直接读取两块投影权重。每批的排序号和临时描述符通常不超过 32 MiB。单个矩阵超出时会单独处理。该限制不包括输出缓冲区和连续化副本。每行独立计算，批量矩阵乘法的舍入顺序可能不同。

MLX 可以给构造函数或 `prepare_many` 传 `share_weights=True`，Rust 可以用 `SharedBf16::prepare_many`。两者都会保留原始权重，使用期间不能修改。此时 `nbytes` 只统计新增编码，不含原权重和非连续矩阵可能产生的副本。[Rust 实测](../evidence/receipts/native_shared.md)只统计准备阶段。

PyTorch MPS 用户可以在 `torch.inference_mode()` 下调用 `metalinfer.torch.LosslessBF16(gate, up)` 或 `metalinfer.torch.LosslessBF16(output_weight)`。这里无损指权重存储，浮点累加和 SiLU 的舍入仍可能与 PyTorch 有差异。Rust 用户若已有 Metal 张量，可以用 `metalinfer::PreparedBf16::prepare_many`。具体用法见[各后端示例](local-models.md#prepare-several-matrices)。

Rust 端重复使用固定缓冲区时，可以对编译后的算子调用 `Launch::bind`，再用 `ComputeBatch::encode_bound` 提交。绑定会借用原张量。若要更换缓冲区或调度尺寸，需要重新绑定。实测 [64 步 Gated DeltaNet 解码](../evidence/receipts/native_bindings.md) 的 CPU 编码时间缩短，GPU 执行和总体耗时差异未达到采用门槛。

## 复测共享专家

如果本地有完整的 Qwen4-35B-A3B-FP8 权重，把 `MODEL` 设为含索引文件的快照目录。下面的命令逐层读取 BF16 共享专家的三块矩阵，并校验激活和下投影的每个输出。

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_dense.py \
  --model "$MODEL" --component qwen4-shared \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

默认直接复用原始权重。加 `--pack` 可单独测量打包版本。每层的输入向量相互独立，计时不含路由和专家之间的加权合并。可查看 [MLX 分层数据](../evidence/checkpoints.md#dense-layer-sweeps) 和 [PyTorch MPS 误差与耗时](../evidence/checkpoints.md#pytorch-mps-projections)。MPS 的 `--sweep` 对前 8 层各用一个向量，未加此选项时重复使用同一层的权重。

## 复用共同上下文

```python
import mlx.core as mx
from mlx_lm.generate import generate_step
from metalinfer.mlx_lm import PromptPrefix

# 用示例 ID 演示分支。实际使用时，从完整分词结果的共同前缀处分开。
prefix = PromptPrefix(fast, mx.arange(2048))
chapter = prefix.extend(mx.arange(2048, 2080))
rows = list(generate_step(mx.array([2080]), fast,
                          prompt_cache=chapter.fork(), max_tokens=32))
print(prefix.length, chapter.length, chapter.nbytes)
```

每次调用只提交剩余的非空后缀。父前缀和子分支可以独立使用。要逐项对比结果，请保持相同的预填充分块边界。需要完整历史的处理器还需调用方提供前缀。只在允许共享相同上下文的请求之间复用缓存。

## 在自己的机器上复测

先运行 `./scripts/verify.sh`。确认没有其他 GPU 工作负载后，再选一个用例。

在 Mac mini M4 上复测 Qwen3-0.6B 的[中文整模请求](../evidence/checkpoints.md#mac-mini-m4-text-generation)时，用相同的模型目录和提示词运行下面的命令。计时包含分词、全新缓存、预填充、采样、同步和最终解码。模型加载和预先打包在计时外。这里直接编码原始文本，不套聊天模板，也不遇到 EOS 提前停止。

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case sampled_optimized --weight-id --tokens 32 \
  --prompt-text '请用简短的中文解释，为什么大语言模型在生成文本时要使用 KV 缓存？' \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

首 token 延迟从分词开始算到首次返回 ID。后续生成速度使用剩余 31 个 ID 和对应输出时间计算。改用 `--case sampled` 可以单独比较同一个模型上的两种采样实现。要测贪心生成，可用下面的合成输入。

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case packed_stock --prompt 32 --tokens 32 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

用 `generate` 比较默认优化视图和原版，`packed_stock` 比较已打包的视图和原版，`packed` 只比较是否打包。用 `packed_once` 把创建视图和打包也计入每次请求。这里的请求使用合成 ID，排除了磁盘加载、编译和分词。若工具报告 GPU 占用或计时波动，本轮结果会被丢弃。

用 `--case pack_prepare` 可以单独比较批量和逐个打包。这个测试会记录常驻字节数和两种准备方式的额外活跃内存峰值。MLX-LM 在生成过程中会清理空闲缓存，单次短请求的成本可能受前一次调用影响。判断是否适合自己的负载时，应同时看中位数和配对胜出次数。

用 `--case shared_prepare` 和 `--case shared_warm` 比较共享原权重与独立打包的准备时间和热请求延迟。用 `--case shared_once` 把共享打包计入一次请求，与原版 MLX-LM 比较。三种测试均从已加载的权重开始。

用 `--case sampled_optimized --prompt 128 --tokens 32` 测量完整采样请求。两边都使用 MetalInfer 的随机数和筛选规则，原版模型用全排序，优化视图用自动采样并在支持时启用无损权重。改为 `--prompt 2080 --prefix-length 2048` 可以复测固定前缀。此时优化组从快照分支，参考组重新处理全部输入。首次准备不计时。自己接入时，两边的 `base_pos` 都要用包含前缀的总长度。

M5 Ultra 搭配 MLX 0.32.5 时，单行 FP32 输入在词表大小为 130560、151936、201024、248100 或 248320，k 为 20、40、50 或 64，p 为 0.9、0.95 或 1 时可自动使用分块筛选和融合合并。`metalinfer inspect` 会列出 k 为 20 和 40、p 为 0.95 的选择。[分组测量](../evidence/receipts/topk-adaptive-g17d.md)只涵盖采样。用 `--case sampled --prompt 128 --tokens 32 --top-k 64 --top-p 0.95` 可以对照同一推理视图下的[完整请求耗时](../evidence/checkpoints.md#requests-with-seeded-sampling)。

如果使用的是 MFLUX 导出的 Qwen-Image 权重，可以扫描 `text_encoder` 子目录。即使没有 `config.json`，只要分片完整、索引元数据和实际张量布局匹配，就能按[文本编码器示例](local-models.md#measure-bf16-text-encoder-projections)单独复测。测试不需要图像主干，也不会生成图片。

对完整的 MiniCPM5‑15B‑A2.5B，先用单层测试确认内存足够。换成 `--all-layers` 会让 27 层的全部专家权重常驻。去掉 `--routed` 只测选中专家的投影。分片不全时可用[单分片示例](local-models.md#measure-minicpm5-experts)，这种模式使用合成路由分数。

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --layer 1 --routed --rows 1 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Qwen4 的 `mi.block_fp8_swiglu_down` 支持 `routing="shared", vectorized=True`，将同一专家的输入分组并一次解码四个 E4M3 权重。可用 `tools/bench_experts.py --compare-decode` 对照标量解码。加 `--routed --all-layers` 后，40 层全部专家常驻，两边都包含路由、共享分支和加权合并。[具体参数和内存要求](local-models.md#measure-qwen4-operators)。

Qwen4 线性注意力可以用 `tools/bench_hybrid.py` 复测。选择 `--case gdn_recurrence` 单测递推，`--case gdn` 包含卷积和输出门控，`--case gdn_project` 还包括输入和输出投影。加上 `--all-layers --rows 2048` 可对同一份合成输入顺序执行 30 层权重。

查看[本地权重的成对实测](../evidence/checkpoints.md)和[测量约定](measure.md)。表中负数表示耗时减少，† 表示未达到采用门槛。模型请求、单层算子和缓存构建的计时范围不同。
