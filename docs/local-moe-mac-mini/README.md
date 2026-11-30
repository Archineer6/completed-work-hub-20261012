# Mac mini（本机在线）硬件实测与本地 MoE 压榨方案

成文 / 实测日：2026-11-29（America/Los_Angeles）

> **文首说明（必读）**  
> **当前在线可测的是这台 Mac mini（Apple M2 · 8 GB 统一内存），不是公司 Windows「AI 主机」上的 RTX 3090。**  
> 若要对 3090 24GB 做 MoE / Qwen3-30B-A3B 选型，需把 AI 主机 worker 拉上线后再测。3090 侧对照材料（勿改）：Project Store `docs/gpu-3090-24gb-model-selection.md`。  
> 下文仍给出 **本机 Mac mini 完整 MoE 方案**。用户笔误「MOB」按 **Mixture-of-Experts（MoE）** 理解。

---

## 1. 实测硬件（Darwin，只读，未改系统）

| 项 | 实测值 | 命令 / 来源 |
| --- | --- | --- |
| 机型 | Mac mini · `Mac14,3` · 型号 `MMFJ3CH/A` | `system_profiler SPHardwareDataType` |
| 芯片 / CPU | **Apple M2** · `machdep.cpu.brand_string=Apple M2` | `sysctl -n machdep.cpu.brand_string` |
| 核数 | **8**（4 Performance + 4 Efficiency）；`hw.ncpu` / physical / logical 均为 8 | `sysctl` + Hardware Overview |
| 统一内存 | **8 GB**（`hw.memsize=8589934592`） | Apple Silicon 统一内存，无独立显存条 |
| GPU | **Apple M2 · 10-core GPU** · **Metal Support: Metal 4** · Built-In | `system_profiler SPDisplaysDataType` |
| 架构 / 系统 | `arm64` · macOS 26.5.2（Build 25F84） | `uname -m` / `sw_vers` |
| 测时内存压力 | 压缩器约占 **~3.2 GiB**；可回收约 **~1.3 GiB**；全机 free% ~33% | `vm_stat` / `memory_pressure` |
| 数据盘余量 | Data 卷约 **14 GiB 可用**（容量 228 GiB，已用约 93%） | `df -h`；用户称可清理，本文不深究、未删文件 |
| 本地运行时 | 未检出 `ollama` / `mlx` CLI（本机尚未装或未在 PATH） | `which` / Homebrew list |

**一句话摘要：** Mac mini M2 · 8 核（4P+4E）· **8 GB 统一内存** · 10 核 GPU · **Metal 4** · 盘余约 14 GiB · 内存已偏紧。

含义：Apple Silicon **没有独立 VRAM**；权重 + KV + 运行时都挤在 8 GB 统一内存里，还要给 macOS / 浏览器 / Cursor 留余量。MoE「激活参数小」**不减少**常驻权重占用——专家仍要进内存（除非走实验性专家换页，本文不推荐作主路径）。

---

## 2. MoE 选型（开源可下载权重）

规划假设：关重应用后留给模型约 **4.5–5.5 GiB** 峰值；上下文默认短；**并发 = 1**。1 GiB = 1024³。占用 = 权重大小 + 粗估 KV/缓冲，**非本机实测峰值**。

### 首选：OLMoE-1B-7B-0125-Instruct（Ai2）

| 字段 | 建议 |
| --- | --- |
| 总参 / 激活 | 约 **6.9B 总参 · ~1.3B 激活**（官方卡：OLMoE-1B-7B） |
| 推荐量化 | **MLX 4-bit**（Apple Silicon 优先）或 **GGUF `Q4_K_M`** |
| 权重体积 | MLX 4-bit 约 **3.9 GB**；官方 GGUF `Q4_K_M` = **4,213,512,192 B ≈ 3.92 GiB**（HF tree 字节，检索日同成文） |
| 大约占用 | 4K 上下文账面约 **5.0–5.5 GiB**（权重 + KV + 缓冲）；本机贴边，需关应用 |
| 上下文建议 | 模型原生上限约 **4K**；本机建议 **2048**，稳了再试 4096 |
| 运行时 | **优先 MLX**（`mlx-lm` / LM Studio-MLX）；其次 **Ollama / llama.cpp**（GGUF） |
| 下载 | [allenai/OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) · [GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF) · [mlx-community 4bit](https://huggingface.co/mlx-community/OLMoE-1B-7B-0125-Instruct-4bit) |
| 适合场景 | 本机唯一「正经 MoE 且 Q4 还能挤下」的档；英文/通用问答；**不是**规范长文主力 |

若 Q4 仍换页严重：退到同一仓库 **`Q3_K_M`（≈3.11 GiB）**，上下文 2048。

### 备选 1：JetMoE-8B（MyShell / MIT · Apache-2.0）

| 字段 | 建议 |
| --- | --- |
| 总参 / 激活 | 约 **8–8.5B 总参 · ~2.2B 激活** |
| 推荐量化 | GGUF **`Q3_K_M`**（约 3.9 GB 权重）或 **`Q4_K_M`**（约 4.8 GB，更贴边） |
| 大约占用 | Q3+4K 约 **~5.3 GiB**；Q4+4K 约 **~6.3 GiB**（公开估算）——**Q4 在 8 GB Mac 上风险高** |
| 上下文建议 | 原生约 **4K**；本机 **2048** |
| 运行时 | **llama.cpp / Ollama**（社区 GGUF）；MLX 官方支持弱于 OLMoE |
| 下载 | [jetmoe/jetmoe-8b](https://huggingface.co/jetmoe/jetmoe-8b) · 社区 GGUF 例：[jessica07/jetmoe-8b-GGUF](https://huggingface.co/jessica07/jetmoe-8b-GGUF) |
| 说明 | 更旧的学术向 MoE；中文与规范能力预期弱于现代 Qwen 系 |

### 备选 2：Qwen1.5-MoE-A2.7B（贴边实验档）

| 字段 | 建议 |
| --- | --- |
| 总参 / 激活 | **14.3B 总参 · 2.7B 激活** |
| 推荐量化 | 仅考虑 **IQ2_M（~5.8 GB）** 或 **IQ3_M（~6.9 GB）**；**`Q4_K_M`（~8.8–9.5 GB）装不下** |
| 大约占用 | IQ2 账面已接近整机 8 GB；再加 OS → **极易疯狂换页** |
| 上下文建议 | **1024–2048**；不要开长上下文 |
| 运行时 | **llama.cpp / Ollama** GGUF |
| 下载 | 例：[liodon-ai/Qwen1.5-MoE-A2.7B-imatrix-GGUF](https://huggingface.co/liodon-ai/Qwen1.5-MoE-A2.7B-imatrix-GGUF) |
| 说明 | 唯一能沾边的「Qwen 系 MoE」；质量/稳定远不如 3090 上的 Qwen3-30B-A3B |

### 非 MoE 但本机更实用的质量档（可选，不计入 MoE 三选）

若发现 OLMoE/JetMoE 中文规范问答不够用：改下 **Qwen3-4B-Instruct-2507** 的 **MLX 4-bit（~2.3 GB）** 或 **GGUF Q4_K_M（~2.5 GB）**，8K 规划占用约 4.5–4.7 GB，比硬塞大 MoE 更稳。这是 **Dense**，不是 MoE。

---

## 3. 明确装不下（本机 8 GB）

| 模型 | 原因（量级） |
| --- | --- |
| **Qwen3-30B-A3B** 任意实用量化（Q4_K_M ~17–19 GiB / MLX 4-bit ~17 GiB） | 权重已超过统一内存；公开口径最小约 **18 GB** 级机器 |
| **Qwen3.5-35B-A3B** Q4/Q5 | 同级或更大 |
| Qwen3-14B / 32B、Mixtral-8x7B、DeepSeek-V3 / R1-70B 蒸馏等 | 远超 8 GB |
| Qwen1.5-MoE-A2.7B 的 **Q4_K_M 及以上** | 权重单独 ≥ ~9 GiB |
| 任何「只有 API 名、无可下载权重」的网关型号 | 无法本地装 |

对照：3090 24GB 上的日常首选仍是 **Qwen3-30B-A3B Q4_K_M**——那是另一台机器的故事。

---

## 4. 压榨配置（本机推荐）

### 运行时优先级

1. **MLX（首选）**：Apple Silicon + Metal；对 OLMoE 用 `mlx-lm` 或 LM Studio（MLX 后端）。  
2. **Ollama / llama.cpp（次选）**：GGUF 通用；Ollama 未装时可 `brew install ollama`（安装属用户确认后的操作，本文只给参数）。  
3. **不要**在本机开 vLLM / CUDA 路径。

### 关键参数（全部模型通用）

| 参数 | 值 | 理由 |
| --- | --- | --- |
| 并发 | **1** | 8 GB 无第二路 KV 余量 |
| 上下文 | MoE：**2048**（试稳后再 4096）；Dense 4B 可试 **8192** | KV 与统一内存硬顶 |
| GPU / Metal | 层**尽量全上 GPU/Metal**（MLX 默认；llama.cpp `-ngl 99` / Ollama `num_gpu` 拉满） | M2 10 核 GPU + Metal 4 |
| 批大小 | **1** | 降低峰值 |
| 系统预留 | 跑前关掉浏览器大标签、其他 IDE、Docker 等 | 测时压缩器已占 ~3 GiB |
| 磁盘 | 下载前至少腾出 **模型体积 + 2 GiB**；当前 Data 仅 ~14 GiB 可用 | 用户称可清理 |

### 示例命令（无密钥）

```bash
# MLX · 首选 OLMoE
pip install -U mlx-lm
mlx_lm.chat --model mlx-community/OLMoE-1B-7B-0125-Instruct-4bit

# llama.cpp · GGUF（安装后）
llama-server -m OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf -c 2048 -ngl 99 --parallel 1

# Ollama · 从 HF 拉 GGUF 标签（示例）
ollama run hf.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF:Q4_K_M
```

Ollama `Modelfile` 建议：`PARAMETER num_ctx 2048`、`PARAMETER num_batch 128`、单会话。

### 预期体感

- 激活参数小 → **解码相对同尺寸 Dense 更轻**，但权重仍占满内存。  
- 本机带宽与 8 GB 顶 → 预期远慢于 3090；以「能对话」为目标，不当院级服务。  
- 出现持续换页 / 风扇狂转 / UI 卡死 → 立刻降到 Q3 或 Dense 4B，或停本地推理改走现有 API 网关。

---

## 5. 与 3090 方案的关系

| 机器 | 状态 | MoE 结论 |
| --- | --- | --- |
| **本 Mac mini M2 8GB** | 本 Project 当前在线 worker | 只能跑 **~7B 级小 MoE**（OLMoE 首选）；**装不下 Qwen3-A3B** |
| **Windows AI 主机 · RTX 3090 24GB** | 不在本 Project 在线 worker 列表 | 对照文首选 **Qwen3-30B-A3B Q4_K_M**；需主机上线再复核 |

不要把 3090 的 30B-A3B 参数抄到这台 Mac 上。

---

## 6. 证据与局限

- 硬件：本机 `sysctl` / `system_profiler` / `vm_stat` / `df` 实测（2026-11-29）。未改系统、未扫用户笔记。  
- 模型体积：OLMoE GGUF 来自 Hugging Face `tree/main` 字节；MLX / JetMoE / Qwen1.5-MoE 体积来自公开模型卡与检索摘要，**非本机下载复核**。  
- 速度：本机未跑 token/s 基准（未装运行时）；任何 tok/s 引用均为外部公开页，不作本院实测。  
- 可靠性：选型建议；规范/合同结论仍走正式 API 与人工复核。

---

## 变更记录

| 日期 | 说明 |
| --- | --- |
| 2026-11-29 | 初版：Mac mini M2 8GB 实测 + MoE 三档 + 压榨参数；文首标明非 3090 |
