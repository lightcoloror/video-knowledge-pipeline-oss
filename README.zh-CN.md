# Video Knowledge Pipeline（视频知识提取管线）

[English](README.md) · [中文](README.zh-CN.md) · [More Open-Source Tools](https://tuyujia.com.cn/acan/tools.html#repos)

本地优先的视频转写、时间戳证据定位、字幕覆盖率核验与中断原子恢复管线（从一句话精准跳回原片上下文）。公开源码版采用 `AGPL-3.0-only` 许可证，仅含代码与合成测试，不含模型权重、第三方运行时、私有录像或机器配置。

## 30 秒看懂痛点

处理长访谈、课程或口播原片时，普通“一键转文字”工具在严肃创作里常卡死三件事：

1. **有字无证、回不到原片**：摘要把关键限定词漏掉了，却没法按毫秒级时间戳和帧清单跳回原片核对前后几句原话。
2. **漏字幕与静默丢词难发现**：个别时间戳损坏或词级切分异常时，转换器悄悄吞掉半句话而不报错。
3. **长任务中途崩溃留下半截脏文件**：切片或转写中途进程退出，残缺文件顶替正式产物，重跑既慢又怕状态串改。

`video-knowledge-pipeline` 把**原片哈希清单、带时间戳证据包、字幕区间覆盖率硬校验（无有效句级回退即报错拒吞词）与锁接管/原子切片恢复**做成统一的本地契约（支持零本地模型权重宿主/云端路线与显式本地 ASR 路线），在 `pyproject.toml` 中声明了 **32 个** `project.scripts` CLI 入口。

```mermaid
flowchart LR
    A["本地授权视频 / 合成夹具"] --> B["材料指纹与锁接管 (原子临时文件 + 租约校验)"]
    B --> C["转写与帧/时间轴提取 (零本地权重路由或本地 ASR/OCR)"]
    C --> D["字幕覆盖率与防吞词核验 (video-knowledge-subtitle-guard)"]
    D --> E["带时间戳证据包与审阅交接 (video-knowledge-portable / MCP)"]
```

## 1 行真实入口命令

> 前置：`Python 3.11+`。克隆后本地安装，无需任何音视频素材或模型权重即可完成可移植体检、合成证据包生成与回读校验：

```sh
git clone https://github.com/lightcoloror/video-knowledge-pipeline-oss.git && cd video-knowledge-pipeline-oss && python -m pip install . && video-knowledge-portable --project-root . doctor && video-knowledge-portable --project-root . smoke --output-dir .local/synthetic-smoke && video-knowledge-portable --project-root . validate-smoke --run-root .local/synthetic-smoke
```

如携带同级 `codex-local-governance-oss` 公开契约包，可显式校验便携契约包：

```sh
video-knowledge-portable --project-root . doctor --contract-bundle ../codex-local-governance-oss/contracts/portable/v1/portable-contract-bundle.v1.json --require-contract-bundle
```

## 核心能力与实证基线（`HEAD@0d2e336d` / `v0.1.4`）

- **锁接管与中断原子恢复（`0d2e336d`）**：`2026-12-30` 同步回执实跑锁接管、强杀、原子切片与汇总标记最后写入核心回归 **43 通过 / 1 跳过**（退出码 `0`）。
- **字幕覆盖率契约（`0.1.2`）**：词级时间戳损坏且无有效句级回退时显式报错拒绝吞词；专项回归 **50 通过**（见 [SUBTITLE-COVERAGE-ACCEPTANCE.md](SUBTITLE-COVERAGE-ACCEPTANCE.md)）。
- **原生上下文 ASR 决策适配器（`0.1.3`）**：CLI `video-knowledge-context decide-asr` 校验上下文哈希并拒绝未变音频请求窗口重跑；**8 项**合成交接通过（见 [CONTEXT-ADAPTER-ACCEPTANCE.md](CONTEXT-ADAPTER-ACCEPTANCE.md)）。
- **仓库测试盘点**：共 455 个测试文件、`3,335` 个 `def test_` 函数；完整集合包含可选集成、模型与部署测试。

## 适用场景与反例边界

- **适用场景**：写稿或审校时需要从文字检索定位回视频原片时间点、核对说话人原意与前后限定条件；需要对字幕覆盖率、音频变更窗口重跑和中断恢复做确定性门禁。
- **反例与诚实边界（Not a Fit）**：
  - 不捆绑模型权重与第三方二进制（FFmpeg、Whisper/ONNX 权重及在线 API 凭证均需使用者自行合规配置）；
  - `video-knowledge-portable smoke` 与脉冲音夹具仅验证材料哈希、路径防逃逸与契约结构，不证明真实语音识别准确率、说话人身份或人工审稿通过。

## 更多文档与许可证

- [零本地模型能力指南](docs/ZERO-LOCAL-MODEL-CAPABILITIES.md) · [AGENT_DISCOVERY.md](AGENT_DISCOVERY.md) · [SECURITY.md](SECURITY.md)
- [通用 7 能力路由](docs/UNIVERSAL-CAPABILITY-ROUTING.md)（可独立使用或配合 `model-provider-gateway-oss`）
- 许可证：[AGPL-3.0-only](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 关于作者

我是[黄秉灿（阿灿 / Lucas）](https://tuyujia.com.cn/acan/)，中医背景的保险经纪人，业余用 AI 做实用小工具。

也可以浏览[更多开源工具](https://tuyujia.com.cn/acan/tools.html)或查看[我的履历](https://tuyujia.com.cn/acan/cv/index.html)。
