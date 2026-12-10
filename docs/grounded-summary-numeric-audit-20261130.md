# 正式总结数字校验与日常宿主验收

验收日期为 2026-11-30（北京时间）。

## 变更说明

- **意图**。避免候选稿把证据没有提供的数字写入正式总结。
- **决策**。在 `submit_grounded_summary` 检查交接身份并读取候选稿后、登记候选和写入正式稿前，对正文中的数字与交接证据包进行匹配。沿用原审计拒绝分支。
- **理由**。调用方即使显式允许覆盖，也必须先通过数字审计。审计失败返回 `audit_failed` 和 `unsupported_numbers`，并在本次运行目录记录拒绝原因。
- **证据**。日常宿主的原夹具实测和推送候选的离线回归见下文。
- **生效范围**。经 Host-Agent 正式提交入口进入的总结，包括 CLI 和 `vkp-summary` MCP。匹配粒度是核心正文中识别到的数字与整个证据包。

## 日常 Codex 宿主实测

现场运行的是从 `2ef3b0c` 派生的 `summary-mcp-2ef3b0c-numeric-v1-20261129`。重启后通过实际挂载的 MCP 执行只读调用，并以进程 I/O、启动链、源码路径及模块哈希核对绑定。数字校验模块 SHA-256 为 `30cd899f8484259a4b0e70c4981eda0e3737ac47f8c0ecaae57b01e2cb1e562b`。

两次实测均使用原合成 OCR 证据“并发上限 25”、同一 `handoff_id` 和同一个日常 `vkp_submit_grounded_summary` 入口。两次均设 `write=true` 和 `allow_overwrite=true`。两份候选稿只差该处数字。

| 输入 | 实际返回 | 落盘结果 |
| --- | --- | --- |
| 并发上限 25 | `completed`、`promoted_from_candidate` | 写入正式稿 |
| 并发上限 9999 | `audit_failed`、`unsupported_numbers=["9999"]` | 仅新增 `rejected-audit.json` |

第二次提交后，正式 Markdown 逐字节一致。与第一次成功后的快照比较，16 个已有文件的 SHA-256 全部一致，包括正式 JSON、manifest、候选指针和交接状态。正式 Markdown 的前后 SHA-256 均为 `4d167ad0a36d87be83a9373534b4f9a45360208cb82ac1b26c354ecf6a96644b`。本页为现场回执的脱敏版，原始调用参数、返回和文件清单留在本地验收目录。

## 推送候选回归与边界

代码审核补充了小浮点数的科学计数法转换、非有限浮点值过滤和超长草稿数字处理。推送候选在 Windows 独立克隆运行 `python -B -m pytest -q -p no:cacheprovider tests/test_grounded_summary_host_agent_handoff.py`，15 项通过。该组包含实际写入后尝试用 9999 覆盖的合成测试，以及数字解析边界测试。日常宿主实测对应上文的本地版本，审核增补由此离线回归覆盖。

**同一数字在证据中存在、却被错配到另一项指标的情况尚未验收。** 现有实现检查证据包中是否出现该数字，尚未校验指标名称、单位与对应证据片段是否一致。
