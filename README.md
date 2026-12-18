# Keyline

Keyline 是一个面向长程软件工程任务的本地 Coding Agent。它通过命令行在本机仓库中分析代码、修改文件、运行测试，并将进度保存到本地，让任务可以在等待用户输入或进程重启后继续。

## 系统架构

```mermaid
flowchart TD
    CLI["终端 CLI<br/>提交任务、补充输入、操作审批"] --> Runtime["Runtime<br/>Run 循环、调度、任务委派"]
    Runtime -->|构建模型输入| Context["上下文管理<br/>独立消息流、记忆、历史压缩"]
    Runtime -->|请求推理| Model["模型适配器<br/>DeepSeek · Anthropic Messages"]
    Runtime -->|分发工具调用| Tools["工具执行<br/>文件、搜索、Shell、测试"]
    Runtime -->|保存和恢复| Store["SQLite<br/>消息、Run 状态、工具记录"]
    Tools --> Workspace["本地仓库 / Git worktree"]
```

一个 **Session** 对应一个工作区，容纳多次任务执行。每次执行是一个 **Run**，绑定一份 **AgentSpec**，由它定义角色指令、模型和可用工具。连续的主 Run 沿用同一条消息流，每个子 Run 有自己的消息流和上下文。 [状态模型](src/keyline_agent/runtime/state.py) · [Agent 配置](src/keyline_agent/runtime/agents.py)

1. **执行一轮。** Runtime 组装角色指令、运行状态和当前上下文，请求模型决定下一步，再执行工具调用并写回结果。较长的工具输出保存为本地 Artifact，模型可通过文件工具按需读取完整内容。 [Agent Loop](src/keyline_agent/runtime/loop.py) · [工具输出投影](src/keyline_agent/context/projection.py)
2. **等待与恢复。** 用户补充的文本或敏感输入绑定到具体的等待项，收到后续接原 Run。Shell 默认自动放行识别出的工作区只读命令，其他命令逐次确认。敏感值通过专用路径交给命令。工作区工具执行前后会保存断点，重启后按工具的重放策略恢复。普通 Shell 命令的结果如果无法确认，Runtime 会停下来报告该调用。 [输入处理](src/keyline_agent/cli.py) · [工具执行与重放](src/keyline_agent/runtime/tool_execution.py) · [SQLite 存储](src/keyline_agent/storage/sqlite.py)
3. **委派与汇合。** 主 Run 可一轮委派多个探索、审查或实现任务。可运行的子 Run 可以并发请求模型，工作区工具串行执行。一个子 Run 等待输入时，其他子 Run 仍可推进。整批结束后，主 Run 一次收到结构化结果。实现任务在独立的 Git worktree 里修改，主 Run 可以检查 diff 和测试结果，再选择合入。 [调度器](src/keyline_agent/runtime/scheduler.py) · [任务委派](src/keyline_agent/runtime/delegation.py)

## 上下文与记忆

- **Workspace Memory** 保存代码约定、长期决策和已验证的经验，供同一工作区的不同会话复用。上下文使用已保存的记忆快照，压缩成功后可以刷新。Agent 也可以通过记忆工具读取和维护最新内容。 [Workspace Memory](src/keyline_agent/memory/workspace.py)
- **Working Memory + Handoff** 在上下文达到阈值时整理历史。Working Memory 保留事件、决策和证据，Handoff 记录当前任务的进度、约束和下一步。Runtime 优先保留近期原始消息，并将工具调用与结果成组处理。 [历史压缩](src/keyline_agent/context/compaction.py) · [上下文组装](src/keyline_agent/context/render.py)
- **压缩与恢复** 使用独立的模型请求预算生成摘要，并校验回填后的上下文是否符合 Agent 的输入预算。SQLite 保存原始对话和通过校验的 checkpoint，支持重启后恢复上下文。 [预算与 checkpoint](src/keyline_agent/context/manager.py)

## 评测

- **组件评测** 验证独立组件的功能、接口和边界行为。例如用固定轨迹检查工具选择和参数，用脚本模型验证上下文压缩、截断与恢复。
- **回归评测** 固定旧版在 Verified90 获官方解决判定的 64 道题，检查已有能力是否保留。修复版保留 **58 道**，退化 **4 道**，另有 **2 道未评分**。在两版都有有效判分的回归题上，保留率为 **58/62（93.5%）**。 [回归任务清单](evals/datasets/verified90/regression.txt)
- **能力评测** 以旧版有有效官方判分且未解决的 22 道题为集合，衡量本次迭代新增的解决能力。修复版新增解决 **9 道**，仍未解决 **12 道**，另有 **1 道未评分**。在两版都有有效判分的题上，新增解决比例为 **9/21（42.9%）**。

### Verified90 整体能力表现

两版使用 DeepSeek Flash 和相同的 64K Agent 窗口，每题运行一次，由 SWE-bench 官方评分。下表按完整任务数计算解决率，Verified90 中旧版有 4 道未评分，修复版有 3 道。 [Verified90 任务清单](evals/datasets/verified90/tasks.toml)

| 任务集 | 旧版 | 修复版 |
| --- | ---: | ---: |
| Verified90 | 64/90（71.1%） | **70/90（77.8%）** |
| Verified80 | 55/80（68.8%） | **61/80（76.3%）** |
| Long10 | 9/10（90.0%） | 9/10（90.0%） |

| Verified90 Token 指标 | 旧版 | 修复版 |
| --- | ---: | ---: |
| 输入（含缓存读取） | 104.80M | 102.15M |
| 输出 | 1.92M | 2.05M |
| 输入缓存命中率 | 92.72% | 92.06% |
| 每解决一题的 Token | 1.67M | **1.49M（−10.7%）** |

每解决一题的 Token 用量按整组 Trial 的输入和输出总量除以官方解决题数。 [评测运行方式](evals/README.md#verified90-and-regression)

## 在自己的仓库里运行

需要 Python 3.11 或更新版本、Git 和 uv。克隆本仓库后，在 Keyline 的仓库根目录运行以下命令。

```bash
uv sync --locked
uv run keyline-agent config set-api-key
uv run keyline-agent run /path/to/repo "复现并修复这个问题，并检查相关回归"
```

`config set-api-key` 通过隐藏输入保存 DeepSeek API Key。也可以通过环境变量 `DEEPSEEK_API_KEY` 提供。Keyline 默认将配置和会话存放在 `~/.keyline-agent`。运行开始时会打印 Session ID，可以用它查看或恢复会话。

```bash
uv run keyline-agent list
uv run keyline-agent inspect <session-id>
uv run keyline-agent resume <session-id>
```

可以在启动时用 `--max-steps` 设置模型轮次上限。达到上限后，可通过 `resume <session-id> --max-steps <total>` 调整累计上限并继续。使用 `uv run keyline-agent --help` 查看完整命令。

## 许可证

本项目使用 [MIT License](LICENSE)。
