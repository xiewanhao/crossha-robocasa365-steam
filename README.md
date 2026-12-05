# CrossHA 本地模型框架

入口分为 CrossAgent 原模型推理和机器人技能调用。开发环境在本目录的 `.venv`。官方运行时代码位于 `upstream/OpenHA`，版本固定为 `606efc69e945bd02c700e584136bcc105d22f122`。正式模型是 `CraftJarvis/CrossAgent-qwen2vl-7b`。

## 在这台 Mac 复现闭环

在本目录运行以下命令。

```sh
.venv/bin/python -m crossha.check_wiring
.venv/bin/python -m crossha.check_native_decode
.venv/bin/python -m crossha.check_robot_contract
```

第一条命令以三个已知画面拟合一个两层的微型 Qwen2-VL，保存并重新加载权重，冻结参数后执行交互。输入是任务指令和 RGB，模型按 token 逐个生成回答。测试世界接受前进、转动视角和点击，只有目标进入准星并被点击才结束。本地控制器支持这个测试世界的动作词汇。脚本分别验证零历史、最近三轮历史和直接执行同一回答中生成的 Raw 动作。输出写入 `runs/wiring/trace.json`，每一步可核对前后画面哈希、模型原文、动作与终止条件。测试使用原训练画面，衡量的是数据链路。

第二条命令重新加载同一份小模型，将生成文本交给固定版本的 OpenHA 原生 `TextActionTokenizer`。键盘前进、相机转向和鼠标点击经过原生解码，再由本地测试环境消费。可在 `runs/wiring/openha-decoder.json` 核查完整 Minecraft 动作字典。

第三条命令检查机器人接口。它将记录的技能选择送入项目已有的 v19 `compile_call`，再由原有 `ParameterSolver.control` 根据合成按钮观测求按压目标。第二块复用已绑定的技能，并读取更新后的按钮位置。输出端在这个检查中记录控制参考。

在新环境复现第一条本地诊断需 Python 3.10+，运行 `python -m pip install -r requirements.txt`。原生解码检查额外依赖 MineStudio 及其导入依赖，本机已配置。机器人契约检查另外依赖工作区已有的 `输出/执行步数优化_v15_20261109/research_efficiency_v19`。

## 模型和环境之间的数据流

| 位置 | 输入与输出 |
|---|---|
| `crossha/backbone.py` | 把任务提示、按时间配对的历史画面与回答、当前 RGB 送入 processor。视觉编码器和文本 token 共同进入 Qwen2-VL，自回归输出动作文本，保留 Grounding 坐标标记。 |
| `crossha/router.py` | 解析 Motion、Grounding 和 Action。可把高层载荷交给对应控制器，也可执行模型在同一回答中生成的 Raw 尾段。 |
| `crossha/loop.py` | 执行动作，记录奖励与终止信号，用执行后的新画面构造下一次输入。历史和步数预算均按回合重置。 |
| `crossha/minecraft.py` | 正式入口调用上游 OpenHA 的 `get_action`、路由器和 MineStudio 环境。每回合写独立的 `transitions.jsonl`。 |
| `crossha/robot.py` | 由组件 4 提供当前图像、候选绑定与状态摘要。冻结模型选择技能，契约编译后才请求组件 8 计算动作块。每块执行后读取新状态，在完成、失败或超时后交还选择权。 |

## 正式权重与官方 Minecraft 环境

单帧推理可使用已授权的本地 checkpoint。在这条路径中可显式选择 PyTorch 设备。

```sh
.venv/bin/python -m crossha.infer_frame /path/to/CrossAgent-qwen2vl-7b frame.png 'Approach the sheep.' --device cpu
```

在装有 MineStudio 游戏引擎的环境里，同一套本地 `FrozenPolicy`、`ActionRouter` 与 `rollout` 可以直接读取 `info["pov"]` 并向 `env.step` 提交前面验证过的 OpenHA 动作字典。

```sh
python -m crossha.local_minecraft /path/to/CrossAgent-qwen2vl-7b --device cuda --steps 200
```

作者的原生仿真入口使用单独安装的 **OpenHA + MineStudio** 环境。官方环境使用 Python 3.10、Java 8、Minecraft 引擎资产和 CUDA 软件栈。上游 HF 后端指定 CUDA 和 FlashAttention；上游客户端也会在导入时加载 vLLM。按官方环境说明安装这些依赖，并取得模型仓库授权后，可在本框架目录运行以下入口。使用本地 vLLM 时，先照 `upstream/OpenHA/CrossAgent/examples/deployee.sh` 启动模型服务。

```sh
python -m crossha.minecraft --endpoint http://localhost:11000/v1 --profile crossagent-mix
python -m crossha.minecraft --checkpoint /path/to/CrossAgent-qwen2vl-7b --profile text-action
```

- `crossagent-mix` 使用上游 `mix` 提示词。一次决策可以生成 Motion + Action、Grounding + Action 或只有 Action，greedy 路径由上游文本解码器执行 Raw 字段。
- `text-action` 对应作者的 `CrossAgent/examples/rollout_online.sh` 设置。
- `openha-eager` 调用上游专用执行器。需额外提供 `--motion`、`--grounding` 和 `--sam`，按任务设置 `--segment-type`。它是 OpenHA 的另一种运行配置。

本地关门实验通过 `execute_skill` 接入 CAP-Net、组件 8 字段注意力、MuJoCo 单件微波炉和力矩控制 Panda。训练范围、消融数据、执行条件与复跑命令见[实验报告](runs/c8_hinge/实验报告.md)。后续的 ActionQuery、角色绑定、关门示范动作头、角度修复与跨帧跟踪结果见[本地训练报告](runs/c8_hinge/next/本地训练报告.md)。 结构消融、跟踪对照及接口核验见[消融与接口核验](runs/c8_hinge/ablation_dec03/消融与接口核验.md)。技能读出使用微型 Qwen2-VL。官方 7B 与完整 RoboCasa365 厨房任务仍待验证。

[CrossHA 论文](https://arxiv.org/abs/2512.09706) · [固定版本的官方运行库与安装说明](https://github.com/CraftJarvis/OpenHA/tree/606efc69e945bd02c700e584136bcc105d22f122) · [CrossAgent 权重与访问申请](https://huggingface.co/CraftJarvis/CrossAgent-qwen2vl-7b)

如需在新的检出目录恢复固定版本源代码，可在本框架目录运行以下命令。

```sh
git clone --filter=blob:none --no-checkout https://github.com/CraftJarvis/OpenHA.git upstream/OpenHA
git -C upstream/OpenHA sparse-checkout set openagents examples CrossAgent/examples
git -C upstream/OpenHA checkout --detach 606efc69e945bd02c700e584136bcc105d22f122
```

使用 Grounding 专用执行器时，还需按上游安装说明初始化并安装 `external/SAM2`。本机开发环境未安装 Minecraft Java 引擎资产。

## 机器人第一版训练与执行

统一的组件 4、CA1/CA2、字段契约、动作头与修复训练入口见[第一版说明](V1.md)。
