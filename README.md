# Light Aircraft Game: A lightweight, scalable, gym-wrapped aircraft competitive environment with baseline reinforcement learning algorithms
We provide a competitive environment for red and blue aircrafts games, which includes single control setting, 1v1 setting and 2v2 setting. The flight dynamics based on JSBSIM, and missile dynamics based on our implementation of proportional guidance. We also provide ppo and mappo implementation for self-play or vs-baseline training. 

![fromework](assets/framework.jpg)

## Install 

```shell
# 创建训练环境
conda create -n jsbsim python=3.10
conda activate jsbsim
python -m pip install -r requirements.txt

# 初始化 JSBSim 数据子模块
git submodule update --init --recursive
```
## Envs
We provide all task configs in  `envs/JSBSim/configs`, each config corresponds to a task.

### SingleControl
SingleControl env includes single agent heading task, whose goal is to train agent fly according to the given direction, altitude and velocity. The trained agent can be used to design baselines or become the low level policy of the following combat tasks. We can designed two baselines, as shown in the video:

![singlecontrol](assets/1_control.gif)

The red is manever_agent, flying in a triangular trajectory. The blue is pursue agent, constantly tracking the red agent. You can reproduce this by `python envs/JSBSim/test/test_baseline_use_env.py`.


### SingleCombat
SingleCombat env is for two agents 1v1 competitive tasks, including NoWeapon tasks and Missile tasks. We provide self-play setting and vs-baseline setting for each task. Due to the fact that learning to fly and combat simultaneously is non-trival, we also provide a hierarchical framework, where the upper level control gives the direction, altitude and velocity, the low level control use the model trained in SingleControl. 


- NoWeapon tasks require the agent to be in an posture advantage, which means the agent need to fly towards the tail of its opponent and maintain a proper distance. 
- Missile tasks require the agent learn to shoot down oppoents and dodge missiles. Missile engines are based on proportional guidance, we provide a document for our impletation [here](docs/missile_engine). We can futher divide missile tasks into into two categories:
  - Dodge missile task. Missile launches are controled by rules, train agent learn to dodge missile.
  - Shoot missile task. Missile launches are also learning goals. But training from scratch to learn launching missiles is not trival, we need to introduce some prior knowledge for policy learning. We use property that conjugate prior of binomial distribution is beta distribution to address this issue, refer to [here](docs/parameterized_shooting.md) for more details.  A demo for shoot missile task:

![1v1_missile](assets/1v1_missile.gif)


### MultiCombat
MultiCombat env is for four agents 2v2 competitive tasks. The setting is same as SingleCombat. A demo for non-weapon tasks: 

![2v2_posture](assets/2v2_posture.gif)

## Quick Start
### Training

```bash
cd scripts
bash train_*.sh
```
We have provide scripts for five tasks in `scripts/`.

- `train_heading.sh` is for SingleControl environment heading task.
- `train_vsbaseline.sh` is for SingleCombat vs-baseline tasks.
- `train_selfplay.sh` is for SingleCombat self-play tasks. 
- `train_selfplay_shoot.sh` is for SingleCombat self-play shoot missile tasks.
- `train_share_selfplay.sh` is for MultipleCombat self-play tasks.

It can be adapted to other tasks by modifying a few parameter settings. 

- `--env-name` includes options ['SingleControl', 'SingleCombat', 'MultipleCombat'].
- `--scenario` corresponds to yaml file in `envs/JBSim/configs` one by one.
- `--algorithm` includes options [ppo, mappo], ppo for SingleControl and SingleCombat, mappo for MultipleCombat

The description of parameter setting refers to `config.py`.

训练默认使用 CPU。在 `scripts/` 中可用 `USE_CUDA=1 CUDA_VISIBLE_DEVICES=0 sh train_heading.sh` 启用 GPU。直接运行 Python 训练入口时可传 `--cuda`。

Note that we set parameters `--use-selfplay --selfplay-algorithm --n-choose-opponents --use-eval --n-eval-rollout-threads --eval-interval --eval-episodes` in selfplay-setting training. `--use-prior` is only set true for shoot missile tasks.
训练默认使用 SwanLab 离线记录。实验按环境建项目、按场景分组，指标使用累计环境步数作为横轴。需要实时上传时，可传 `--swanlab-mode online` 或通过 `SWANLAB_MODE=online` 启动 Shell 脚本。在线模式从仓库根目录的 `.env` 或进程环境读取 `SWANLAB_API_KEY`。传入 `--swanlab-mode disabled` 可关闭 SwanLab。

离线日志可通过 `swanlab sync` 同步。在线初始化遇到网络超时等临时错误时，SwanLab 默认降级为离线记录。

每次训练独立分配 `scripts/results/{env}/{scenario}/{algorithm}/{experiment}/runN/`。模型权重、训练摘要及本地评估产物保存在该目录，SwanLab 日志放在其 `swanlog/` 子目录。续训和渲染时把包含权重的目录传给 `--model-dir`。

开启 `--use-eval` 后，每次验证使用 `--eval-episodes` 个回合，验证频率由 `--eval-interval` 控制。验证平均回合奖励严格创新高时更新 `actor_best.pt` 和 `critic_best.pt`。训练结束时保存 `actor_latest.pt` 和 `critic_latest.pt`。

对于 1v1 自博弈，首次连续 10 次有效验证未创新高时，保存当轮的 `actor_converged.pt` 和 `critic_converged.pt`，并将训练轮次（从 1 起算）、环境步数和奖励写入 `selfplay_convergence.json`。训练继续进行，后续创新高仍更新最佳权重。使用 `--model-dir` 加载权重开启新一轮训练时，重新累计验证状态。

### Evaluate and Render
```bash
python renders/render_1v1.py --ego-actor "$EGO_ACTOR" --enemy-actor "$ENEMY_ACTOR"
```
This will generate a `*.acmi` file. We can use [**TacView**](https://www.tacview.net/), a universal flight analysis tool, to open the file and watch the render videos.

#### 第五章 Astra 双机飞行

在 `.env` 中将 `ASTRA_ACTOR_PATH` 设为第四章无武器 KEEP 模型文件，`ASTRA_LOWLEVEL_ACTOR_PATH` 设为训练时配套的 DF-GRU 飞控文件。也可以传 `--actor-path` 和 `--lowlevel-actor-path`。两个文件各自的同目录都需要保留 `model_config.json`。程序检查 21 维观测、三个动作头 [8,10,6]、目标反馈顺序、刻度和低层权重指纹，校验失败即退出。

在 Dogfight 2 进入 Network mode，激活 jsbsim 环境后，从仓库根目录运行

```shell
python scripts/run_agent_app.py --instruction "先跟随 A 10 秒，再超过 A"
```

领机 A 默认同向平飞，`--route gentle` 切换为缓转升降。若无法连接，可用 `--host` 和 `--port` 指定游戏显示的地址。默认**先经本地规则解析与硬约束校验**（规范指令直接命中、硬越界/冲突/单位错配即时拦截）；仅当本地语法未覆盖（如自然口语表达）时，才将指令发给 `.env` 配置的大模型解析并执行 Schema、目标预检与遗漏核验。缺少 `SILICONFLOW_API_KEY`、请求超时或服务不可用时提示并保留本地解析结果。无法完整解析或校验失败时保留原任务。“恢复自主”和“退出”始终在本地处理。

加 `--local` 可禁用模型调用。`--offline` 只关闭游戏连接和终端输入。完全离线验证条件触发可运行

```shell
python scripts/run_agent_app.py --offline --local --route gentle --instruction "如果A高度超过6200米，就飞高一点，然后跟随A"
```

| 指令示例 | 执行规则 |
|---|---|
| 如果 A 高度超过 6200 米，就飞高一点 | 等待时保持三轴状态。满足条件后只触发一次，从触发时的实际高度爬升 100 米。等待 90 秒超时则交还。 |
| 稍微加速，同时向左转一点 | 速度增加 5 米/秒，航向向左调整 5 度。 |
| 爬升到 7 公里保持 10 秒，再朝东飞 | 支持公里/中文数字、方向词与掉头，到达目标后稳定保持指定秒数；“平飞/等待 N 秒”保持当前三轴。 |
| 在 A 右侧 500 米伴飞 10 秒，再从左侧超过 A，最后远离 A 到 3 公里 | 跟随支持自定义后距（300–5000 米）和侧偏（±2000 米），超越可指定左右侧，`leave` 背离领机拉开距离或计时脱离。 |
| 如果 A 比我高 300 米且距离小于 2 公里，就爬升 300 米，否则右转 20 度 | 支持复合条件（与/或/非）和两机相对差值；含“否则”时即时判定一次走对应分支。 |
| 持续跟随 A 直到距离小于 1200 米，再远离 A | 支持 `until` 过程终止条件，满足时立刻结束当前步进入下一步；“保持平飞直到…”保持当前三轴直到满足。 |
| 在后面追加左转 30 度 / 把当前步高度改成 6500 米 / 跳过当前步 / 汇报状态 | 支持队列增量编辑（追加、改参、跳过、取消后续）及实时状态查询（本机、领机方位与任务队列），查询不打断飞行任务。 |
| 先跟随 A，再跟随 B | 运行前检查整条计划中的所有飞机。当前场景只有 A，缺少 B 会提示，第一步也不会执行。 |

每步可带条件（等待触发 `when`、过程终止 `until` 或即时分支 `if-else`），支持复合逻辑（且/或/非）、本机或领机的高度/航向/速度/垂直速度/两机距离，以及两机相对差值（如“A 比我高 300 米”“我比 A 慢”）。以垂直速度大于 1 米/秒表示爬升，小于 −1 米/秒表示下降。“跟着爬升”按一次小幅爬升执行。模糊调整按高度、航向、速度依次换算，“稍微”取 100 米、5 度、5 米/秒，“适度”取 300 米、15 度、15 米/秒，“大幅”取 500 米、30 度、30 米/秒。

新指令替换当前队列。固定目标以每一步开始时的飞行状态为基准，未指定的轴保持当时的值，可附加保持秒数。跟随默认以 A 后方 1000 米为目标，支持自定义后距与侧偏，进入范围后连续计时；省略时长时，中间步骤稳定跟随 10 秒，最后一步持续跟随直到取消或替换。超越从同向后方或侧后方开始，沿侧方（或指定左右侧）超过 A 并稳定领先至少 300 米达 3 秒。远离/脱离默认沿背离方向拉开至 3000 米（可指定距离或时长）。步骤超时、目标失效、任务结束或主动交还时，清空队列，以当前状态重设 KEEP 目标。接管期间高层模型继续更新记忆。

离线复现实验可加 `--offline`，此时只执行启动指令。默认演示 240 秒，可用 `--duration-sec` 调整。每次运行在 `experiments/results/astra/` 下生成独立目录，包含轨迹 `flight.txt.acmi` 和逐步记录 `steps.jsonl`，实时模式另存显示计时。

#### 用 Dogfight 2 回放 ACMI

**人机协同训练仿真平台**在同一个 DogFight 2 原生窗口中提供 ACMI 2.1 回放和四种实时演示。Windows 下双击仓库根目录的 `启动人机协同训练仿真平台.cmd` 即可启动。脚本从 PATH 查找 Conda，并激活已安装项目依赖的 `jsbsim` 环境。也可以在仓库根目录运行以下命令。

```powershell
conda activate jsbsim
python dogfight2/launch_dogfight2.py --replay-workbench
```

启动后在首页选择 ACMI 回放、实时演示、人机对抗训练或人机协同。展开「实时演示」可以选择「单机」或「双机」。首页支持点击菜单，也可用上下方向键选择、回车打开。进入模式后可以点击「返回首页」，也可以从「模式」下拉菜单直接切换。演示中离开模式会结束本次演示并保存轨迹。再次进入原模式可回放本次结果。

每次启动默认显示「海岛」。点击首页菜单下方的「场景」按钮，可从下拉列表选择「海岛」或「内陆」。选定的场景在本次打开期间适用于所有模式。场景选择仅用于画面显示，飞行动力学和 ACMI 轨迹沿用原有数据。

`.env` 中的 `DOGFIGHT2_DIR` 指向已解压的 DogFight 2 目录。点击「打开 ACMI 轨迹…」选择文件，通过「播放」「暂停」、底部时间轴和「倍速」控制回放，通过「跟随飞机」切换跟随对象。包含多局的旧文件会显示「记录片段」。也可以传入 `--acmi "hierarchy1_follow_hierarchy2.txt.acmi"`，启动时预先加载双机样例。

飞机尾喷随油门增大而变亮、拉长。实时演示会把油门写入 ACMI，回放时使用同一效果。缺少油门数据的旧轨迹显示微弱尾喷。

在「单机实时演示」中点击「选择飞控模型…」选择与 Heading 场景兼容的 `actor_*.pt`，权重带有 `model_config.json` 时将两者保存在同一目录。点击「运行预设任务」运行保持平飞、转弯爬升、反向转弯减速和恢复平飞四个阶段，每阶段 30 个仿真秒。

飞行中可编辑绝对航向、高度和机体前向速度，单位为度、米和米每秒。点击「应用目标」后，模型从下一次决策起跟踪新目标，同时暂停预设阶段计时。点击「恢复预设任务」会恢复该阶段原目标，并继续剩余时间。面板中的「误差」为目标值减当前值，航向误差按最短角度计算。

单机演示在 `experiments/results/dogfight_heading_live/` 下为每次飞行保存 `flight.txt.acmi`、三轴目标值、实际值和误差的 `telemetry.csv`，以及会话信息 `session.json`。预设结束或点击「停止飞行」后，可以点击「回放本次飞行」在当前窗口回放。

在「双机实时演示」中，红方选择 `1v1/NoWeapon/Selfplay` 的端到端 actor 权重，蓝方可选择同类权重、规则基线或「预设航线」。点击「开始对局」从场景固定初态开始。「相机视角」提供跟随红方、跟随蓝方和双机同框，面板显示两机距离、航向、高度、前向速度和终局得分。

选择「预设航线」时，蓝方沿用现有开局机位，按 `run_follow_dogfight.py` 的领机预设飞行。面板显示蓝方的目标航向、海拔和速度。预设在 120 秒时结束，原有仿真终止条件仍可提前结束演示。

双机演示在 `experiments/results/dogfight_dual_live/` 下保存每局的 ACMI、遥测和会话信息。对局结束或手动停止后，点击「回放本局」可以在原窗口打开本局轨迹。

在「无武器人机对抗」中点击「选择蓝方模型…」选择同类端到端权重，再点击「开始对局」。红机由玩家操纵，蓝机由模型操纵，沿用无武器双机演示的固定开局。W/S 抬头和低头，A/D 左右滚转，Q/E 左右偏航，R/F 增减油门。松开操纵方向的按键后舵量平滑回中，油门保持。按 P 或点击「暂停 (P)」可暂停，窗口失去焦点也会暂停。回到窗口后按 P 或点击「继续 (P)」。

人机模式显示两机状态和红机的舵量、油门。结束或点击「停止对局」后，点击「回放本局」可在同一个窗口打开本局 ACMI。轨迹、遥测和会话信息保存在 `experiments/results/dogfight_human_live/` 的本局目录。

在「人机协同」中可运行**自然语言干预 + RL 自主决策**实时仿真。红机选择第四章 KEEP / KeepHold 分层权重或仓库其他无武器 1v1 RL 权重（KEEP 可按指纹自动匹配第三章低层飞控）。目标机 A 可选「PID 平飞」「PID 缓转」「PID 航线」「规则基线」或「RL 模型」。点击「开始协同飞行」后会自动弹出中文指令控制台，可用中文输入法下达指令、查看任务队列与状态播报、暂停或继续仿真，以及「恢复 RL 自主」。无人工指令时由 RL 模型自主决策，并全程启用隐状态保活与航电柔性包线护栏。轨迹、遥测和事件日志保存在 `experiments/results/dogfight_nl_live/`，停止后可直接在原 3D 窗口点击「回放本局」。

第五章离线闭环评测与消融实验（4 组动态剧本 × 3 组消融：完整协同、无隐状态保活、无航电安全护栏）可通过下方命令运行：

```shell
python experiments/chapter5_closedloop_eval.py --local
```

通过 `launch_dogfight2.py` 启动的仿真平台和 `Network mode` 会自动用 `dogfight2/assets/f16/` 下的极简蓝/红中性涂装覆盖原版 F-16 贴图（单机默认蓝方冷灰，双机按阵营色自动区分），不修改外部 DogFight 2 发行包文件。

原有 Network mode 命令行入口如下。

1. 双击 Dogfight 2 发行包里的 `start.bat`，在主菜单选中 `Network mode`，按空格进入。
2. 在仓库根目录打开终端，激活 `jsbsim` 环境，运行下方命令。把示例文件名换成自己的 `.acmi` 文件路径。

```shell
conda activate jsbsim
python dogfight2/replay_acmi_dogfight.py "hierarchy1_follow_hierarchy2.txt.acmi"
```

默认原速播放一遍。可加 `--speed 2` 以两倍速播放，或加 `--speed 0.5` 慢放。连接失败时，将 `--host` 和 `--port` 分别设为游戏窗口左上角显示的 IP 和端口。

脚本支持本项目导出的单机及双机文本 ACMI 2.1。默认将红方和蓝方映射到现有的 `ally_2` 和 `ennemy_1`，实际对应关系会打印在终端。飞机外观由 Dogfight 2 的机位决定。进入回放后，按小键盘 `1` 切到对应机位，按小键盘 `9` 切换追踪镜头。按 `Ctrl+C` 可提前结束回放。

双机回放会在画面中给两架飞机显示随位置移动的标签，示例中的红方为 `[RED] A0100`，蓝方为 `[BLUE] B0100`。要同时看到两枚标签，需要让两架飞机都进入镜头。

需要稳定的后方和侧方镜头时，在 `.env` 中把 `DOGFIGHT2_DIR` 设为发行包目录，再用以下命令启动游戏。

```shell
python dogfight2/launch_dogfight2.py
```

进入 `Network mode` 并照常运行 ACMI 回放。小键盘 `1` 切换所跟随的飞机，`2` 从后方跟拍，`4` 和 `6` 从两侧跟拍。这三个镜头按所选飞机的水平航向定位，保持固定距离和水平地平线。小键盘 `7` 仍可用于战术视角。

#### 实时标准跟飞演示

在仓库根目录激活 `jsbsim` 环境，启动 Dogfight 2 并进入 `Network mode`。`.env` 中的 `DOGFIGHT2_DIR` 指向已解压的发行包目录。

```powershell
conda activate jsbsim
python dogfight2/launch_dogfight2.py --precise-timing
```

在另一个已激活 `jsbsim` 的终端运行。将 `--model-path` 后面的值换成实际的无武器 1v1 PPO actor 权重路径。

```powershell
python dogfight2/run_follow_dogfight.py --model-path "<权重文件路径>"
```

脚本按动作头识别端到端和分层权重。需要明确训练场景时加 `--model-scenario`，可选 `1v1/NoWeapon/Selfplay`、`1v1/NoWeapon/HierarchySelfplay`、`1v1/NoWeapon/HierarchySelfplayKeep` 和 `1v1/NoWeapon/TacticalHierarchySelfplay`。KEEP 必须通过 `--lowlevel-actor-path` 指定原配权重，其他分层模型默认使用项目的 `actor_heading.pt`。连接和机位可以通过 `--host`、`--port`、`--leader-plane-id`、`--follower-plane-id` 调整。默认领机为 `ennemy_1`，跟随机为 `ally_2`。

演示默认 120 秒。领机由 60 Hz 连续经典 PID 控制 JSBSim F-16 按预设航线飞行（不依赖底层 RL 模型），先由海拔约 6,100 米爬升至 7,200 米，在高处向右调头 180°，再下降至约 5,000 米并平飞。跟随机从后方约 3.8 公里且有横向偏差的位置开始，目标为保持领机正后方约 3 公里。仿真按训练频率运行，显示端默认以 60 Hz 发送同一时刻的双机位姿。可加 `--render-hz 45` 对照显示节奏，也可用 `--offline` 先生成轨迹和指标。

结果默认保存到 `experiments/results/dogfight_follow/` 下的单次运行目录，其中有 `follow_demo.txt.acmi`、`follow_metrics.csv`、`follow_summary.json`，实时模式另外输出 `display_timing.json`。建立队形按纵向误差不超过 500 米、横向偏差不超过 400 米、高度差不超过 200 米并连续保持 5 秒统计。发送频率和游戏实际绘制频率分别计量。已有的 ACMI 回放脚本可以直接播放生成的双机轨迹。

### Real-time Telemetry Rendering during Training

We have added support for real-time telemetry rendering using **Tacview Advanced**. This feature allows you to visualize the training process dynamically, providing a clearer understanding of the simulation data and agent behaviors.

#### How to Enable Real-time Rendering

**Note:** This feature is exclusively available with **Tacview Advanced**, as only the Advanced version supports real-time telemetry.

1. **Set `real_time`、`--use-eval` and `--eval-interval` Parameters**:
   To enable real-time rendering, include the parameter `--render-mode real_time` in the training script command. 
   Real-time rendering occurs during the evaluation process. Enable evaluation mode by setting the parameter `--use-eval`. Use `--eval-interval` to control how often evaluation and visualization are performed. For example:
   ```bash
   bash train_selfplay.sh --render-mode real_time --use-eval --eval-interval 32
   ```
   **Caution:** Real-time visualization may impact performance. Choose an appropriate `--eval-interval` value (e.g., `1` for every episode, `10` for every 10 episodes) based on your system capabilities.

2. **Configure Tacview**:
   - Ensure you have **Tacview Advanced** installed.
   - In Tacview, go to **Record -> Real-time Telemetry**, and input the IP address and port displayed in the training console output (e.g., `192.168.1.120:12345`).

#### Notes
- **Tacview Requirement**: This feature requires Tacview Advanced to be installed and properly configured.
- **Optional Use**: If `--render-mode` is not set to `real_time`, the training process will proceed without real-time rendering.
- **Evaluation-based Rendering**: Real-time rendering is tied to the evaluation process and controlled by `--eval-interval`.
- **Non-blocking**: Real-time rendering will not interfere with the training process. It is designed to work seamlessly alongside the existing pipeline.

This functionality enhances training visualization, making it easier to debug and analyze the agent's performance during the simulation.

## Citing
If you find this repo useful, pleased use the following citation:
````
@misc{liu2022light,
  author = {Qihan Liu and Yuhua Jiang and Xiaoteng Ma},
  title = {Light Aircraft Game: A lightweight, scalable, gym-wrapped aircraft competitive environment with baseline reinforcement learning algorithms},
  year = {2022},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/liuqh16/CloseAirCombat}},
}
