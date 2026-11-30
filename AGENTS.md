# AGENTS.md

本仓库服务于硕士论文《基于分层强化学习的飞行器智能自主决策技术》，使用 JSBSim 开展单机飞行控制和分层空战决策仿真。

## 项目约束

- 代码注释使用中文，文档和项目说明默认使用中文，文件使用 UTF-8。
- 仅在任务明确涉及飞机、发动机或系统资源时修改 `envs/JSBSim/data/`。
- 密钥和本机路径通过 `.env` 配置，避免写入代码、测试和文档。

## 入口与结果

- 训练从 `scripts/train/train_jsbsim.py` 启动，参数定义在 `config.py`。使用 `--clip-param`，`--scenario-name` 对应 `envs/JSBSim/configs/` 下省略 `.yaml` 后缀的相对路径。
- `SingleControl` 训练航向、高度和速度控制器。`SingleCombat` 和 `MultipleCombat` 分别用于 1v1 和 2v2，2v2 使用 MAPPO 和集中式 critic。
- 常用训练脚本为 `scripts/train_heading.sh`、`scripts/train_selfplay.sh` 和 `scripts/train_tactical_selfplay.sh`。训练与验证流程在 `runner/`，环境和任务接口在 `envs/JSBSim/envs/` 与 `envs/JSBSim/tasks/`。
- 单机评估入口为 `experiments/evaluate_lowlevel_controller.py` 和 `experiments/heading_observation_degradation_eval.py`，1v1 对比入口为 `experiments/1v1.py`。
- Agent 从 `scripts/run_agent_app.py` 启动，路由、命令执行、结果分析和 RAG 在 `agent_system/`。
- 训练结果位于 `scripts/results/{env}/{scenario}/{algorithm}/{experiment}/runX/`，评估和图表通常位于 `experiments/results/`。Tacview 轨迹使用 `.acmi` 或 `.txt.acmi`。
- SwanLab 默认离线记录，设置 `SWANLAB_MODE=online` 可在线记录。启用定期验证时，`actor_best.pt` 按平均验证奖励创新高更新，训练结束保存 `actor_latest.pt`。

## 修改检查

- 改任务时同步检查观测和动作空间、`get_obs()`、`normalize_action()`、`reset()`、`step()` 及场景 YAML。改动作空间时再检查 `algorithms/utils/act.py`、`distributions.py`、buffer 的动作维度和调用脚本。
- 改分层控制时，对齐 `HeadingTask.get_obs()` 与 `Hierarchical*Task.normalize_action()` 的 12 维低层输入，确认 `envs/JSBSim/model/actor_heading.pt` 的兼容性，保留现有动作边界和保护逻辑。
- 涉及导弹任务文件时保留 `singlecombat_with_missle_task.py` 的历史拼写。
- 改自博弈时检查 `policy_pool`、模型快照、评估对手选择与 ELO 更新。
- 改 Agent 命令时保留 `list[str]` 参数和 `shell=False`，并用测试覆盖参数构造。

## 验证命令

按改动选择对应测试，在仓库根目录运行。

```powershell
python -m pytest tests/test_ppo.py tests/test_jsbsim.py tests/test_agent_system.py
python -m pytest tests/test_heading_measurement_noise.py tests/test_heading_first_target.py tests/test_eval_checkpoints.py
```

JSBSim 测试失败时先区分本机依赖问题和代码问题。
