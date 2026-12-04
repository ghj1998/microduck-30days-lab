# CONTEXT｜Microduck 跨机器 / 跨会话交接档案

> **用途**：将本项目在前序对话中沉淀的所有“隐含背景、真实采购信息、安全红线、云端/本地踩坑解法与当前状态”完整固化。换电脑、拉取 GitHub 仓库或开启新 AI 会话时，先读本文件 + [02_30天执行计划与打卡日志.md](./02_30天执行计划与打卡日志.md)，即可 **0 摩擦无缝续接**。

---

## 1. 开发者背景与协作偏好
- **用户画像**：软件工程师，具备深度学习训练与推理基础，熟悉 CLI/Agent 工作流；**机器人硬件与控制零基础**；家中已有 **Xbox 手柄** 与 **TF 读卡器**，无本地独立显卡、无 3D 打印机。
- **沟通偏好**：直奔可落地的执行步骤与明确命令，**不要主动输出长篇理论说教**；一切能通过纯命令行完成的操作优先走 CLI。
- **核心约束**：30 天节奏（`3h 软件 + 2h 物理`），总硬件预算严格控制在 **¥3,000 以内**。

---

## 2. 技术路线与真实采购状态（已落地事实）
- **选用架构**：国产高性价比飞特复刻方案 `fanhao375/microduck-replica` + `fanhao375/microduck-replica-cad`（最新 `2026-11-19` 飞特 `.3mf` 与 21 页 PDF 手册）+ 官方训练框架 `pollen-robotics/microduck_rl`。
- **社区与资料**：已扫码加入「鸭子复刻群 17」，已浏览在线 3D 接线图（`https://fanhao375.github.io/microduck-replica/wiring3d/`）。
- **采购已 100% 完成**（详见 [01_BOM_淘宝采购与预算追踪表.md](./01_BOM_淘宝采购与预算追踪表.md)）：
  - 淘宝 25 笔有效订单实付 **`¥1,114.41`**（已及时退掉重复拍的 URT-2 `¥51.65`，补拍漏掉的 `HUB` `¥69`）+ 另购 15 颗飞特 `HD-1910-C001`。
  - 已核实关键细节：`kissqy` 香蕉板自带 `2.5mm` 插头；3D 打印已跟商家确认 **盘 1–5 用 PETG，盘 6 用 TPU**；选装 ToF 若后续加装**只兼容 `VL53L5CX`**（`L8CX` 过长、`L7CX` 固件拒认）。
  - **物流预计**：**2026-12-04 晚快递全部到货**。

---

## 3. 硬件安全红线（每次碰硬件必核对，详见 [docs/00_硬件防呆与调试速查卡.md](./docs/00_硬件防呆与调试速查卡.md)）
1. **`URT-2` 禁向 `V1` 灌电**：空载单独写 ID 时**只插 USB 5V**（`HD-1910` 最低 4V 可工作）；若接外部 7.4V 供电，**必须悬空 `URT-2` 蓝色 `V1` 端子**，只连接 `G`（共地）与 `S`（信号），否则 7.4V 会倒灌烧毁电脑 USB 口！
2. **飞特线序反序**：`HD-1910-C001` 针脚定义是 **`1=Signal, 2=Vcc, 3=GND`**，与官方 Dynamixel `1=GND, 2=Vcc, 3=Signal` **完全相反**（仅中间引脚同为 Vcc）。
3. **`NP-F550` 满电 `8.4V` 贴死上限**：`HD-1910` 最高耐压 `8.4V`（无余量）；写入配置时开启过压保护，刚拔下充电器满电状态禁止大扭矩堵转测试。
4. **首电限流铁律**：整机装好首次通电必须先走 `12V5A + XY-SK35H` 限流电源（**`7.40V / 1.50A`** 扫描点名，调参站立提升至 `3.5A`），严禁直接插锂电池首电。
5. **飞特中位校零协议**：`HD-1910` 必须用 **`0x0B` 位置校准指令**（或 FD 上位机“中位校准”），往扭矩开关 `40` 写 `128` 实测不生效。

---

## 4. 云端 Colab Pro 纯 CLI 训练经验与状态
- **工具链**：在原生 Windows 安装了 **`google-colab-cli 0.8.0`**（无需 WSL），已绑定 Google OAuth；Colab 镜像内置 `/usr/local/bin/uv`。
- **算力余额**：当前 **0 个运行中会话（`0.00/hr`）**，账户剩余 **`179.36` 计算单元**（两轮 L4 完整训练合计仅耗约 `10` 单元：首轮 Walk `5.00` + 次轮 VelStand `5.19`）。
- **已验证并可复用的脚本**：已归档在 [scripts/colab/](./scripts/colab/)（`colab_setup.py`、`colab_smoke.py`、`colab_start_train_2k.py`、`colab_monitor.py`、`colab_export_onnx.py`）。
- **5 条必避坑点**：
  1. **禁止交互式 WandB 卡死**：训练命令必须加 `--agent.logger tensorboard` 并设 `WANDB_MODE=disabled`。
  2. **防 ~90s WebSocket 断连**：不要用长时间阻塞的 `colab exec` 跑训练；必须用 `subprocess.Popen(..., stdin=subprocess.DEVNULL, start_new_session=True)` 后台脱离运行 + 短 `colab exec` 轮询。
  3. **防 ~45min 闲置回收（血泪教训）**：仅后台跑进程会让 Jupyter 内核呈 `IDLE` 状态并在 ~45 分钟被强杀回收；**必须配置每 ~12 分钟一次短 `colab exec`（`colab_monitor.py`）保活**，并顺手 `colab download` 拉回新生成的 `model_*.pt`。
  4. **单会话占槽**：同时只能开 1 个 L4 会话（重开前确认 `colab ls` / `colab sessions` 无残留）。
  5. **训完立刻停机**：导出下载完第一时间执行 `colab stop -s <name>`。

---

## 5. 本地 Windows CPU MuJoCo 仿真踩坑与复现
- **已产出的基线模型**：
  1. 纯行走策略：[models/microduck_walk_2000.onnx](./models/microduck_walk_2000.onnx)（`793,986` 字节，`[1, 61] → [1, 14]`，`Mjlab-Velocity-Flat-MicroDuck` 4096 envs × 2000 iters，耗时 `1h34m37s`，`fell_over=0.2917`, `time_out=4.3333`, `slip=0.0217`）。
  2. 行走 + 抗摔 + 自起身策略：[models/microduck_velstand_1500.onnx](./models/microduck_velstand_1500.onnx)（`793,986` 字节，`[1, 61] → [1, 14]`，`Mjlab-VelStand-Flat-MicroDuck` 热启动 + 双教师蒸馏 4096 envs × 1500 iters，耗时 `1h45m35s`，`mean_ep_len=971.81/1000`, `nan=0`, `fallen_too_long=0.2917`）。
- **4 个已解决的本地仿真坑点**：
  1. 独立创建 **Python 3.12 CPU 虚拟环境** `scripts/.sim-venv`（避免拖入 PyTorch/Warp CUDA 巨型依赖）。
  2. `better-actuator-models` 必须安装 `colorama` 依赖，且**必须精确锁定到上游 `uv.lock` commit `62bd8ce12154340be97e06f7f41a0ca8f116d967`**（新版接口变更会导致 `MujocoController.__init__() got an unexpected keyword argument 'vin_drop_gain'`）。
  3. 当前训出的 61D ONNX 必须传 **`--new-cmd-obs`** 参数（旧版 `infer_policy.py` 默认 51D）。
  4. Windows 键盘失灵问题：原生 `infer_policy.py` 使用 Unix `termios/tty`；已封装启动器 [scripts/run_local_sim.py](./scripts/run_local_sim.py)，同时 stub `termios`、精确替换 `infer_policy.TerminalInput = WindowsKeyReader` 并注册 MuJoCo 3D 窗口 `key_callback`，保证焦点在 3D 窗口或终端都能方向键控鸭走、按 `p` 施加推力。
- **已知表现**：`microduck_walk_2000.onnx` 平地走/转流畅，按 `p` 踢倒后无法自己站起；如需踢倒自起身请加载 `microduck_velstand_1500.onnx`：
  ```powershell
  .\scripts\.sim-venv\Scripts\python.exe .\scripts\run_local_sim.py --walking ".\models\microduck_velstand_1500.onnx"
  ```

---

## 6. 换电脑 / 开新会话 3 分钟恢复手册

### A. 新电脑从零还原本地仿真环境
```powershell
# 1. 克隆本仓库后，把 4 个上游只读参考仓拉回 repos/
mkdir repos; cd repos
git clone https://github.com/pollen-robotics/microduck.git
git clone https://github.com/pollen-robotics/microduck_rl.git
git clone https://github.com/fanhao375/microduck-replica.git
git clone https://github.com/fanhao375/microduck-replica-cad.git
cd ..

# 2. 创建 Python 3.12 CPU 仿真虚拟环境（仅需 ~1 分钟）
uv venv scripts\.sim-venv --python 3.12
uv pip install --python scripts\.sim-venv\Scripts\python.exe mujoco onnxruntime numpy scipy pyyaml colorama
uv pip install --python scripts\.sim-venv\Scripts\python.exe "git+https://github.com/pollen-robotics/better-actuator-models.git@62bd8ce12154340be97e06f7f41a0ca8f116d967"

# 3. 一键启动 3D 键盘控鸭
.\scripts\.sim-venv\Scripts\python.exe .\scripts\run_local_sim.py
```

### B. 开新 AI 会话时的开场交接提示词（直接复制发送）
> 请先阅读工作区根目录的 `CONTEXT.md` 和 `02_30天执行计划与打卡日志.md`，了解我的背景、全部已踩坑点和当前进度，然后继续下一步工作。
