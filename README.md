# Microduck 30 天从零复刻与具身智能实战（< ¥3,000 开发者版）

本项目规划面向**具备软件开发与 Agent 使用基础、无独立显卡（使用 Google Colab Pro L4/A100 算力）、无 3D 打印机（淘宝/第三方代打印）、总预算严格控制在 ¥3,000 以内**的个人开发者，在 **30 天（每日 3h 学习/编码 + 2h 物理实操，总计 150 小时）** 内完成从材料采购、硬件装配、系统联调到强化学习（PPO）Sim2Real 部署的全流程。

---

## ⚡ 新会话 / 换电脑快速接力（AI Agent 入口）

换电脑后先按 [CONTEXT.md](./CONTEXT.md) 中的 3 分钟恢复命令还原 `repos/` 与 `scripts/.sim-venv`；**新开 AI 会话时直接复制发送下面这句话即可 0 摩擦续接进度**：

> 请先阅读工作区根目录的 `CONTEXT.md` 和 `02_30天执行计划与打卡日志.md`，了解我的背景、全部已踩坑点和当前进度，然后继续下一步工作。

---

## 一、 目标架构概览

```text
[云端/本地工作流]
  Google Colab Pro (L4/A100) ──(pollen-robotics/microduck_rl: mjlab + PPO)──▶ 导出 .onnx 策略
         │
         ▼
  本地电脑 CPU MuJoCo (scripts/infer_policy.py) ──(键盘验证/观测分布检查)──▶ 部署至真机

[真机物理架构 — 基于 fanhao375/microduck-replica]
  7.4V NP-F550 锂电池 ──▶ 电源开关 & HAT 扩展板 ──┬──▶ 5V: Radxa Zero 3W (RK3566, 50Hz 控制循环 + ONNX 推理)
                                                   └──▶ 7.4V 总线: 15× 飞特 HD-1910-C001 舵机 + imu_to_dxl 姿态模块
  Switch Pro 六轴蓝牙手柄 / LLM Agent (JSON-RPC) ────▶ Radxa Zero 3W ──▶ 行走 / 互动策略切换
```

* **主控大脑**：`Radxa Zero 3W`（推荐 2GB 内存带排针版，外形/40Pin 引脚兼容树莓派 Zero，直接刷入 Armbian 与社区镜像，无需额外购买树莓派）。
* **执行器（15 DOF）**：15× 国产**飞特（Feetech）`HD-1910-C001`** 金属齿 TTL 串口总线舵机（右腿 `10–14`、左腿 `20–24`、颈/头/嘴 `30–34`）。
* **核心仿真与 RL**：`pollen-robotics/microduck_rl`（`mjlab` / MuJoCo Warp + PPO + 61 维观测空间 + BAM 执行器建模）。
* **MVP 原则**：前 25 天集中攻克“站立 + 挂绳行走 + Sim2Real 脱绳 + 手柄/Agent 互动”；`IMX219` 摄像头与 `VL53L5CX` ToF 测距留作预算结余加装项。

---

## 二、 工作区文件索引

| 文件 | 用途 | 适用阶段 |
| :--- | :--- | :--- |
| [CONTEXT.md](./CONTEXT.md) | 跨电脑/跨会话交接档案：隐含背景、安全红线、Colab CLI 避坑、本地仿真环境一键恢复脚本与新会话提示词 | **换电脑/新开会话必读** |
| [01_BOM_淘宝采购与预算追踪表.md](./01_BOM_淘宝采购与预算追踪表.md) | 严格 < ¥3,000 的淘宝/嘉立创采购清单、3D 打印发单话术、实际花费追踪与 Day 1 核对项 | **Day 1 立刻使用** |
| [02_30天执行计划与打卡日志.md](./02_30天执行计划与打卡日志.md) | 5 阶段逐日任务表（3h 编码 + 2h 物理）、阶段验收标准、Sim2Real 调参记录表与打卡区 | **Day 1–30 全程使用** |
| [docs/00_硬件防呆与调试速查卡.md](./docs/00_硬件防呆与调试速查卡.md) | 15 舵机 ID 映射、URT-2 上断电顺序、`XY-SK35H` 分级限流表、4 步安全上线铁律与故障速查（建议打印贴桌前） | **Day 3–30 物理台必备** |
| [docs/01_RL训练原理与PPO实战笔记.md](./docs/01_RL训练原理与PPO实战笔记.md) | 面向 DL 工程师的机器人 RL/PPO 完整原理笔记：61 维观测、IMU、Actor-Critic、TD Error/GAE/Clip/KL 代码拆解与 Sim2Real | **Day 2–5 & Day 21–24 随时翻阅** |
| [docs/02_15关节映射与真机50Hz驱动解析.md](./docs/02_15关节映射与真机50Hz驱动解析.md) | 15 关节限位与 `DEFAULT_POSE` 对照表、官方 Rust `RobotIo` 架构与飞特 `HD-1910` 适配要点（模式 `33=4` / `0x0B` 校零） | **Day 3–14 装机与驱动参考** |
| [docs/03_零基础电源组装_整机接线与万用表防短路指南.md](./docs/03_零基础电源组装_整机接线与万用表防短路指南.md) | 零焊接组装 `XY-SK35H` 限流电源、`URT-2` 写 ID、全机主供电/开关/保险丝接线图与德力西万用表防短路 4 步体检 | **Day 3–13 物理台必照做** |
| [scripts/microduck_colab_train.ipynb](./scripts/microduck_colab_train.ipynb) | Google Colab Pro（L4/A100）一键环境配置、64 环境冒烟、4096 环境 PPO 训练与 ONNX 导出脚本 | **Day 2 & Day 22–24** |
| [scripts/colab/](./scripts/colab/) | 原生 Windows 纯 CLI 驱动 Colab Pro（`google-colab-cli`）的可复用脚本集 | **Day 2 & Day 22–24** |

---

## 三、 Day 1 上游核心仓库克隆命令

建议在工作区外或单独的 `repos/` 目录克隆以下 4 个核心仓库（Day 1 先用 Agent 通读 BOM 与调试坑点）：

```bash
mkdir -p repos && cd repos

# 1. 官方运行时与控制架构（Rust 50Hz 控制循环 + JSON-RPC）
git clone https://github.com/pollen-robotics/microduck.git

# 2. 官方强化学习训练与 ONNX 导出框架（mjlab / MuJoCo Warp）
git clone https://github.com/pollen-robotics/microduck_rl.git

# 3. 国内高性价比飞特舵机复刻主仓库（重点看 BOM/README.md、调试记录.md、tools/）
git clone https://github.com/fanhao375/microduck-replica.git

# 4. 配套飞特 HD-1910 改模版 3D 打印图纸（下载 v2.2 飞特适配版 .3mf）
git clone https://github.com/fanhao375/microduck-replica-cad.git
```

---

## 四、 五阶段 30 天作战路线总览

1. **第 1 阶段（Day 1–5）：下单备料 + Colab RL 首跑 + 本地仿真 & 工具热身**
   * 发出全部淘宝/代打/PCB 订单；在 Colab L4/A100 上跑通第一次 PPO 训练并在本地 CPU MuJoCo 键盘开跑；完成烙铁/万用表/限流电源练手与 3D 打印件扩孔修整。
2. **第 2 阶段（Day 6–12）：舵机逐颗标定 + 机械总装 + 静态电检**
   * 用 `URT-2` 逐颗写 ID 与回中；Radxa 刷机配网；按脚→小腿→大腿→骨盆→躯干→头颈顺序装好全部 15 个关节；完成直插焊点并测通断无短路。
3. **第 3 阶段（Day 13–20）：限流首电 + 零位校准 + 挂绳实机初走**
   * 7.4V/1.5A 限流首电扫全 15 颗舵机；悬空核对关节正负方向与 IMU 坐标轴；记录机械零位并换电池站立；挂防摔绳试跑 ONNX 策略，用 50Hz 日志 + 120fps 慢动作排查步态。
4. **第 4 阶段（Day 21–27）：系统辨识 + Colab 定制 Sim2Real + 脱绳行走 & Agent 桥接**
   * 根据真机实测重量/延迟/摩擦修正 `microduck_rl` 域随机化；在 Colab 快速迭代 V1–V3 策略直至安全垫脱绳独立行走；接入 LLM/Agent JSON-RPC 控制“大脑+小脑”联动。
5. **第 5 阶段（Day 28–30）：长时压测 + 理线美化 + 开源与成果交付**
   * 10 分钟稳定性压测、完善急停与低电保护、整理个人 GitHub 复刻仓库并拍摄一镜到底 Demo 视频。

---

## 五、 Day 1 立刻行动清单（Today）

- [ ] **第 1 小时**：运行上方 `git clone` 命令，让 AI Agent 帮你提取 `fanhao375/microduck-replica/BOM/README.md` 与 `调试记录.md` 的最新条目，与 [01_BOM_淘宝采购与预算追踪表.md](./01_BOM_淘宝采购与预算追踪表.md) 逐项对齐。
- [ ] **第 2 小时**：准备嘉立创 Gerber/BOM 文件（确认 PCB 版本）与 `fanhao375/microduck-replica-cad` 飞特 `.3mf` 打包（拆分 `PLA+`/`PETG` 与 `TPU 95A` 两个清单）。
- [ ] **第 3–5 小时**：按 [01_BOM_淘宝采购与预算追踪表.md](./01_BOM_淘宝采购与预算追踪表.md) 在淘宝、嘉立创、3D 打印商家完成**全量下单**，确保快递在 Day 4–6 集中到达不卡工期！
