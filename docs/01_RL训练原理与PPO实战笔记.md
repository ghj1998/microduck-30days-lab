# 01｜Microduck 机器人 RL 训练原理与 PPO 实战笔记（DL 工程师视角）

> **阅读对象**：具备深度学习（PyTorch 训练/推理、MLP、Loss、反向传播）基础，但对机器人硬件、物理仿真与强化学习（RL）完全零基础的软件工程师。
> **对照基准**：[microduck_velocity_env_cfg.py](../repos/microduck_rl/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)、[microduck_constants.py](../repos/microduck_rl/src/mjlab_microduck/robot/microduck_constants.py)、[infer_policy.py](../repos/microduck_rl/scripts/infer_policy.py) 以及本地首训导出模型 [microduck_walk_2000.onnx](../models/microduck_walk_2000.onnx)。

---

## 一、核心直觉：传统深度学习 vs 机器人强化学习（PPO）

在传统深度学习（CV / NLP / 表格学习）中，我们先有一份静态数据集 `(X, Y)`，模型预测 `Y_hat`，用 `Loss(Y_hat, Y)` 做反向传播。

教双足机器人走路面临的根本问题是**没有标准标签 `Y`**——没人能写得出“第 `0.02s` 左膝盖应该精确转到 `0.37 rad`”。因此机器人 RL（本项目使用 **PPO 算法**，与大模型 RLHF 属于同一个算法家族）把流程改造成“**边在物理引擎里试错、边自己打分、边升级权重**”：

| 维度 | 传统监督学习 (Supervised DL) | Microduck 机器人 RL (PPO + MuJoCo Warp) |
| :--- | :--- | :--- |
| **数据来源** | 离线准备的静态数据集 `(X, Y)` | **没有静态数据**；每轮让 **4096 只虚拟鸭子**在 GPU 物理引擎里现走现摔，实时采样 |
| **优化方向** | 交叉熵 / MSE Loss（对齐标准答案 `Y`） | **奖励函数 Reward**（“评分细则”：走对方向加分、站直抬脚加分、抖动/自撞扣分） |
| **数据增强** | 图像裁剪、翻转、加高斯噪声 | **域随机化 (Domain Randomization)**：随机改体重/重心/摩擦/传感器误差，定时随机推踹 |
| **1 轮迭代定义** | 1 个 Epoch 遍历静态训练集 | 1 次 Iteration = 4096 只鸭子同时走 24 步（`0.48s`）→ 攒 `98,304` 条样本 → 更新网络 → **旧数据直接丢弃** |
| **类比 LLM** | 预训练（Next-Token 交叉熵） | 后训练 RLHF（环境=文本上下文，动作=选词；这里环境=物理引擎，动作=14 个关节角） |

**首轮 Colab Pro L4 训练算力换算（2026-12-03 实跑）**：
- 单轮采样：`4096 env × 24 step = 98,304` 步；
- 2000 轮总计：`98,304 × 2000 ≈ 1.97 亿` 步；
- 每步物理周期 `0.02 s`（`50 Hz`），等效于一只鸭子不眠不休连走带摔练了 **45.5 天（1,092 小时）**——NVIDIA L4 GPU 把它压缩到了 **1 小时 34 分 37 秒**（仅耗 `5.00` 计算单元）。

---

## 二、被训练的“小脑”长什么样？（网络结构、IMU、61 维输入、14 维输出）

Microduck 的控制网络并不是 Transformer 或 CNN，而是一个极致轻量的 **3 层全连接 MLP**：

- **网络结构**：`Input(61) → Linear(512) → ELU → Linear(256) → ELU → Linear(128) → ELU → Output(14)`
- **参数与体积**：约 20 万参数；导出为 [microduck_walk_2000.onnx](../models/microduck_walk_2000.onnx) 仅 **793,986 字节（~794 KB）**，内置 `obs_normalization=True` 归一化层。
- **为什么必须这么小**：必须跑在无独立 GPU 的 `Radxa Zero 3W`（ARM 四核 CPU）上，保证 **50 Hz（每 `20 ms` 完成 1 次“读传感器 → 推理 → 发舵机指令”）** 稳定不卡顿。

### 1. 硬件零基础速懂：IMU 陀螺仪是什么？

可以把 **IMU（惯性测量单元）** 想象成手机里“让屏幕自动横竖屏切换、玩赛车游戏靠歪手机转向”的那颗微型传感器芯片，装在鸭子体内就是它的 **“电子内耳”**：

1. **陀螺仪（Gyroscope）**：测机身绕 X/Y/Z 三轴**转得多快**（角速度，单位 `rad/s`）→ 提供观测中的 `base_ang_vel`（3 维）。
2. **加速度计（Accelerometer）+ 姿态融合**：测重力与运动加速度 → 芯片内部算法解算出当前重心倾斜方向 → 提供观测中的 `projected_gravity`（3 维）。

> **实物对应**：我们采购的 `kissqy` **`IMU TO DXL` 转接板**（主芯片 `BNO085`）就是真机上的 IMU 模块。训练时由 MuJoCo 虚拟传感器直接计算这两个向量；上真机后由 `Radxa Zero 3W` 每 `20 ms` 从该模块读取真实数值，送入同一个 ONNX 模型。

### 2. 输入：61 维观测向量（Observation）逐段详解

可以想象你**蒙上眼睛在黑屋子里走路**——看不见画面，全凭内耳平衡、全身关节位置/速度以及大脑指令决定下一脚怎么迈。每一帧（`20 ms`）喂给 Actor 的 `float32[1, 61]` 构成如下（按 [infer_policy.py](../repos/microduck_rl/scripts/infer_policy.py#L656-L682) 与新 13D 指令布局顺序）：

```text
[ 3 维角速度 | 3 维重力投影 | 14 维关节相对位置 | 14 维关节速度 | 14 维上一步动作 | 13 维人类指令 ]
   (0~2)        (3~5)           (6~19)          (20~33)         (34~47)          (48~60)
```

| 维度 | 字段名 | 物理含义与作用 | 关键细节 |
| :---: | :--- | :--- | :--- |
| **3** | `base_ang_vel` | 机身绕 X/Y/Z 轴旋转角速度（`rad/s`） | 只知道“歪了多少度”不够，必须知道**正在加速倒下还是正在拉正**，否则控制必震荡。 |
| **3** | `projected_gravity` | 重力向量 `[0, 0, -1]` 投影到机身坐标系 | 完全站直是 `[0, 0, -1]`；往前倾 `15°` 变成约 `[+0.26, 0, -0.97]`，往左歪 `30°` 变成 `[0, +0.50, -0.87]`。相当于内耳平衡感。 |
| **14** | `joint_pos` | 14 颗主动关节**当前角度 − `DEFAULT_POSE`**（`rad`） | `0` 代表正好在标准微蹲站姿，输入以 0 为中心最利于 MLP 收敛（训练时故意叠加 `±0.86°` 随机编码器零偏）。 |
| **14** | `joint_vel` | 14 颗关节的当前转动角速度（`rad/s`） | 只有单帧角度分不清腿在“往前迈”还是“往后收”；加了速度就知道当前动量方向（训练时故意延迟 1 步匹配真实舵机测速滞后）。 |
| **14** | `last_action` | **20ms 前自己刚输出的 14 维动作** | ① 当作 1 步锚点，配合平滑惩罚防高频抖动；② 对比“我让它去哪（`last_action`）”和“它实际只到了哪（`joint_pos`）”，可隐式反推负载和延迟。 |
| **13** | `command` | **人类任务指令** | 前 `3` 维：速度 `[vx, vy, yaw_rate]`；中 `4` 维：头颈目标角；后 `6` 维：机身姿态偏移 `[x, y, z, roll, pitch, yaw]`（纯行走策略中后 6 维基本为 0）。 |

**14 个主动关节顺序**（见 [infer_policy.py](../repos/microduck_rl/scripts/infer_policy.py#L126-L141)）：
- 左腿 5 关节：`left_hip_yaw`、`left_hip_roll`、`left_hip_pitch`、`left_knee`、`left_ankle`
- 头颈 4 关节：`neck_pitch`、`head_pitch`、`head_yaw`、`head_roll`
- 右腿 5 关节：`right_hip_yaw`、`right_hip_roll`、`right_hip_pitch`、`right_knee`、`right_ankle`
> 注：整机共有 15 颗 `HD-1910-C001` 舵机，第 15 颗是**鸭嘴（jaw）**，不参与平衡步态控制，因此神经网络输入/输出维度都是 **14**。

### 3. 输出：14 维动作（Action）——控制分层架构

神经网络**不直接输出电机力矩（扭矩）**，而是输出相对标准站姿的目标角度偏移量 `action`（`float32[1, 14]`）：

$$\text{目标关节角度} = \text{DEFAULT\_POSE} + \text{action} \times 1.0$$

- **高层小脑（50 Hz，神经网络）**：每 `20 ms` 决定“下一瞬间的目标姿势是什么”；
- **底层肌肉（数百~千 Hz，舵机内部固件 PD 环）**：飞特舵机内置 MCU 用闭环控制率（仿真中用 BAM `kp_fw=200` 建模）持续输出电压电流，把舵盘拧向目标角度。

---

## 三、为什么只看当前 1 帧（无 RNN）也能走出时间连续性？

很多深度学习工程师都会第一时间质疑：“没有 RNN / Attention / 历史帧序列，每步只吃当前 1 帧，怎么可能走得连贯、又怎么知道现在迈歪了会导致 1 秒后摔倒？”

答案拆为**推理时**和**训练时**两层：

1. **推理时——“物理世界本身”就是隐藏状态（马尔可夫性）**
   - 经典刚体力学满足马尔可夫性：只要知道此刻所有刚体的**位置 + 速度**，系统下一瞬间的演化就已经唯一确定。
   - **生活类比**：用手掌托着立起来的扫帚不让它倒，你不需要回忆 3 秒前扫帚歪向哪，只需要看**此刻歪了多少（位置）+ 正往哪倒多快（速度）**。
   - 鸭子左脚在前时 `61` 维输入触发“抬右脚”；`20ms` 后右脚真实往前移动，物理状态变了，`61` 维输入随之变化，MLP 顺理成章输出“继续前摆”；叠加 `last_action` 做相邻帧锚点，整个闭环在真实物理时间轴上自然连贯。

2. **训练时——GAE + Critic 在“打乱之前”把未来 2 秒账算进每一帧**
   - 采样完 24 步（`0.48 s`）后，并不是直接打乱只看瞬时得分；算法先按时间先后，用 **Critic 对未来总分的预测** 结合 **`gamma = 0.99`**（约看未来 `1 / (1 - 0.99) = 100` 步 ≈ **2.0 秒**）从后往前倒算每一帧的长远得失（`Advantage`）。
   - 如果第 `20` 步为了抢速度把重心甩太前，哪怕第 `20` 步没摔，只要第 `24` 步姿势已经濒临摔倒，Critic 就会给出极低的收尾分，低分沿着时间倒传回第 `20` 步把该动作判负。**每条样本贴死“长远含金量标签”后，才打乱进 mini-batch**。

3. **单帧 MLP 的工程边界（POMDP 天花板）**
   - 当存在“单帧传感器看不出来的隐藏状态”（例如突然从防滑垫踩上冰面、背上突然加配重）时，单帧 MLP 会退化。
   - 工业界标准进阶路线：
     1. **单帧 MLP（Microduck 当前方案）**：靠 `位置 + 速度 + last_action` + 强域随机化，足够搞定平地/缓坡行走，且 `< 1 ms` 推理极快、最不易过拟合仿真细节；
     2. **History Stacking**：拼接最近 `5 ~ 15` 帧观测输入 MLP / 1D-CNN，靠短窗口隐式辨识地面摩擦与外载；
     3. **RNN / GRU / Transformer**：真正带隐状态的时序网络，用于复杂盲走地形或长程交互任务。

---

## 四、1 次 Iteration 的完整 3 阶段（Actor vs Critic 与 PyTorch 代码拆解）

训练时同时存在两张网络——**Actor（上场踢球的球员）** 和 **Critic（场边看录像估分的教练）**：

```text
1 次 Iteration 里的双网络协同：

[阶段 1：采样 24 步 (no_grad)]      [阶段 2：倒序算账 GAE (no_grad)]       [阶段 3：梯度更新 (5 Epochs × 4 MB)]
Actor 看 61D 闭卷数据控鸭走路        用 r_t 与 V(s_t) 倒序计算：              Actor：按 Advantage 算 PPO Clip Loss
Critic 看上帝视角，每步估分 V(s_t) ─▶ 1) Advantage_t (超常发挥多少)  ─────▶ Critic：按 MSE(V_new, Return_t) 回归
(走完第 24 步补估收尾分 V(s_24))     2) Return_t (事后更准的总分标签)        (完事清空 98,304 条旧样本，开启下轮)
```

### 阶段 1：Rollout 采样 24 步（注意：第 24 步不断开！）

- 4096 只鸭子使用**当前 Actor**（叠加高斯探索噪声 `a ~ N(μ, σ)`，促使模型尝试新动作；导出 ONNX 时噪声关闭）并行前走 24 步：
  - 只有**中途摔倒**或触发 `NaN` 保护的鸭子才会在当步重置重生（`done = 1.0`）；
  - **没摔的鸭子走完第 24 步不会重置**，只是暂停下来做一次梯度更新，下一轮从第 24 步的姿势和速度无缝接着走第 25~48 步（单局最长 `20 s` 才 `time_out` 重置）。
- **非对称 Actor-Critic（开卷教闭卷）**：
  - **Actor** 只吃 `actor_obs [24, 4096, 61]`（真机能测到的带噪延迟数据）；
  - **Critic** 额外吃**上帝视角特权信息**（精确对地线速度 `base_lin_vel`、足底接触力 `foot_contact_forces`、离地高度 `foot_height`、无误差关节角），输出状态价值估计 `old_values [24, 4096]` 及走完第 24 步的收尾估值 `last_value [4096]`。
  - **收益**：Critic 能看清全局，算出极其精准的奖惩信号；Actor 被逼着学会仅凭闭卷 61 维输入推理隐含物理状态。

阶段 1 结束后，显存中攒齐以下无梯度 Tensor（`T=24, N=4096`）：
- `actor_obs`: `[24, 4096, 61]`
- `critic_obs`: `[24, 4096, D_critic]`
- `actions`: `[24, 4096, 14]`
- `old_log_p`, `old_mu`, `old_std`: 当时旧 Actor 的动作概率与分布参数
- `rewards`, `dones`, `old_values`: `[24, 4096]`，外加收尾估值 `last_value`: `[4096]`

### 阶段 2：倒序算账（TD Error `delta` 与 GAE，仍在 `torch.no_grad()` 下）

趁样本还按时间顺序排列，从 `t = 23` 倒推到 `t = 0` 计算每一步的长远标签：

```python
gamma = 0.99   # 未来折现系数（越接近1看得越远，0.99 约看未来 100 步 = 2 秒）
lam   = 0.95   # GAE 平滑系数

advantages = torch.zeros(T, N)  # [24, 4096]
gae = torch.zeros(N)            # [4096]

for t in reversed(range(T)):
    # 1) 下一帧的预期总分：第 23 步结尾接上 Critic 的收尾估值 last_value
    next_value = last_value if t == T - 1 else old_values[t + 1]
    not_done = 1.0 - dones[t]   # 如果这一步摔死(done=1)，未来收益截断清零

    # 2) ★ TD Error（时序差分误差）：走完一步后的“总身家涨跌” ★
    #    [当步实际到手 r_t + 下一帧新预期分]  减去  [动手前老预期分]
    delta = rewards[t] + gamma * next_value * not_done - old_values[t]

    # 3) 把后续步数的惊喜/惊吓按 (gamma * lam) 衰减倒累加到当前步
    gae = delta + gamma * lam * not_done * gae
    advantages[t] = gae

# 4) 事后更准的总回报标签，给阶段 3 的 Critic 当监督学习 Target
returns = advantages + old_values  # [24, 4096]

# 5) 标准化 Advantage（均值0、方差1），稳定策略梯度数值
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```

#### 一句话彻底搞懂 `delta`（金币游戏比喻）
暂忽略 `0.99` 折现，假设你在玩一个“从现在到通关总共能攒多少金币”的游戏，教练（Critic）赛前看你站位预计总资产 `V(s_t) = 100`：
- **场景 A（神操作）**：你迈一步当场捡了 `r_t = +2` 金币，走到绝佳新站位后教练重新估出未来还能再赚 `V(s_{t+1}) = 105`。
  - 动手后新总账：`2 + 105 = 107`；对比老总账 `100` → **`delta = +7`**（超额创造价值，**奖励！**）。
- **场景 B（贪小便宜吃大亏）**：你猛蹿一步当场抢到高速度分 `r_t = +5`，但重心全歪下一秒必摔，教练一看新姿势估分暴跌为 `V(s_{t+1}) = 10`。
  - 动手后新总账：`5 + 10 = 15`；对比老总账 `100` → **`delta = -85`**（虽然当步赚了 5 分，总身家暴跌，**狠狠惩罚！**）。

#### 常见疑问：`delta` 算损失函数（Loss）吗？
- **不算 Loss！** 阶段 2 全程无梯度，`delta` 只是用来**现场造训练标签**的中间原料：它倒序累加后变成两份冻结的静态标签——给 Actor 用的 **`Advantage`** 和给 Critic 用的 **`Return`**。
- **与损失函数的联系**：如果单看 Critic，在简单单步算法（如 DQN）里确实会直接把 `delta^2` 当 Loss；但在 PPO 里为了复用这批数据循环更新 5 个 epoch，必须先把 `Return = old_V + Advantage` 算好冻结，再送进阶段 3 算真正的 `critic_loss = MSE(new_val, Return)`。

### 阶段 3：打乱切块做 PyTorch 更新（PPO Clip + KL 自适应学习率 + Critic MSE）

标签贴死后，把 `[24, 4096]` 展平打乱为 `98,304` 条独立样本，切 **4 个 mini-batch**（每块 `24,576` 条），循环训 **5 个 epoch**（每轮共 **20 次** `optimizer.step()`）：

```python
B = 24 * 4096  # 98,304
# 将 actor_obs, critic_obs, actions, old_log_p, old_mu, old_std, old_values, advantages, returns 全部 flatten 为 [B, ...]

for epoch in range(5):
    perm = torch.randperm(B)
    for mb_idx in perm.chunk(4):  # 每次取 24,576 条
        # A. 前向传播（带梯度）
        new_mu, new_std = actor(flat_actor_obs[mb_idx])
        dist = Normal(new_mu, new_std)
        new_log_p = dist.log_prob(flat_actions[mb_idx]).sum(-1)
        entropy   = dist.entropy().sum(-1).mean()
        new_val   = critic(flat_critic_obs[mb_idx]).squeeze(-1)

        # B. ★ 自适应学习率（KL 散度动态调速，desired_kl = 0.01）★
        with torch.no_grad():
            kl = kl_divergence_gaussian(flat_old_mu[mb_idx], flat_old_std[mb_idx],
                                        new_mu, new_std).mean()
            if kl > 0.01 * 2.0:      # > 0.02：新旧策略偏太远，防学崩 → 刹车
                lr = max(1e-5, lr / 1.5)
            elif kl < 0.01 / 2.0:    # < 0.005：更新太保守，学太慢 → 油门
                lr = min(1e-2, lr * 1.5)
            set_lr(optimizer, lr)

        # C. ★ Actor Loss：PPO Clip（安全锁 ±20%）★
        # ratio = π_new(a|s) / π_old(a|s)
        ratio = torch.exp(new_log_p - flat_old_log_p[mb_idx])
        adv   = flat_advantages[mb_idx]
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv  # clip_param = 0.2
        actor_loss = -torch.min(surr1, surr2).mean()

        # D. ★ Critic Loss：纯监督学习 MSE 回归（逼近事后真实总分 Return）★
        old_v = flat_old_values[mb_idx]
        ret   = flat_returns[mb_idx]
        val_clipped = old_v + torch.clamp(new_val - old_v, -0.2, 0.2)
        critic_loss = torch.max((new_val - ret).pow(2),
                                (val_clipped - ret).pow(2)).mean()

        # E. 合并反传（actor_loss 只流向 Actor，critic_loss 只流向 Critic）
        loss = actor_loss + 1.0 * critic_loss - 0.01 * entropy
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()
```

#### 双保险原理解析
1. **为什么必须防止单次更新太猛？**
   RL 的致命特性是“新数据全靠当前模型自己跑”。如果某步改歪了，下一轮 4096 只鸭子全秒摔、采样全成垃圾数据，模型就会彻底崩盘无法恢复。
2. **Clip (`±20%`)**：概率比 `r = π_new / π_old` 一旦涨超 `1.2`（好动作）或跌破 `0.8`（坏动作），目标函数被切平、梯度归零，强行锁死单批更新幅度。
3. **KL 自适应学习率**：监控新旧高斯动作分布的散度 `KL`，自动把每次参数更新幅度稳在 `desired_kl = 0.01` 附近；既不用人工手调学习率表，又能稳住收敛。
4. **为什么是 `5 epochs × 4 mini-batches`**：只训 1 遍太浪费昂贵的物理仿真样本；训 50 遍则旧策略早过时且大半样本已触发 Clip 截断，容易过拟合 0.48 秒偶然波动。`5 × 4` 是腿足强化学习的甜点超参。

---

## 五、Reward 设计与 Sim2Real 三大法宝（从仿真走向真机）

### 1. 奖励函数（怎么用数学定义“好好走路”）

[microduck_velocity_env_cfg.py](../repos/microduck_rl/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py#L275-L356) 中的核心加权项（正分干活、负分防抖保硬件）：
- **任务追踪**：`track_linear_velocity (+2.0)`、`track_angular_velocity (+2.0)`、`head_pose_tracking (+2.0)`。
- **步态与平衡**：`air_time (+3.0)`（单脚腾空需落在 `0.125s ~ 0.300s` 之间，逼它真正迈脚而非蹭地滑行）、`upright (+2.0)`（躯干直立）、`pose (+1.0)`（贴近 `DEFAULT_POSE`）。
- **惩罚与硬件保护**：`action_rate_l2 (-0.1 → -1.0)`（防止相邻两帧剧烈跳变扫齿）、`foot_slip (-0.1)`、`self_collisions (-1.0)`；身体严重歪倒立刻终止并重置。

### 2. Sim2Real（跨越虚拟与现实鸿沟）三大法宝

1. **真实舵机模型 BAM M6**（[microduck_constants.py](../repos/microduck_rl/src/mjlab_microduck/robot/microduck_constants.py#L163-L176)）
   - 廉价总线舵机远非理想力矩源。BAM M6 模拟了 **供电电压范围 `6.5–8.2V`**、**大负载瞬间压降（voltage sag）**、**齿轮库仑/粘滞摩擦**、**转子惯量**以及 **`3–6` 个物理步的通信延迟**。
   - 本地推理脚本 `scripts/run_local_sim.py` 必须把 `better-actuator-models` 精确锁定到训练同款 commit `62bd8ce`，正是为了保证“肌肉动力学”完全对齐。
2. **域随机化（Domain Randomization）**
   - 4096 个平行世界各自随机：躯干/头部重心偏移（`±3mm → ±15mm` / `±10mm`）、质量与惯量 `±5%`、脚底摩擦 `0.7 ~ 1.3`、关节摩擦 `±10%`、IMU 安装歪斜最多 `6°`、关节编码器零偏 `±0.86°`、传感器高斯/均匀噪声 + 1 步速度滞后，以及每 `3–6s` 一次 `±0.3 m/s` 的随机推力。
   - 策略被迫放弃背死动作，只能学出能包容制造公差与地面变化的强鲁棒闭环。
3. **课程学习（Curriculum Learning）**
   - **`0–500` 轮（婴儿学步）**：动作平滑惩罚极轻（`-0.1`）、重心偏移小、仅 `2%` 静止站立环境，先学会“交替迈腿不摔”。
   - **`500–1500` 轮（塑形抗造）**：平滑惩罚逐步加重到 `-1.0`、重心偏移拉大、头颈动作范围逐级解锁、加入 `head_pose_bias` 防止 280g 头部重力下垂。
   - **`1500–2000` 轮（稳态收口）**：静止站立任务比例升至 `25%`，彻底学会速度指令为 0 时稳稳立正。
   - **为什么摔倒后起不来**：`Mjlab-Velocity-Flat-MicroDuck` 一旦摔倒就重置重启，策略从未见过躺地状态也没有起身奖励；如需摔倒自起身，需另训 `Mjlab-VelStand-Flat-MicroDuck` 或 `Mjlab-StandUp-Flat-MicroDuck`。

---

## 六、导出 ONNX 与 50Hz 真机闭环

训练完成后，运行 `scripts/export.py` 会直接**丢弃 Critic 网络**、**关闭高斯采样噪声**，并将输入均值/方差归一化层固化进计算图，输出 `794 KB` 的 `.onnx` 模型。

无论是本地 Windows CPU MuJoCo 仿真（`scripts/run_local_sim.py`），还是未来在 `Radxa Zero 3W` 真机上运行，跑的都是同一套 **50 Hz 控制闭环**：

```text
每 20ms 执行一次：
  1. 采集传感器（IMU + 14 舵机位置/速度）+ 键盘/手柄/LLM 指令 ──▶ 拼成 float32[1, 61]
  2. ONNX Runtime 推理（CPU 耗时 < 1ms）                     ──▶ 输出 action float32[1, 14]
  3. 计算目标关节角 target = DEFAULT_POSE + action * 1.0
  4. 下发控制总线（仿真发给 BAM/MuJoCo；真机经串口发给 14 颗飞特 HD-1910-C001）
```

> 硬件就位后，需要替换的仅仅是第 1 步“读传感器”和第 4 步“写舵机”的 I/O 驱动层，中间的 `.onnx` 大脑一字不改即可上机闭环。

---

## 七、具身智能全景定位与高频基础术语速查表

### 1. Microduck 在具身智能中的全景位置

无论是工业级人形机器人（Tesla Optimus、宇树 G1）还是书桌上的 **Microduck**，整个具身智能几乎共用同一套 **“大脑 + 小脑 + 脊髓”三层全栈架构**（Microduck 就是这套全栈的最小可运行开发板 MVP）：

```text
┌────────────────────────────────────────────────────────────────────────┐
│ 【第 3 层｜大脑 (System 2)：高层认知与规划】（慢：0.5 ~ 5 Hz）           │
│  · 看懂画面、听懂人话、拆解任务（LLM / VLM / Agent）                     │
│  ▶ Microduck 对应：Day 26–27 接入 LLM/Agent，经 JSON-RPC 下发控制指令   │
├────────────────────────────────────────────────────────────────────────┤
│ 【第 2 层｜小脑 (System 1)：运动控制与动态平衡】（快：50 ~ 100 Hz）      │
│  · 走路、转弯、抗推恢复（PPO 强化学习）                                   │
│  ▶ Microduck 对应：models/microduck_walk_2000.onnx（794 KB，50Hz 推理） │
├────────────────────────────────────────────────────────────────────────┤
│ 【第 1 层｜脊髓与肌肉：硬件与高频伺服】（极快：500 ~ 1000 Hz）            │
│  · 锂电池供电、1Mbps 总线、IMU 传感、舵机内置 PD 闭环、Rust 守护进程      │
│  ▶ Microduck 对应：Radxa + HAT + 15× HD-1910 + BNO085 + Rust robotd    │
└────────────────────────────────────────────────────────────────────────┘
```

- **具身智能两条技术主线**：
  - **运动控制（Locomotion）**：用 **RL（PPO）+ 仿真 Sim2Real** 学双足/四足行走平衡（Microduck 30 天内完整打穿这一整条主线）；
  - **灵巧操作（Manipulation）**：如抓杯子、叠衣服，多用 **遥操作采真机数据 + 模仿学习 / VLA（如 `LeRobot`、`π0`）**（第 30 天后的延伸方向）。

### 2. 7 大高频基础术语速查表

| 术语 | 一句话直白解释 | 在本项目里的对应物 |
| :--- | :--- | :--- |
| **IMU（惯性测量单元）** | **陀螺仪**（测旋转角速度 `base_ang_vel`）+ **加速度计融合**（测重力倾斜 `projected_gravity`）二合一套餐，相当于电子内耳。 | `kissqy` `IMU TO DXL` 板（`BNO085` 芯片） |
| **`1 Mbps` 串口总线** | 单行道串行协议 + 多设备共用公共总线靠 ID（`10~34`）点名；`1 Mbps ≈ 100 字节/ms`，15 颗舵机收发 ~368 字节仅耗时 ~4 ms，轻松放进 `20 ms` 周期。 | `HAT → HUB → 15× HD-1910` 通信干线 |
| **PD 闭环控制** | `出力 = Kp·(目标角 - 当前角) - Kd·当前转速`：`P` 是弹簧拉力（硬度），`D` 是刹车阻尼（防过冲震荡）。 | 每颗 `HD-1910` 内部单片机每秒运行数百~千次 |
| **守护进程（Daemon）** | Linux 开机后台默默常驻、无界面、崩了自动拉起的服务进程（常以 `d` 结尾）。 | `robotd`（50Hz 主控）、`padd`（手柄监听） |
| **PPO（近端策略优化）** | OpenAI 提出的主流强化学习算法：靠 **Clip（±20%）** 和 **KL 散度** 把新策略拴在旧策略附近小步更新防学崩。 | `rsl_rl` 训练算法（与大模型 RLHF 同源） |
| **Sim2Real（虚实迁移）** | 先在 GPU 物理仿真里低成本高速试错训好策略，再部署到真实机器人上应对真实重力/公差/压降。 | BAM M6 建模 + 域随机化 + 第 3–4 周日志调参 |
| **`mjlab` / `MuJoCo Warp`** | 3 层软件栈：`MuJoCo Warp`（GPU 版物理引擎，并行 4096 世界）→ `mjlab`（RL 环境框架）→ `microduck_rl`（鸭子任务）。 | Colab L4 云端训练技术底座（本地用 CPU 版 MuJoCo） |
