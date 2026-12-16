# ISAC Stage 5 · first validation round

方案 A v0.5。基线代码为 [阶段 4](https://github.com/ssstemn/test1/commit/29fcc9e04bd64f7242e1b6f6ba7e9e241e42d6a5)。

| 实验 | 本轮完成范围 |
|---|---|
| EXP23a | 连续离网运动、逐帧未知多普勒、同方向回波和直接干扰、真实被动处理基线、投影与先验杂波参考对比 |
| EXP25a | 用重新生成的阶段 4 观测完成固定 ZF、正需求、同一逐用户平均风险预算的有限动作集 LP |
| EXP23b、EXP24、EXP25 动态验证、EXP26 | 待开展。见 [研究状态](../docs/research/RESEARCH_STATUS.md) 和 [交接](../docs/research/HANDOFF.md)。 |

## 复现

在仓库根目录运行。Python 3.12 已验证。阶段 4 依赖包含 NumPy、Pandas 和 Matplotlib。ReportLab 仅用于结果作图。

~~~sh
python -m pip install -r isac_stage4/requirements.txt -r isac_stage5/requirements.txt
python -m unittest discover -s isac_stage5 -v
python isac_stage5/stage4_regression.py --output isac_stage5/results/stage4_regression
python isac_stage5/exp23a.py
python isac_stage5/exp25a.py --input isac_stage5/results/stage4_regression/observations.npz
python isac_stage5/exp25a.py --input isac_stage5/results/stage4_regression/observations.npz --splits 81 --out isac_stage5/results/refinement
python isac_stage5/plot_results.py
~~~

快速测试可给 EXP23a 传入 “--calibration-tracks 2 --test-tracks 2 --frames 4”，给 EXP25a 传入 “--quick”。建议将 OPENBLAS_NUM_THREADS 和 OMP_NUM_THREADS 设置为 1。记录的逐帧计算时间包括估计及重构后的被动统计，排除波形建模、模板预计算、共用前处理及仅用于评估的空目标重放。最终报告中的以往数值是本次用原始阶段 4 数值函数生成的子集，原始归档未在远端找到。运行环境详见交接。

## EXP23a 核心设置

- 3.5 GHz，发射参考功率 0.1 W，20 MHz 噪声参考带宽与 7 dB 噪声系数，8×8 半波长 ULA，16 个频域采样点，间隔 1.23 MHz，64 个慢时间采样，间隔 36 µs。沿用阶段 4 的参考带宽信号/噪声归一化，仿真未实现时域循环前缀及 ICI。阵列模板、接收合并和线性 JNR 的尺度见代码。
- 固定双用户等功率 ZF、零专用感知功率。比较重复训练和逐子载波 QPSK 两种已知双流符号矩阵。每种波形的符号设计在轨迹帧间固定。活动和参考功率随机演化。位置与多普勒根据连续运动状态生成。前半空间限制排除 ULA 前后歧义。搜索区间为距离 50–110 m、角度 ±30°、径向速度 ±15 m/s。距离混叠间隔约 121.95 m，无模糊径向速度约 ±595 m/s。20 MHz 量级的名义距离分辨率约 7.6 m，约 2.30 ms CPI 的名义速度分辨率约 18.6 m/s。亚栅格误差来自模型内参数估计，需同漏检率一起解释。
- 静态投影逐子载波消去发射行空间，每个接收通道保留 992 个正交复坐标。零径向速度时，目标模板同样属于被消去的子空间。在零速度附近，投影振幅一阶随速度变化，能量按二阶量衰减。焦点是同方向回波的可辨识性，估计器使用连续模板的网格初始化与坐标精化，没有接收空间零陷。
- “reference” 在轨迹开始前取得 8 个相同波形和静态环境的无目标噪声校准快照。线性拟合后扣除稳定杂波，波形行空间按校准噪声白化。“oracle” 使用理想已知杂波。两个方法均通过当前数据搜索目标。“passive” 只对投影后的数据做接收角度能量扫描；活动门限独立校准，无回波匹配或扣除。用于融合时，检测成功后才重构回波。逐帧估计允许失检，未接入跨帧跟踪。匹配尺度未对随 JNR 变化的有色空间噪声完全白化，回波门限使用相同实验条件下的空目标对照校准。
- 18 条门限校准轨迹和 30 条独立测试轨迹，每条 12 帧，按三种运动类别分层。同一轨迹和噪声种子用于方法和波形配对。每个波形和方法在测试中有 360 个目标帧和 120 个空目标对照帧。bootstrap 在每组 10 条轨迹上配对重采样。失效定义包括未检测、位置误差大于 10 m，或径向速度误差大于 3 m/s。位置、速度 RMSE 为检测后统计。已检测帧同时包括错误峰。

## EXP25a 核心设置

- 复用阶段 4 的四几何位置、三功率状态和训练/测试观测，每个状态 100/150 个观测。每种 RCS 下共 1,800 个独立测试观测。通过有限状态转移积分未来随机状态，未把未来干扰提供给实际策略。被动方法仍是阶段 4 的共享残差消融。EXP23a 的独立被动接收基线尚未接入这组优化。
- 需求 0.5 或 1 bit/s/Hz，预算按每个用户的长期平均失败率取 10%、20%、30%、40%。动作含 21 或 81 个功率划分、零速率、业务门限和各状态的编码容量断点。在固定功率及有限状态下，这些断点覆盖目标与风险的最优速率候选。上界比较使用相同概率契约和动作网格。决策可随机化，模拟解析积分策略随机性。第一阶段 LP 求最小公共松弛，第二阶段在可行时求有效吞吐量。
- 训练的 64 类联合观测律由一个 Dirichlet 总伪样本量为 4 的模型平滑，16 类边缘从同一联合律得到。通过显式提升粗策略、各级 oracle 顺序和完整动作定价间隙验证 LP。在物理模型内每个未来状态均可计算最低服务功率。对称双用户情形，未来全知时每用户最低风险等于逐状态最少失败用户数的期望除以 2。
- 测试区间仅反映固定状态内的观测抽样误差。模型内概率、独立测试点风险和区间分别报告。样本外小负差及预算超限保留。不可行行中的吞吐值来自最小松弛阶段的可行性见证，比较时使用 feasible 字段过滤。LP 证书仅针对固定功率网格和有限状态模型。

## 结果文件

| 文件 | 内容 |
|---|---|
| results/EXP23a_frames.csv | 可重放的逐帧真值、估计、时间、功率及检测记录，由 EXP23a 生成 |
| results/EXP23a_summary.csv、EXP23a_retention.csv、EXP23a_thresholds.csv、EXP23a_paired.csv | 误差、检测、功率与回波保留、校准及轨迹级配对区间 |
| results/EXP25a_risk_goodput.csv、EXP25a_effects.csv | 逐策略模型及测试结果、最小风险松弛、配对增益及 oracle 差距 |
| results/refinement/EXP25a_effects.csv | 81 分点网格的细化核验 |
| results/stage5_waveform_and_service.pdf | 轨迹、回波保留率与可靠性预算的图，由 plot_results.py 生成 |


## 连续轨迹与实施验证

EXP24/EXP25b 的复现命令、方案选择、压力测试及独立确认结果见 [IMPLEMENTATION.md](../docs/research/IMPLEMENTATION.md)。结果分别保存在 results/ 与 results/confirmation/。原始观测 NPZ 由 continuous_observations.py 生成。


## 冷启动与闭环

EXP25c 与 EXP25d 的当前实施规则、复现步骤和结果见 [STARTUP_VALIDATION.md](../docs/research/STARTUP_VALIDATION.md)。逐阶段结果在 results/startup/。


## 6 dB 强传播波动

EXP25e 对比重新校准与固定需求动作，并用独立首帧状态抽样查验无历史风险。见 [SHADOW_VALIDATION.md](../docs/research/SHADOW_VALIDATION.md)。输出在 results/strong_shadow/。


## 6 dB 冷启动大样本复核

EXP25f 复核 EXP25e 的冻结策略，并比较仅修改第 2 帧的需求优先动作。详见 [FRAME2_VALIDATION.md](../docs/research/FRAME2_VALIDATION.md)。结果在 results/frame2/。


## 6 dB 稳态吞吐

EXP25g 单独改变稳态内部校准上限，在独立完整闭环上验证每用户 10% 服务预算下的吞吐。详见 [STEADY_BUDGET_VALIDATION.md](../docs/research/STEADY_BUDGET_VALIDATION.md)。结果在 results/steady_budget/。


## 传播失配的解析复核

使用 python isac_stage5/audit_risk_envelope.py 核对归档结果中的风险界。有关充分条件和模型范围，见 [SHADOW_RISK_ENVELOPE.md](../docs/research/SHADOW_RISK_ENVELOPE.md)。

## 风险与吞吐联合判据

复用 EXP25g 的闭环与配对 CSV，比对两种 6 dB 冻结配置在同一服务预算下的稳态与全轨迹有效吞吐。见 [POLICY_SELECTION_BOUND.md](../docs/research/POLICY_SELECTION_BOUND.md)。

## 宽传播范围的策略混合

运行 python isac_stage5/audit_policy_mix.py，使用已有 EXP25g CSV 复算 5.5–6.5 dB 下的混合风险与吞吐。详见 [POLICY_MIX_BOUND.md](../docs/research/POLICY_MIX_BOUND.md)。


## 计入干扰活动概率的复核

运行 python isac_stage5/audit_activity_risk.py，利用 EXP25f、EXP25g 归档复算不同窗口的充分区间。见 [ACTIVITY_RISK_BOUND.md](../docs/research/ACTIVITY_RISK_BOUND.md)。


## 研究点一正文复核

运行 python isac_stage5/audit_threshold_evidence.py，复算同一动作在两种传播标签下的用户帧失败差及分组结果。正文草稿见 [POINT1_PAPER_DRAFT.md](../docs/research/POINT1_PAPER_DRAFT.md)。

## 研究点二归档复核

运行 `python isac_stage5/audit_point2_evidence.py` 汇总有限状态可行性、功率网格敏感性及 EXP25g 轨迹证据。见 [POINT2_PAPER_DRAFT.md](../docs/research/POINT2_PAPER_DRAFT.md)。

## EXP25h 可变波束闭环初验

运行 `python isac_stage5/exp25h_beam_pilot.py`。默认用匹配 6 dB 的 300 条新配对轨迹，结果在 `results/beam_pilot/`。见 [BEAM_PILOT_VALIDATION.md](../docs/research/BEAM_PILOT_VALIDATION.md)。
