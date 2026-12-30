# 理论部分：收益条件期望的"图展开"

## 1. 展开式

把所有可观测量（各资产的收益、成交量、波动率）记成场 `x_a(t)`。我们要的是

```
μ_i(t) = E[ r_i(t+1) | x(s), s ≤ t ]
```

做 Volterra 展开（就是非线性系统的"微扰展开"）：

```
μ_i(t) = h⁰_i
       + Σ_{a,τ} h¹_{ia}(τ) x_a(t-τ)                       ← propagator（一条线）
       + ½ Σ_{ab,ττ'} h²_{iab}(τ,τ') :x_a(t-τ) x_b(t-τ'):   ← 3-point vertex（两条线汇入一点）
       + ...
```

对应关系：

* **Propagator `h¹_{ia}(τ)`**：资产 a 在 t-τ 的冲击传到资产 i 在 t+1 的响应。a = i 是 self-propagator（反转 / 动量），a ≠ i 是 lead-lag。
* **Dyson 求和**：如果冲击沿经济网络 A（供应链、同一分析师覆盖）传播，`h¹ = Σ_n c_n Aⁿ`，n 是路径长度（跳数）。全部求和得到 `(1-λA)⁻¹`，就是 Leontief 逆矩阵。
* **Retarded propagator（"光锥"）**：如果每一跳要花一个周期，n 跳的路径应该在滞后 n-1 期出现：`Σ_n Aⁿ r(t-n+1)`。这是一个可以直接检验的预测。
* **Wick normal ordering**：`:x_a x_b:` 表示把乘积对低阶项正交化（减掉均值，再对 1、x_a、x_b 回归取残差）。这正是 Wiener 级数（Hermite 正交化）的做法，也是 Lee–Schetzen 用互相关识别 kernel 的前提。实操含义：检验交互作用时必须先剔除主效应，否则测到的是 disconnected 部分（低阶效应的乘积），不是真正的 connected vertex。
* **Amputation（截掉外腿）**：输入之间本身相关（因子结构），要先白化，或者用剔除因子后的残差收益做输入，kernel 才可识别。对应 LSZ 约化。
* **Tadpole**：一圈图修正一点函数，即波动的大小改变均值（IVOL puzzle、MAX effect）。
* **Self-energy**：个股自身的反转被市场和行业这个"热库"dress 过。观测到的反转 = 裸的残差反转 + 行业动量的混合。

## 2. 一个干净的恒等式：Sharpe² = 可逆部分 + 熵产生/2

设 `x_t` 平稳、零均值、Gaussian，`C₀ = E[x xᵀ]`，`C₁ = E[x_{t+1} x_tᵀ]`。白化 `z = C₀^{-1/2} x`，令

```
K = E[z_{t+1} z_tᵀ] = C₀^{-1/2} C₁ C₀^{-1/2},   K = S + A,  S = (K+Kᵀ)/2,  A = (K-Kᵀ)/2
```

**时间反演**：倒放的过程对应 `K → Kᵀ`。Detailed balance ⟺ `A = 0`。

**熵产生**（正向与时间反演的两时联合分布之间的 KL 散度）：

```
σ = KL( P(z_t, z_{t+1}) ‖ P(z_{t+1}, z_t) ) = ½[ tr(Σ_b⁻¹ Σ_f) − 2N ] = 2‖A‖²_F + O(‖K‖³)
```

**线性策略**：在白化坐标下持仓 `w_t = M z_t`（t 时刻已知，可交易），下一期收益 `π = z_{t+1}ᵀ M z_t`，有

```
E[π] = tr(Mᵀ K),  Var[π] ≈ ‖M‖²_F   ⇒   Sharpe(M) = tr(MᵀK) / ‖M‖_F
```

最优 `M ∝ K`，`SR* = ‖K‖_F`。把 M 限制成反对称或对称：

```
SR*_anti = ‖A‖_F = √(σ/2),     SR*_sym = ‖S‖_F,     SR*² = ‖S‖² + σ/2
```

含义：
* 反对称部分（Kelly–Malamud–Pedersen 2023 的 PAP）能拿到的最大单期 Sharpe，正好是熵产生率一半的平方根。反对称持仓满足 `w_tᵀ z_t = z_tᵀ Aᵀ z_t = 0`，对当期状态零暴露，所以是 beta 中性的 lead-lag。
* 对称部分是每个特征组合自己的自相关，本质是 factor timing。
* 模拟验证（N=20，T=40 万期 VAR(1)）：`‖A‖=0.1297` 时 `SR_anti=0.1297`；`‖A‖=0.1739` 时 `SR_anti=0.1711`、`√(σ/2)=0.1733`；`A=0` 时 cross-fitted 估计给出 0，plug-in 估计有 0.02 的噪声底。脚本：`experiments/sim_entropy_sharpe.py`。

所以熵产生是一个有严格含义的"市场效率温度计"：它直接给出 beta 中性 lead-lag 策略的 Sharpe 上限。

## 3. 可学习性：为什么要做 RG 粗粒化

用 T 期数据估计 K，估计误差每个元素约 `1/√T`。样本外策略 `M = K̂`：

```
SR_oos ≈ ‖K‖² / √(‖K‖² + N²/T)          （反对称部分把 N² 换成 N(N−1)/2）
```

49 个行业、T = 1260 天时噪声项 `N²/T ≈ 1.9`，远大于真实的 `‖K‖²`。这就是高维 lead-lag 很难在样本外赚到钱的原因：学习成本按 N² 增长。

把 N 个资产粗粒化成 K_b 个 block，噪声降到 `K_b²/T`，代价是丢掉 block 内部的信号（`‖K_{K_b}‖ ≤ ‖K‖`）。最优粗粒化尺度在"丢信号"和"降噪声"之间取平衡。这给"RG-block propagator"提供了理由：粗粒化后的（IR）propagator 是可学的那一部分。
