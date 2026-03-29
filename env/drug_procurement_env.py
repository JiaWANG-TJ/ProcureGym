"""
Drug Procurement Environment for Multi-Agent Reinforcement Learning
Based on the MDP formulation in 1103.md

修改记录（对齐1103.md MDP定义）：
1. 转移函数：Top-K最低价确定性中选规则（删除温度退火softmax）
2. 利润函数：未中标企业使用中标价格P_win进行价格联动（而非自身报价）
3. 奖励函数：直接使用利润纯值 R_t = profit（严格对齐1103.md第94行）
4. 状态空间：10维固定结构 (Theta_t, P_i^{t-1}, pi_E^{t-1}, Q_0, Q_e, C_i, t)
"""
import numpy as np
import copy
from gymnasium.spaces import Box


class DrugProcurementEnv:
    """
    Drug Procurement Environment where multiple pharmaceutical enterprises compete
    through bidding in a centralized procurement process.

    This implements a CTDE (Centralized Training Decentralized Execution) framework
    where agents are trained with global information but execute with local observations.

    MDP定义对齐1103.md：
    - 状态空间：s_t^E = (Theta_t, P_i^{t-1}, pi_E^{t-1}, Q_0, Q_e, C_i, t)
    - 动作空间：a_t^E = P_i^t, P in (C_i, Pmax)
    - 转移函数：Top-K最低价确定性中选
    - 奖励函数：R_t^E = profit_t（利润纯值）
    """

    def __init__(
        self,
        drug_data,
        episode_length=100,
        include_price_rank=True,  # 保留参数用于向后兼容，但不再使用
        cost_scale_factor=None
    ):
        """
        Initialize the drug procurement environment

        Args:
            drug_data: DataFrame containing drug and enterprise information
            episode_length: Number of timesteps per episode
            include_price_rank: 已弃用，保留用于向后兼容
            cost_scale_factor: Optional cost scaling factor for Ci sensitivity experiment
                              Applied AFTER cost sampling to simulate raw material price increase
        """
        self.drug_data = drug_data
        self.episode_length = episode_length
        self.current_step = 0
        # include_price_rank参数已弃用，状态空间固定为10维
        self.include_price_rank = bool(include_price_rank)  # 保留用于兼容性检查

        # Extract enterprise information
        self.n_enterprises = len(drug_data)
        self.enterprise_names = drug_data['pharmc_name'].tolist()
        self.enterprise_ids = list(range(1, self.n_enterprises + 1))  # Start from 1

        # Extract fixed parameters from data
        self.N_t = self.n_enterprises  # Number of applicants
        self.beta_i = drug_data['beta_i'].values.reshape(-1, 1)  # Market share
        self.Q0 = drug_data['Q0'].values[0]  # Agreed procurement quantity
        self.rho = drug_data['rho'].values[0]  # Agreed procurement ratio
        self.x = int(drug_data['x'].values[0])  # Number of winning enterprises
        self.Qe = drug_data['Qe'].values[0]  # Actual procurement quantity
        self.omega = drug_data['omega'].values.reshape(-1, 1)  # Price linkage policy (per-enterprise)
        self.Pmax = drug_data['Pmax'].values[0]  # Maximum effective bid price

        # Extract enterprise type and raw material info for cost sampling
        self.enterprise_types = drug_data['enterprise_type'].tolist()
        self.raw_material_self = drug_data['raw_material_self'].tolist()

        # 价格敏感度参数（向后兼容，用于runner.py的metadata输出）
        # 在新的Top-K确定性中选规则中不再使用，但保留以支持旧代码
        self.alpha = 1.0

        # 中标价格初始化为Pmax（用于未中标企业的价格联动计算）
        self.P_win = self.Pmax

        self.total_step_count = 0

        # Sample private costs ONCE at environment initialization
        # 成本在整个训练过程中保持固定，不会在每个episode重新采样
        # This ensures that reward variations reflect policy changes, not environment randomness
        self.costs = self._sample_costs()

        # ========== 应用成本缩放（Ci实验） ==========
        # 关键：在采样后应用缩放，模拟原料药价格上涨
        self.cost_scale_factor = cost_scale_factor
        if self.cost_scale_factor is not None and self.cost_scale_factor != 1.0:
            original_mean_cost = float(self.costs.mean())
            self.costs = self.costs * self.cost_scale_factor
            new_mean_cost = float(self.costs.mean())

            print(f"\n[实验模式] 成本缩放已应用 (Ci实验):")
            print(f"  缩放因子: {self.cost_scale_factor}")
            print(f"  原始平均成本: {original_mean_cost:.4f}")
            print(f"  缩放后平均成本: {new_mean_cost:.4f}")
            print(f"  成本增幅: {(new_mean_cost/original_mean_cost - 1)*100:.1f}%")

        # Initialize state variables
        self.prices = None  # Current prices
        self.profits = None  # Current profits
        self.prev_profits = None  # Previous profits
        self.selection_status = None  # 中选状态（0/1确定性）

        # Define observation and action spaces
        self._setup_spaces()

    def _setup_spaces(self):
        """
        设置每个企业的观察空间和动作空间

        状态空间设计（严格对齐1103.md第72行）：
        s_t^E = (Theta_t, P_i^{t-1}, pi_E^{t-1}, Q_0, Q_e, C_i, t)

        具体维度（固定10维）：
        [Pmax, rho, x, omega_i, P_i^{t-1}, profit^{t-1}, Q_0, Q_e, C_i, t_normalized]

        政策参数Theta_t = (Pmax, rho, x, omega) 占4维
        """
        # 固定10维状态空间，删除include_price_rank选项
        obs_dim = 10

        # 每个企业具有相同的观察空间结构
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_enterprises, obs_dim),
            dtype=np.float32
        )

        # Action space: price in range (C_i, Pmax)
        # We'll use normalized actions in (-1, 1) and scale them later
        self.action_space = Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_enterprises, 1),
            dtype=np.float32
        )

    def _sample_costs(self):
        """
        Sample private costs for each enterprise at the beginning of an episode
        Costs remain fixed within an episode
        """
        costs = np.zeros((self.n_enterprises, 1))

        for i in range(self.n_enterprises):
            enterprise_type = self.enterprise_types[i]
            raw_material = self.raw_material_self[i]

            # Sample base cost according to enterprise type
            if enterprise_type == "typeA":
                ci = np.random.uniform(0.05 * self.Pmax, 0.115 * self.Pmax)
            elif enterprise_type == "typeB":
                ci = np.random.uniform(0.115 * self.Pmax, 0.20 * self.Pmax)
            elif enterprise_type == "typeC":
                ci = np.random.uniform(0.115 * self.Pmax, 0.3 * self.Pmax)
            else:
                ci = np.random.uniform(0.115 * self.Pmax, 0.3 * self.Pmax)

            # Apply raw material discount if applicable
            try:
                if int(float(raw_material)) == 1:
                    ci *= np.random.uniform(0.9, 0.95)
            except (ValueError, TypeError):
                pass

            costs[i, 0] = ci

        return costs

    def scaled_reward(self, x, eps=1e-8, k=0.15):
        """
        EconGym风格的奖励缩放函数（保留用于向后兼容，但不再调用）

        来源: EconGym/entities/bank.py, market.py (NeurIPS 2025)

        公式: reward = sigmoid(k * sign(x) * log(1 + |x| + eps))

        特点:
        - 输出范围 (0, 1)
        - 对数变换处理极端值
        - Sigmoid压缩保证有界

        Args:
            x: 原始奖励值
            eps: 数值稳定性参数
            k: Sigmoid陡峭度参数

        Returns:
            scaled_reward: 缩放后的奖励，范围(0, 1)
        """
        x = np.asarray(x, dtype=np.float64)
        log_scaled = np.sign(x) * np.log1p(np.abs(x) + eps)
        return (1 / (1 + np.exp(-k * log_scaled))).astype(np.float32)

    def _compute_selection(self, prices):
        """
        Top-K最低价确定性中选规则（对齐中国集采真实规则）

        转移函数实现（对齐1103.md第79-90行）：
        - 前K家最低价企业中选状态=1，其余=0
        - 计算中标价格P_win（前K家的平均价格）

        Args:
            prices: Array of shape (n_enterprises, 1) containing bid prices

        Returns:
            selection_status: Array of shape (n_enterprises, 1)，0/1确定性中选状态
        """
        n = len(prices)
        sorted_indices = np.argsort(prices.flatten())

        # 确定性中选状态（0/1）
        selection_status = np.zeros((n, 1), dtype=np.float32)
        k = min(self.x, n)  # 防止x超过企业数量
        selection_status[sorted_indices[:k]] = 1.0

        # 计算中标价格P_win（前K家的平均价格）
        self.P_win = float(np.mean(prices[sorted_indices[:k]]))

        return selection_status

    def _compute_price_rank_advantage(self, prices):
        """
        计算价格排名优势系数（向后兼容方法）

        此方法保留用于向后兼容runner.py中的可视化和统计功能。
        在新的MDP定义中，转移函数已改为Top-K确定性中选，不再使用连续的价格排名优势。

        公式：price_rank_advantage = 1 - (rank - 1) / (n - 1)
        - 最低价格排名第1，优势系数=1.0
        - 最高价格排名第n，优势系数=0.0

        Args:
            prices: Array of shape (n_enterprises, 1) containing bid prices

        Returns:
            price_rank_advantages: Array of shape (n_enterprises, 1)，范围[0, 1]
        """
        n = len(prices)
        if n <= 1:
            return np.ones((n, 1), dtype=np.float32)

        prices_flat = prices.flatten()
        sorted_indices = np.argsort(prices_flat)

        # 计算排名（从1开始）
        ranks = np.zeros(n, dtype=np.float32)
        for rank, idx in enumerate(sorted_indices, start=1):
            ranks[idx] = rank

        # 计算价格排名优势系数
        price_rank_advantages = 1.0 - (ranks - 1) / (n - 1)
        return price_rank_advantages.reshape(-1, 1).astype(np.float32)

    def _compute_profits(self, prices, price_rank_advantages=None):
        """
        基于Top-K确定性中选状态计算利润（严格对齐1103.md第96-101行）

        利润公式（关键修正：所有企业都使用自身报价P_i计算）：

        中标企业利润（采购利润 + 联动利润）：
            profit_selected = (P_i - C_i) * (rho/x) * Q_0
                            + (P_i * (1 + omega) - C_i) * (Q_e - rho * Q_0) * beta_i

        未中标企业利润（仅联动利润）：
            profit_not_selected = (P_i * (1 + omega) - C_i) * (Q_e - rho * Q_0) * beta_i

        数学简化：
            联动利润对所有企业通用：linkage_profit = (P_i*(1+ω) - C_i) * (Q_e - ρ*Q_0) * β_i
            采购利润仅中选企业有：procurement_profit = (P_i - C_i) * (ρ/x) * Q_0
            最终利润 = linkage_profit + selection_status * procurement_profit

        Args:
            prices: Array of shape (n_enterprises, 1)
            price_rank_advantages: 已弃用，保留用于向后兼容

        Returns:
            profits: Array of shape (n_enterprises, 1)
        """
        # 计算确定性中选状态（0/1）
        selection_status = self._compute_selection(prices)
        self.selection_status = selection_status  # 缓存供观测和info使用

        # 联动利润（所有企业通用，使用自身报价P_i）
        # 公式：(P_i * (1 + omega) - C_i) * (Q_e - rho * Q_0) * beta_i
        linkage_profit = (prices * (1 + self.omega) - self.costs) * \
                        (self.Qe - self.rho * self.Q0) * self.beta_i

        # 采购利润（仅中选企业有）
        # 公式：(P_i - C_i) * (rho/x) * Q_0
        procurement_profit = (prices - self.costs) * (self.rho / self.x) * self.Q0

        # 最终利润 = 联动利润 + 中选状态 * 采购利润
        # 等价于：中选企业获得两部分，未中选企业只获得联动利润
        profits = linkage_profit + selection_status * procurement_profit

        return profits

    def _compute_rewards(self):
        """
        奖励函数：直接使用利润纯值（严格对齐1103.md第94行）

        R_t^E = profit_t^E

        关键修改（2025-12-17）：
        - 删除 /Pmax 归一化，严格遵循1103.md MDP定义
        - 奖励数值稳定性由PPO Agent的per-agent reward normalization保证
        - 参考：ppo_agent.py中的RunningMeanStd自动处理任意数量级奖励

        Returns:
            rewards: Array of shape (n_enterprises, 1)，单位为元
        """
        # 直接返回利润纯值，不做归一化
        # PPO Agent的per-agent reward normalization会自动处理数值稳定性
        return self.profits.astype(np.float32)

    def _get_observations(self):
        """
        获取所有企业的观察值

        状态空间设计（严格对齐1103.md第72行）：
        s_t^E = (Theta_t, P_i^{t-1}, pi_E^{t-1}, Q_0, Q_e, C_i, t)

        具体特征（固定10维）：
        [0] Pmax          - 政策参数Theta_t之一，最高有效申报价
        [1] rho           - 政策参数Theta_t之一，约定采购比例
        [2] x             - 政策参数Theta_t之一，中选企业数
        [3] omega_i       - 政策参数Theta_t之一，价格联动系数（企业特定）
        [4] P_i^{t-1}     - 上一轮企业报价
        [5] profit^{t-1}  - 上一轮企业利润
        [6] Q_0           - 约定采购量
        [7] Q_e           - 实际采购量
        [8] C_i           - 企业私有成本
        [9] t_normalized  - 归一化轮次 t/T

        Returns:
            obs: Dictionary with 'enterprises' key containing array of shape (n_enterprises, 10)
        """
        obs_list = []

        for i in range(self.n_enterprises):
            features = [
                self.Pmax,                                          # 政策参数Theta_t - Pmax
                self.rho,                                           # 政策参数Theta_t - 约定采购比例
                float(self.x),                                      # 政策参数Theta_t - 中选企业数
                self.omega[i, 0],                                   # 政策参数Theta_t - 价格联动系数
                self.prices[i, 0],                                  # P_i^{t-1}
                self.prev_profits[i, 0],                            # pi_E^{t-1}
                self.Q0,                                            # Q_0
                self.Qe,                                            # Q_e
                self.costs[i, 0],                                   # C_i
                float(self.current_step) / self.episode_length      # 归一化轮次t
            ]

            obs_i = np.array(features, dtype=np.float32)
            obs_list.append(obs_i)

        # 堆叠观察值
        obs = np.stack(obs_list, axis=0)  # Shape: (n_enterprises, 10)

        return {'enterprises': obs}

    def reset(self):
        """
        Reset the environment to initial state

        注意：成本(self.costs)在环境初始化时已经采样，不会在reset时重新采样
        这确保了所有episode使用相同的成本，奖励波动只反映策略变化

        Returns:
            obs: Initial observations
        """
        self.current_step = 0

        # 成本已在__init__中采样，此处不再重新采样
        # Costs are sampled once in __init__, NOT re-sampled here
        # This is the KEY FIX for reward curve stability

        # Initialize prices to zero (no previous bid)
        self.prices = np.zeros((self.n_enterprises, 1))

        # Initialize profits to zero
        self.profits = np.zeros((self.n_enterprises, 1))
        self.prev_profits = np.zeros((self.n_enterprises, 1))

        # 初始化中选状态（全0，表示尚未进行竞标）
        self.selection_status = np.zeros((self.n_enterprises, 1))

        # 初始化中标价格为Pmax
        self.P_win = self.Pmax

        # Get initial observations
        obs = self._get_observations()

        return obs

    def step(self, actions):
        """
        Execute one step in the environment

        Args:
            actions: Dictionary with 'enterprises' key containing array of shape (n_enterprises, 1)
                    Actions are in range (-1, 1) and need to be scaled to (C_i, Pmax)

        Returns:
            next_obs: Next observations
            rewards: Rewards for each enterprise
            done: Whether episode is finished
            info: Additional information
        """
        # Extract actions
        raw_actions = actions['enterprises']  # Shape: (n_enterprises, 1)

        # Scale actions from (-1, 1) to (C_i, Pmax) for each enterprise
        scaled_prices = np.zeros((self.n_enterprises, 1))
        for i in range(self.n_enterprises):
            # Map from (-1, 1) to (C_i, Pmax)
            action = raw_actions[i, 0]
            ci = self.costs[i, 0]
            scaled_price = ci + (action + 1.0) * (self.Pmax - ci) / 2.0
            scaled_prices[i, 0] = np.clip(scaled_price, ci, self.Pmax)

        # Update prices
        self.prices = scaled_prices

        # Store previous profits
        self.prev_profits = copy.deepcopy(self.profits)

        # Compute current profits（使用Top-K确定性中选）
        self.profits = self._compute_profits(self.prices)

        # Compute rewards（归一化利润）
        rewards = self._compute_rewards()

        # Increment step counter
        self.current_step += 1
        self.total_step_count += 1

        # Check if episode is done
        done = self.current_step >= self.episode_length

        # Get next observations
        next_obs = self._get_observations()

        # Prepare info（用selection_status替代selection_prob，但保留向后兼容字段）
        # 计算价格排名优势（用于可视化和统计，不参与MDP计算）
        price_rank_advantages = self._compute_price_rank_advantage(self.prices)

        # ========== 博弈均衡监控指标（任务4.1） ==========
        # 验证"提升报价→提升利润 vs 降低报价→提升中选率"的博弈均衡
        prices_flat = self.prices.flatten()
        profits_flat = self.profits.flatten()
        selection_flat = self.selection_status.flatten()

        # 计算价格与利润的相关性（正相关表示提价能提升利润）
        if len(prices_flat) > 1 and np.std(prices_flat) > 1e-8 and np.std(profits_flat) > 1e-8:
            price_profit_corr = float(np.corrcoef(prices_flat, profits_flat)[0, 1])
        else:
            price_profit_corr = 0.0

        # 计算价格与中选率的相关性（负相关表示降价能提升中选率）
        if len(prices_flat) > 1 and np.std(prices_flat) > 1e-8 and np.std(selection_flat) > 1e-8:
            price_selection_corr = float(np.corrcoef(prices_flat, selection_flat)[0, 1])
        else:
            price_selection_corr = 0.0

        # 计算价格分布指标（检测是否退化为全部报价Pmax）
        price_spread = float(np.std(prices_flat))
        price_mean = float(np.mean(prices_flat))
        price_max_ratio = float(np.max(prices_flat) / self.Pmax)  # 最高价/Pmax
        price_min_ratio = float(np.min(prices_flat) / self.Pmax)  # 最低价/Pmax

        # 均衡状态判断：
        # - 理想均衡：price_selection_corr < 0 (降价提升中选率) 且 price_spread > 0 (价格有差异)
        # - 退化状态：price_spread ≈ 0 且 price_max_ratio ≈ 1 (全部报价Pmax)
        equilibrium_metrics = {
            'price_profit_corr': price_profit_corr,        # 价格-利润相关性
            'price_selection_corr': price_selection_corr,  # 价格-中选率相关性
            'price_spread': price_spread,                  # 价格标准差
            'price_mean': price_mean,                      # 平均价格
            'price_max_ratio': price_max_ratio,            # 最高价/Pmax
            'price_min_ratio': price_min_ratio,            # 最低价/Pmax
            'mean_winning_price': self.P_win,              # 中标均价
            'n_winners': int(np.sum(selection_flat)),      # 中选企业数
        }

        info = {
            'selection_status': self.selection_status,  # 0/1确定性中选状态（新字段）
            'selection_prob': self.selection_status,    # 向后兼容：映射到selection_status
            'P_win': self.P_win,                        # 中标价格
            'profits': self.profits,
            'prices': self.prices,
            'costs': self.costs,
            'price_rank_advantages': price_rank_advantages,  # 向后兼容：用于可视化
            'equilibrium_metrics': equilibrium_metrics       # 博弈均衡监控指标
        }

        # Return in format compatible with the framework
        reward_dict = {'enterprises': rewards}

        return next_obs, reward_dict, done, info

    def get_reward(self):
        """Get current rewards (for compatibility with EconGym framework)"""
        return self._compute_rewards()
