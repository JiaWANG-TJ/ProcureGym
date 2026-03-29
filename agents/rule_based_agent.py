"""
Rule-Based Agent for Drug Procurement
基于目标利润率反推报价的启发式规则智能体

理论依据：
1. Target Margin Pricing（目标利润率定价）：在给定利润率下反推出报价
   - 报价公式：Price = Cost / (1 - profit_margin)
   - 参考文献：Yan et al. (2025), "Impact of national volume-based procurement reform
     on the markup of pharmaceutical firms", Cost Effectiveness and Resource Allocation

2. 中国集采政策实证研究：
   - NVBP改革显著降低了企业的利润空间
   - 化学药品企业受影响最大（利润率下降约3.78%）
   - 参考文献：Wang et al. (2021), "Influence of Chinese National Centralized Drug
     Procurement on the price of policy-related drugs", BMC Public Health

3. 企业类型差异：
   - 原研药企业（typeA）：品牌溢价高，历史上利润率更高（15-30%）
   - 中等规模仿制药（typeB）：有一定品牌但竞争激烈（8-15%）
   - 小规模仿制药（typeC/D）：价格竞争最激烈（5-12%）

4. 成本优势：
   - 自产原料企业（raw_material_self=1）：成本优势允许利润率额外上浮

5. 波动性：
   - 各类型利润率在基础值上有小幅随机波动，以产生episode间差异
   - 波动范围基于行业研究数据设定
"""

import numpy as np
import torch


class RuleBased:
    """
    基于目标利润率反推的启发式规则类

    参考EconGym的rule-based实现模式，使用静态方法返回目标利润率
    """

    @staticmethod
    def _profit_margin(enterprise_type, raw_material_self, Pmax):
        """
        返回基于企业类型的目标利润率（带小幅随机波动）

        规则体系：
        1) 企业类型基础利润率（带波动）：
           - typeA（原研药）：18%-22%（基础20%，波动±2%）
           - typeB（中等仿制）：12.5%-15.5%（基础14%，波动±1.5%）
           - typeC/D（小规模仿制）：7.6%-9.6%（基础8.6%，波动±1%）
        2) 成本优势：若自产原料(raw_material_self=1)则额外上浮1.5%-2.5%

        Returns:
            profit_margin: 目标利润率，单位为比例数（0.0-1.0）
        """
        # 1) 企业类型基础利润率（带小幅波动）
        if enterprise_type == 'typeA':
            margin = np.random.uniform(0.18, 0.22)
        elif enterprise_type == 'typeB':
            margin = np.random.uniform(0.125, 0.155)
        elif enterprise_type in ['typeC', 'typeD']:
            margin = np.random.uniform(0.076, 0.096)
        else:
            margin = np.random.uniform(0.105, 0.135)

        # 2) 成本优势：自产原料上浮1.5%-2.5%（带波动）
        if raw_material_self == 1:
            margin += np.random.uniform(0.015, 0.025)

        return margin

    @staticmethod
    def get_bid_price(cost, enterprise_type, raw_material_self, Pmax,
                      x=None, n_enterprises=None):
        """
        基于目标利润率反推报价（简化版，无info依赖）

        设计原则（对齐EconGym规则智能体模式）：
        1. 纯静态规则：只依赖观测空间信息，不依赖info字典
        2. 确定性输出：相同输入产生相同输出，便于调试
        3. 利润保护：确保报价 >= cost × 1.05，防止亏本

        竞争强度调整（可选，使用obs中的x和n_enterprises）：
        - 竞争激烈（x/n < 0.3）：利润率下调15%
        - 竞争宽松（x/n > 0.7）：利润率上调5%

        Args:
            cost: 企业私有成本
            enterprise_type: 企业类型 (typeA/B/C/D)
            raw_material_self: 是否原料自产 (0/1)
            Pmax: 最高有效申报价
            x: 中选企业数量（可选，从obs获取）
            n_enterprises: 参与企业总数（可选）

        Returns:
            bid_price: 报价，范围 [cost×1.05, Pmax]
        """
        # 1) 基于企业类型计算目标利润率
        profit_margin = RuleBased._profit_margin(enterprise_type, raw_material_self, Pmax)

        # 2) 竞争强度调整（使用obs中的x和n_enterprises，无info依赖）
        if x is not None and n_enterprises is not None and n_enterprises > 0:
            competition_ratio = x / n_enterprises
            if competition_ratio < 0.3:
                # 竞争激烈：降低利润率以提高中选概率
                profit_margin *= 0.85
            elif competition_ratio > 0.7:
                # 竞争宽松：可以适当提高利润率
                profit_margin *= 1.05

        # 3) 基础报价公式：Price = Cost / (1 - profit_margin)
        bid_price = cost / (1.0 - profit_margin)

        # 4) 利润保护底线：确保报价至少高于成本5%
        min_price = cost * 1.05

        # 5) 裁剪到有效区间 [min_price, Pmax]
        bid_price = float(np.clip(bid_price, min_price, Pmax))

        return bid_price


class RuleBasedAgent:
    """
    Rule-Based Agent包装类

    实现与其他agent相同的接口，便于集成到现有MDP框架中
    参考EconGym的rule_agent实现模式
    """

    def __init__(self, envs, args, agent_name=None):
        """
        初始化Rule-Based Agent

        Args:
            envs: 环境实例
            args: 参数字典
            agent_name: agent名称
        """
        self.name = 'rule_based'  # 设置agent名称，用于输出目录命名
        self.envs = envs
        self.args = args
        self.agent_name = agent_name
        self.on_policy = True  # rule-based agent不需要训练，标记为on-policy
        self.device = torch.device('cpu')  # rule-based不需要GPU

        # 从环境中获取企业信息
        self.n_enterprises = envs.n_enterprises

        # 从环境数据中提取企业类型和原料信息
        # 这些信息在环境初始化时从Excel数据中读取
        self.enterprise_types = []
        self.raw_material_self = []

        # 从环境的drug_data中提取信息
        if hasattr(envs, 'drug_data'):
            for i in range(self.n_enterprises):
                self.enterprise_types.append(envs.drug_data.iloc[i]['enterprise_type'])
                self.raw_material_self.append(envs.drug_data.iloc[i]['raw_material_self'])
        else:
            # 如果环境没有drug_data，使用默认值
            print("[WARNING] Environment does not have drug_data, using default enterprise types")
            self.enterprise_types = ['typeB'] * self.n_enterprises
            self.raw_material_self = [0] * self.n_enterprises

        # 从环境中获取固定参数（这些参数已从观察空间中移除）
        self.Pmax = envs.Pmax if hasattr(envs, 'Pmax') else 100.0

        print(f"\n[Rule-Based Agent] Initialized with {self.n_enterprises} enterprises")
        print(f"  Enterprise types: {self.enterprise_types}")
        print(f"  Raw material self: {self.raw_material_self}")

    def get_action(self, obs_tensor, deterministic=False, info=None):
        """
        根据观测状态计算动作（简化版，无info依赖）

        设计原则（对齐EconGym的MDP统一框架）：
        - 只从obs观测空间获取信息
        - info参数保留用于向后兼容，但内部不使用
        - 确定性输出：相同obs产生相同动作

        观测空间定义（共10维，来自env._get_observations）：
        [0] Pmax:           最高有效申报价
        [1] rho:            约定采购比例
        [2] x:              中选企业数（用于计算竞争强度）
        [3] omega_i:        价格联动系数
        [4] P_i^{t-1}:      上轮报价
        [5] profit^{t-1}:   上轮利润
        [6] Q0:             约定采购量
        [7] Qe:             实际采购量
        [8] C_i:            企业私有成本
        [9] t_normalized:   归一化轮次

        动作空间：[-1, 1] 映射到 [C_i, Pmax]

        Args:
            obs_tensor: 观测张量 (n_enterprises, 10)
            deterministic: 保留用于接口兼容（rule-based始终确定性）
            info: 保留用于向后兼容，内部不使用

        Returns:
            actions: 动作数组 (n_enterprises, 1)，范围[-1, 1]
        """
        # 转换为numpy数组
        if isinstance(obs_tensor, torch.Tensor):
            obs = obs_tensor.cpu().numpy()
        else:
            obs = obs_tensor

        # 从obs提取信息（严格只使用观测空间）
        # [Pmax, rho, x, omega_i, P_prev, profit_prev, Q0, Qe, C_i, t]
        Pmax = obs[0, 0]          # 所有企业共享相同的Pmax
        x = int(obs[0, 2])        # 中选企业数量（用于竞争强度计算）
        costs = obs[:, 8]         # C_i (企业私有成本)

        # 计算每个企业的出价（只依赖obs，无info依赖）
        bid_prices = np.zeros(self.n_enterprises)
        for i in range(self.n_enterprises):
            bid_prices[i] = RuleBased.get_bid_price(
                cost=costs[i],
                enterprise_type=self.enterprise_types[i],
                raw_material_self=self.raw_material_self[i],
                Pmax=Pmax,
                x=x,
                n_enterprises=self.n_enterprises
            )

        # 将出价映射回[-1, 1]的动作空间
        # 动作映射公式：P = C + (a+1)/2 * (Pmax - C)
        # 反向映射：a = 2 * (P - C) / (Pmax - C) - 1
        actions = np.zeros((self.n_enterprises, 1))
        for i in range(self.n_enterprises):
            if Pmax > costs[i]:
                actions[i, 0] = 2 * (bid_prices[i] - costs[i]) / (Pmax - costs[i]) - 1
            else:
                actions[i, 0] = 0  # 边界情况

            # 确保动作在[-1, 1]范围内
            actions[i, 0] = np.clip(actions[i, 0], -1, 1)

        return actions

    def train(self, transition_dict):
        """
        训练方法（rule-based agent不需要训练）

        Args:
            transition_dict: 转移字典

        Returns:
            actor_loss: None（无损失）
            critic_loss: None（无损失）
        """
        return None, None

    def save(self, dir_path):
        """
        保存模型（rule-based agent无需保存）

        Args:
            dir_path: 保存路径
        """
        print(f"[Rule-Based Agent] No model to save (rule-based agent)")
        pass

    def load(self, dir_path):
        """
        加载模型（rule-based agent无需加载）

        Args:
            dir_path: 加载路径
        """
        print(f"[Rule-Based Agent] No model to load (rule-based agent)")
        pass
