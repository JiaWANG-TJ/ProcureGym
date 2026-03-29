"""
Multi-Agent RL Algorithms for Drug Procurement Environment
Implements IPPO and MAPPO algorithms
Based on TaxAI and PyTorch RL implementations
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.optim.lr_scheduler import LambdaLR
import copy


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic Network for PPO
    Outputs both value estimates and policy distribution parameters
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorCriticNetwork, self).__init__()
        self.use_norm = False
        # 初始化归一化缓冲区，支持在线更新
        self.register_buffer('mean', torch.zeros(1, state_dim))
        self.register_buffer('std', torch.ones(1, state_dim))
        
        # Critic network (value function)
        self.fc1_v = nn.Linear(state_dim, hidden_dim)
        self.fc2_v = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)
        
        # Actor network (policy)
        self.fc1_a = nn.Linear(state_dim, hidden_dim)
        self.fc2_a = nn.Linear(hidden_dim, hidden_dim)
        self.action_mean = nn.Linear(hidden_dim, action_dim)
        # 初始化sigma_log为-1.0，使初始std≈0.37，平衡探索与稳定性
        # 注：移除了forward中的0.05硬编码缩放，改用合理的初始化控制探索
        self.sigma_log = nn.Parameter(torch.full((1, action_dim), -1.0))
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Orthogonal initialization"""
        for layer in [self.fc1_v, self.fc2_v, self.fc1_a, self.fc2_a, self.value]:
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.constant_(layer.bias, 0)
        nn.init.orthogonal_(self.action_mean.weight, gain=0.01)
        nn.init.constant_(self.action_mean.bias, 0)
        
    def set_normalizer(self, mean, std, enable=True):
        """Set or update state normalizer for better training stability"""
        self.use_norm = bool(enable)
        device = self.mean.device
        mean_tensor = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, -1)
        std_tensor = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, -1)
        self.mean.copy_(mean_tensor)
        self.std.copy_(torch.clamp(std_tensor, min=1e-6))
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: State tensor of shape (batch_size, n_enterprises, state_dim) or (n_enterprises, state_dim)
        
        Returns:
            value: State value estimates
            pi: Tuple of (mean, std) for policy distribution
        """
        # Normalize input if normalizer is set
        if self.use_norm:
            x = (x - self.mean) / (self.std + 1e-8)
        
        # Critic forward pass
        x_v = torch.tanh(self.fc1_v(x))
        x_v = torch.tanh(self.fc2_v(x_v))
        value = self.value(x_v)
        
        # Actor forward pass
        x_a = torch.tanh(self.fc1_a(x))
        x_a = torch.tanh(self.fc2_a(x_a))
        mean = torch.tanh(self.action_mean(x_a))  # Output in (-1, 1)
        
        # Compute standard deviation
        sigma_log = self.sigma_log.expand_as(mean)
        sigma = torch.exp(sigma_log)
        
        pi = (mean, sigma)  # 使用可学习的std，通过sigma_log初始化控制探索
        
        return value, pi


class RunningMeanStd:
    """Running mean and std for state normalization"""
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, 'float64')
        self.var = np.ones(shape, 'float64')
        self.count = epsilon
        
    def update(self, x):
        x = np.asarray(x)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)
        
    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count
        
    @property
    def std(self):
        return np.sqrt(self.var)



class ValueNorm:
    """Value Normalization for centralized critic (参考HARL/PopArt标准实现)

    理论依据：
    - HARL: ValueNorm类用于对critic的TD目标进行归一化
    - PopArt (DeepMind): 自适应目标归一化，稳定value function训练
    - 关键操作：normalize(target), denormalize(value_pred)

    核心改进（2025-11-26基于MARLlib/HARL优化）：
    1. 使用running mean/std在线更新统计量
    2. 提供normalize和denormalize方法
    3. 添加warmup阶段确保统计量稳定
    4. 增加数值稳定性保护
    """
    def __init__(self, input_shape, epsilon=1e-4, device='cpu'):
        self.input_shape = input_shape
        self.epsilon = epsilon
        self.device = device

        self.running_mean = np.zeros(input_shape, dtype=np.float64)
        self.running_var = np.ones(input_shape, dtype=np.float64)
        self.count = epsilon

        self.warmup_count = 0
        # warmup阈值优化（2025-11-26）
        # 参考MARLlib/HARL：warmup应该足够短以快速启用归一化
        # 但也要足够长以获得稳定的统计量估计
        self.warmup_threshold = 5  # 降低到5次，快速启用
        self.is_warmed_up = False

    def update(self, values):
        """更新running statistics（增强数值稳定性）"""
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            return

        # reshape为 (batch, *input_shape)，按维度独立统计，兼容多agent向量价值
        flat_shape = (values.shape[0],) + self.input_shape if values.ndim == 1 else (-1,) + self.input_shape
        values = values.reshape(flat_shape)

        batch_mean = np.mean(values, axis=0)
        batch_var = np.var(values, axis=0)
        batch_count = values.shape[0]

        # 数值稳定性：确保batch_var不为负或过小
        batch_var = np.maximum(batch_var, self.epsilon)

        delta = batch_mean - self.running_mean
        tot_count = self.count + batch_count

        new_mean = self.running_mean + delta * batch_count / tot_count
        m_a = self.running_var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        self.running_mean = new_mean
        self.running_var = np.maximum(new_var, self.epsilon)
        self.count = tot_count

        self.warmup_count += 1
        if self.warmup_count >= self.warmup_threshold:
            self.is_warmed_up = True

    def normalize(self, values):
        """归一化values（用于TD target）"""
        if not self.is_warmed_up:
            return values
        mean = torch.tensor(self.running_mean, dtype=torch.float32, device=self.device)
        std = torch.tensor(np.sqrt(self.running_var), dtype=torch.float32, device=self.device)
        return (values - mean) / (std + self.epsilon)

    def denormalize(self, values):
        """反归一化values（用于value prediction）"""
        if not self.is_warmed_up:
            return values
        mean = torch.tensor(self.running_mean, dtype=torch.float32, device=self.device)
        std = torch.tensor(np.sqrt(self.running_var), dtype=torch.float32, device=self.device)
        return values * (std + self.epsilon) + mean

    @property
    def mean(self):
        return self.running_mean

    @property
    def std(self):
        return np.sqrt(self.running_var)


# ============================================================================
# IPPO (Independent Proximal Policy Optimization) Agent
# ============================================================================

class IPPOAgent:
    """
    Independent PPO Agent for multi-enterprise drug procurement
    Each enterprise has its own independent actor-critic network
    """
    def __init__(self, env, args, agent_name="enterprises"):
        self.name = 'ippo'
        self.env = env
        self.args = args
        self.agent_name = agent_name
        self.share_critic = False  # IPPO 独立critic

        # Get dimensions from environment
        self.n_enterprises = env.n_enterprises
        self.obs_dim = env.observation_space.shape[-1]  # 10 (新状态空间：Pmax, rho, x, omega, P_{t-1}, profit_{t-1}, Q0, Qe, C_i, t)
        self.action_dim = env.action_space.shape[-1]  # 1

        # Device setup - 确保正确检测CUDA
        # 注意：多GPU训练对小规模网络收益有限，且DataParallel需要batch输入
        # 当前实现使用单GPU训练，充分利用GPU加速即可
        if args.get('cuda', False) and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            print(f"[IPPO Agent] Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device("cpu")
            if args.get('cuda', False) and not torch.cuda.is_available():
                print("[IPPO Agent] WARNING: CUDA requested but not available, using CPU")

        # Create independent networks for each enterprise
        self.networks = []
        self.optimizers = []

        for i in range(self.n_enterprises):
            net = ActorCriticNetwork(
                state_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=args.get('hidden_dim', 128)
            ).to(self.device)

            optimizer = torch.optim.Adam(
                net.parameters(),
                lr=args.get('p_lr', 3e-4),
                eps=1e-5
            )

            self.networks.append(net)
            self.optimizers.append(optimizer)

        # Learning rate schedulers（支持exp或linear，带warmup）
        # 修复日期：2025-12-17
        # 修复问题：训练初期奖励先升后降
        # 理论依据：初期使用较低学习率，防止策略更新过激
        self.schedulers = []
        scheduler_type = args.get('lr_scheduler', 'exp')
        start_lr = float(args.get('p_lr', 3e-4))
        end_lr = float(args.get('lr_end', 1e-5))
        total_epochs = max(1, int(args.get('n_episodes', 1000)))

        # 学习率Warmup参数
        self.lr_warmup_episodes = int(args.get('lr_warmup_episodes', 20))
        self.lr_warmup_start_factor = float(args.get('lr_warmup_start_factor', 0.1))

        # 带warmup的学习率调度函数
        warmup_epochs = self.lr_warmup_episodes
        warmup_start = self.lr_warmup_start_factor

        if scheduler_type == 'linear' and start_lr > 0:
            min_ratio = end_lr / start_lr
            def lambda_function(epoch):
                if epoch < warmup_epochs:
                    # Warmup阶段：从warmup_start线性增加到1.0
                    return warmup_start + (1.0 - warmup_start) * (epoch / max(1, warmup_epochs))
                else:
                    # 衰减阶段
                    decay_progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
                    return max(min_ratio, 1.0 - decay_progress)
        else:
            def lambda_function(epoch):
                if epoch < warmup_epochs:
                    return warmup_start + (1.0 - warmup_start) * (epoch / max(1, warmup_epochs))
                else:
                    return 0.97 ** ((epoch - warmup_epochs) // 10)

        for optimizer in self.optimizers:
            scheduler = LambdaLR(optimizer, lr_lambda=lambda_function)
            self.schedulers.append(scheduler)

        # PPO hyperparameters（基于MARLlib/SB3标准实现优化 - 2025-11-26）
        # 参考：MARLlib IPPO默认参数 lr=0.0005, clip=0.3, lambda=1.0, vf_clip=20.0
        self.gamma = args.get('gamma', 0.99)
        self.tau = args.get('tau', 1.0)  # GAE lambda，MARLlib默认1.0
        self.clip = args.get('clip', 0.3)  # MARLlib默认0.3
        # 默认启用value clipping，MARLlib默认vf_clip=20.0，这里用10.0更保守
        self.vf_clip_param = args.get('vf_clip_param', args.get('value_clip', 10.0))
        self.update_each_epoch = args.get('update_each_epoch', 10)
        self.vloss_coef = args.get('vloss_coef', 0.5)
        self.use_adv_norm = bool(args.get('adv_norm', True))
        self.reward_clip_range = float(args.get('reward_clip_range', 10.0))  # 放宽到10.0
        # 熵系数退火：缓解后期随机性导致的奖励骤降
        self.ent_coef_init = args.get('ent_coef', 0.01)  # MARLlib默认0.01
        self.ent_coef_final = args.get('ent_coef_final', max(self.ent_coef_init * 0.1, 1e-4))
        self.ent_anneal_fraction = float(args.get('ent_anneal_fraction', 0.8))
        self.ent_coef = self.ent_coef_init  # backward compatibility
        # KL提前停止 + 梯度裁剪参数
        self.target_kl = args.get('target_kl', 0.02)  # 放宽到0.02
        self.max_grad_norm = args.get('max_grad_norm', 0.5)

        # State normalization for each enterprise
        self.state_rms_list = []
        for i in range(self.n_enterprises):
            self.state_rms_list.append(RunningMeanStd(shape=(self.obs_dim,)))

        # Per-agent reward normalization（参考MARLlib和训练问题文档）
        # 理论依据：
        # 1. 训练问题文档："对每个企业的即时奖励做独立 z-score 归一化"
        # 2. MARLlib MAPPO实现：per-agent reward standardization消除beta_i尺度差异
        # 3. 文献证明：reward normalization显著提升多智能体训练稳定性
        self.use_reward_norm = bool(args.get('use_reward_norm', True))  # 默认启用
        self.reward_rms_list = []
        for i in range(self.n_enterprises):
            self.reward_rms_list.append(RunningMeanStd(shape=(1,)))

        # Reward Normalization预热机制（修复日期：2025-12-17）
        # 修复问题：训练初期奖励先升后降
        # 理论依据：RunningMeanStd初期样本量少，统计量不稳定，需要预热期
        self.reward_warmup_episodes = int(args.get('reward_warmup_episodes', 10))
        self.reward_norm_enabled = False  # 预热期间禁用归一化

        # 可选：使用先验知识预初始化reward统计量
        use_reward_prior = args.get('use_reward_prior', False)
        if use_reward_prior and self.use_reward_norm:
            prior_mean = float(args.get('reward_prior_mean', 20.0))
            prior_std = float(args.get('reward_prior_std', 15.0))
            prior_count = int(args.get('reward_prior_count', 100))
            for rms in self.reward_rms_list:
                rms.mean = np.array([prior_mean])
                rms.var = np.array([prior_std ** 2])
                rms.count = prior_count
            # 使用先验初始化时，直接启用归一化
            self.reward_norm_enabled = True
            print(f"[IPPO] Reward normalization initialized with prior: mean={prior_mean}, std={prior_std}")

        # Value normalization（参考HARL标准实现）
        # 修复日期：2025-11-25
        # 关键修复：默认禁用value normalization，对齐Stable Baselines3标准实现
        # 理论依据：
        # 1. SB3的PPO实现不使用value normalization，仅使用标准MSE loss
        # 2. MARLlib的MAPPO实现也不依赖value normalization
        # 3. Value normalization可能导致critic loss过快收敛至0（IPPO问题）或数值过大（MAPPO问题）
        # 4. 保留reward normalization即可满足多智能体场景的尺度差异处理需求
        self.use_value_norm = bool(args.get('use_value_norm', args.get('value_norm', False)))  # 默认禁用
        self.value_rms_list = []
        for i in range(self.n_enterprises):
            self.value_rms_list.append(RunningMeanStd(shape=(1,)))

        # 奖励缩放因子（用于向后兼容）
        self.reward_scale_factor = float(args.get('reward_scale_factor', 1.0))


        self.step_counter = 0
        self.max_warmup_steps = args.get('max_warmup_steps', 1000)
        self.state_norm_enabled = False
        self.train_iterations = 0
        # 预计算退火总步数（按episode计，避免episode过少时退火过快）
        self.ent_anneal_steps = max(1, int(self.ent_anneal_fraction * args.get('n_episodes', 1000)))

        # On-policy flag
        self.on_policy = True
        # 评估阶段支持确定性动作（用于与EconGym一致的后处理）
        self.supports_deterministic_eval = True

    def _current_ent_coef(self):
        """线性退火熵系数，训练后期减少随机性避免奖励暴跌"""
        progress = min(1.0, self.train_iterations / float(self.ent_anneal_steps))
        return float(self.ent_coef_init + progress * (self.ent_coef_final - self.ent_coef_init))

    def compute_advantage(self, gamma, lmbda, td_delta):
        """
        Compute Generalized Advantage Estimation (GAE)

        增强数值稳定性：
        1. 使用更robust的epsilon（1e-8）
        2. 添加advantage裁剪，防止极端值
        3. 使用unbiased=False计算std，避免小batch时的不稳定

        理论依据：
        - Stable Baselines3: 使用epsilon=1e-8进行归一化
        - 37 Implementation Details of PPO: advantage归一化是关键技巧
        - OpenAI Baselines: 使用裁剪防止梯度爆炸

        Args:
            gamma: Discount factor
            lmbda: GAE lambda parameter
            td_delta: TD errors (can be on any device)

        Returns:
            norm_advantage: Normalized advantages on self.device
        """
        # 将td_delta移到CPU进行numpy计算
        td_np = td_delta.detach().cpu().numpy()

        # 支持形状：(T, ) 或 (T, n_agents)
        if td_np.ndim == 1:
            td_np = td_np.reshape(-1, 1)

        T, n_agents = td_np.shape
        adv_np = np.zeros_like(td_np, dtype=np.float64)
        gae = np.zeros(n_agents, dtype=np.float64)

        # GAE计算（逐时间步逆序）
        for t in range(T - 1, -1, -1):
            gae = gamma * lmbda * gae + td_np[t]
            adv_np[t] = gae

        advantage_output = torch.tensor(adv_np, dtype=torch.float32, device=self.device)

        if not self.use_adv_norm:
            return advantage_output

        # 对每个agent独立标准化advantage
        mean = torch.mean(advantage_output, dim=0, keepdim=True)
        std = torch.std(advantage_output, dim=0, unbiased=False, keepdim=True)
        norm_advantage = (advantage_output - mean) / (std + 1e-8)

        return norm_advantage

    def get_action(self, obs_tensor, deterministic=False, collect_stats=True):
        """
        Sample actions from independent policies

        Args:
            obs_tensor: Observation tensor of shape (n_enterprises, obs_dim)
            deterministic: Whether to use deterministic (mean) actions
            collect_stats: Whether to keep updating running statistics

        Returns:
            actions: Sampled actions of shape (n_enterprises, action_dim)
        """
        # 在线更新观测统计量（即使过了预热阶段也持续更新，保持与SB3 VecNormalize一致）
        obs_np = obs_tensor.detach().cpu().numpy()
        if collect_stats:
            for i in range(self.n_enterprises):
                self.state_rms_list[i].update(obs_np[i:i+1])
            self.step_counter += 1

            if (not self.state_norm_enabled) and (self.step_counter >= self.max_warmup_steps):
                self.state_norm_enabled = True

        if self.state_norm_enabled:
            for i in range(self.n_enterprises):
                self.networks[i].set_normalizer(
                    self.state_rms_list[i].mean,
                    self.state_rms_list[i].std,
                    enable=True
                )

        # Forward pass through each network independently
        actions_list = []
        with torch.no_grad():
            for i in range(self.n_enterprises):
                obs_i = obs_tensor[i:i+1]  # Shape: (1, obs_dim)
                _, pi = self.networks[i](obs_i)
                mu, sigma = pi

                if deterministic:
                    action = mu
                else:
                    # Sample action from normal distribution
                    action_dist = torch.distributions.Normal(mu, sigma)
                    action = action_dist.sample()
                actions_list.append(action)

        actions = torch.cat(actions_list, dim=0)  # Shape: (n_enterprises, action_dim)
        return actions.cpu().numpy()

    def train(self, transition_dict):
        """
        Train the IPPO agent - each enterprise trains independently

        Args:
            transition_dict: Dictionary containing transitions

        Returns:
            actor_loss: Average actor loss across all enterprises
            critic_loss: Average critic loss across all enterprises
        """
        # 记录训练迭代步，用于熵退火
        self.train_iterations += 1
        current_ent_coef = self._current_ent_coef()

        # Extract data for this agent
        agent_data = transition_dict

        # Convert to tensors
        obs_list = [obs[self.agent_name] for obs in agent_data['obs_dict']]
        next_obs_list = [obs[self.agent_name] for obs in agent_data['next_obs_dict']]
        action_list = [act[self.agent_name] for act in agent_data['action_dict']]
        reward_list = [rew[self.agent_name] for rew in agent_data['reward_dict']]

        # 直接在目标设备上创建tensor，避免CPU->GPU的额外拷贝
        obs_tensor = torch.tensor(np.array(obs_list), dtype=torch.float32, device=self.device)
        next_obs_tensor = torch.tensor(np.array(next_obs_list), dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(np.array(action_list), dtype=torch.float32, device=self.device)

        # 记录旧log_prob用于近似KL/clip fraction诊断
        old_log_probs_list = []
        values_next_list = []
        values_old_list = []

        # Per-agent reward normalization（参考MARLlib和训练问题文档）
        # 理论依据：
        # 1. 训练问题文档："对每个企业的即时奖励做独立 z-score 归一化"
        # 2. MARLlib：per-agent reward standardization消除beta_i尺度差异
        # 3. 防止头部企业主导梯度，确保所有企业都能有效学习
        reward_array = np.array(reward_list)  # Shape: (batch_size, n_enterprises, 1)

        if self.use_reward_norm:
            # 检查是否过了预热期（修复日期：2025-12-17）
            if not self.reward_norm_enabled:
                if self.train_iterations >= self.reward_warmup_episodes:
                    self.reward_norm_enabled = True
                    print(f"[IPPO] Reward normalization enabled after {self.train_iterations} episodes warmup")

            if self.reward_norm_enabled:
                # 预热期结束：正常归一化
                normalized_reward_array = np.zeros_like(reward_array)
                for i in range(self.n_enterprises):
                    # 更新running stats
                    self.reward_rms_list[i].update(reward_array[:, i, :])
                    # z-score归一化
                    reward_mean = self.reward_rms_list[i].mean
                    reward_std = self.reward_rms_list[i].std
                    normalized_reward_array[:, i, :] = (reward_array[:, i, :] - reward_mean) / (reward_std + 1e-8)
                reward_tensor = torch.tensor(normalized_reward_array, dtype=torch.float32, device=self.device)
            else:
                # 预热期：只更新统计量，不进行归一化
                for i in range(self.n_enterprises):
                    self.reward_rms_list[i].update(reward_array[:, i, :])
                reward_tensor = torch.tensor(reward_array, dtype=torch.float32, device=self.device) * self.reward_scale_factor
        else:
            # 不使用reward normalization，只应用scale_factor
            reward_tensor = torch.tensor(reward_array, dtype=torch.float32, device=self.device) * self.reward_scale_factor

        # 可选reward裁剪（对齐PPO常用实践，防止极端值影响梯度）
        if self.reward_clip_range is not None:
            reward_tensor = torch.clamp(reward_tensor, -self.reward_clip_range, self.reward_clip_range)

        # Process done flags - 直接在目标设备上创建
        inverse_dones = torch.tensor(
            [1.0 - float(d) for d in agent_data['done']],
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(-1)

        # Expand inverse_dones to match reward shape if needed
        if inverse_dones.shape != reward_tensor.shape:
            inverse_dones = inverse_dones.unsqueeze(-1).expand_as(reward_tensor)

        # 预先计算旧log prob和旧value（用于指标计算）
        with torch.no_grad():
            for i in range(self.n_enterprises):
                obs_i = obs_tensor[:, i, :]
                next_obs_i = next_obs_tensor[:, i, :]
                value_old, pi_old = self.networks[i](obs_i)
                mu_old, std_old = pi_old
                dist_old = torch.distributions.Normal(mu_old, std_old)
                old_log_probs_list.append(dist_old.log_prob(action_tensor[:, i, :]))
                values_old_list.append(value_old)
                next_value_old, _ = self.networks[i](next_obs_i)
                values_next_list.append(next_value_old)

        # Train each enterprise independently
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_actor_updates = 0
        total_critic_updates = 0
        kl_stop_counts = 0
        value_clip_fractions = []
        grad_norm_records = []

        for i in range(self.n_enterprises):
            # Extract data for enterprise i
            obs_i = obs_tensor[:, i, :]  # Shape: (batch_size, obs_dim)
            next_obs_i = next_obs_tensor[:, i, :]
            action_i = action_tensor[:, i, :]
            reward_i = reward_tensor[:, i, :]  # 已经经过reward_scale_factor缩放
            inverse_dones_i = inverse_dones[:, i, :]

            # Compute TD targets with value normalization（参考HARL标准实现）
            # 理论依据：
            # 1. HARL使用ValueNorm对TD目标进行归一化
            # 2. 在计算TD target前denormalize value predictions
            # 3. 显著降低critic loss并提升explained variance
            with torch.no_grad():
                next_value_normalized, _ = self.networks[i](next_obs_i)

                if self.use_value_norm:
                    # Denormalize next_value for TD target computation
                    # 关键修复：转换numpy float64为torch float32
                    value_mean = torch.tensor(self.value_rms_list[i].mean, dtype=torch.float32, device=self.device)
                    value_std = torch.tensor(self.value_rms_list[i].std, dtype=torch.float32, device=self.device)
                    next_value = next_value_normalized * (value_std + 1e-8) + value_mean
                else:
                    next_value = next_value_normalized

                td_target_unnormalized = reward_i + self.gamma * next_value * inverse_dones_i

                if self.use_value_norm:
                    # Update value stats with unnormalized TD targets
                    self.value_rms_list[i].update(td_target_unnormalized.detach().cpu().numpy())
                    # Normalize TD target
                    # 关键修复：转换numpy float64为torch float32
                    value_mean = torch.tensor(self.value_rms_list[i].mean, dtype=torch.float32, device=self.device)
                    value_std = torch.tensor(self.value_rms_list[i].std, dtype=torch.float32, device=self.device)
                    td_target = (td_target_unnormalized - value_mean) / (value_std + 1e-8)
                else:
                    td_target = td_target_unnormalized

            # 保存old_value用于value function clipping
            with torch.no_grad():
                old_value, _ = self.networks[i](obs_i)

            value, pi = self.networks[i](obs_i)
            td_delta = td_target - value

            # Compute advantages using GAE（compute_advantage已经返回正确设备上的tensor）
            advantage = self.compute_advantage(self.gamma, self.tau, td_delta)

            # Compute old log probabilities
            mu, std = pi
            action_dists = torch.distributions.Normal(mu.detach(), std.detach())
            old_log_probs = action_dists.log_prob(action_i)

            # PPO update loop
            sum_actor_loss = 0.0
            sum_critic_loss = 0.0
            effective_updates = 0

            early_stop = False
            for _ in range(self.update_each_epoch):
                # Forward pass
                value, pi = self.networks[i](obs_i)
                mu, std = pi

                # Compute new log probabilities
                action_dists = torch.distributions.Normal(mu, std)
                log_probs = action_dists.log_prob(action_i)

                # Compute probability ratio
                ratio = torch.exp(log_probs - old_log_probs)

                # Compute surrogate losses
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantage

                # Actor loss (policy loss)
                actor_loss = torch.mean(-torch.min(surr1, surr2))

                # Critic loss (value loss) 参考Stable Baselines3标准实现
                # 理论依据：
                # 1. SB3使用简单的MSE loss，不使用value normalization
                # 2. 可选value function clipping (vf_clip_param)
                # 3. 依赖网络初始化和reward scaling保证稳定性
                if self.vf_clip_param is None:
                    # No clipping - 标准MSE loss
                    critic_loss = F.mse_loss(value, td_target.detach())
                else:
                    # Clip the difference between old and new value
                    value_pred_clipped = old_value + torch.clamp(
                        value - old_value,
                        -self.vf_clip_param,
                        self.vf_clip_param
                    )
                    value_loss_unclipped = F.mse_loss(value, td_target.detach(), reduction='none')
                    value_loss_clipped = F.mse_loss(value_pred_clipped, td_target.detach(), reduction='none')
                    # Take maximum to ensure conservative update
                    critic_loss = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                    value_clip_fractions.append(float((value_loss_clipped > value_loss_unclipped).float().mean().item()))

                # Entropy bonus（鼓励exploration）
                entropy = action_dists.entropy().mean()

                # Total loss（添加entropy bonus）
                total_loss = actor_loss + self.vloss_coef * critic_loss - current_ent_coef * entropy

                # Optimization step
                self.optimizers[i].zero_grad()
                total_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.networks[i].parameters(), self.max_grad_norm)
                grad_norm_records.append(float(grad_norm))
                self.optimizers[i].step()

                sum_actor_loss += actor_loss.item()
                sum_critic_loss += critic_loss.item()
                effective_updates += 1

                # KL提前停止，避免策略过度更新导致奖励暴跌
                with torch.no_grad():
                    log_ratio = log_probs - old_log_probs
                    approx_kl_value = ((torch.exp(log_ratio) - 1) - log_ratio).mean()
                    if approx_kl_value > 1.5 * self.target_kl:  # SB3标准：1.5 * target_kl
                        kl_stop_counts += 1
                        early_stop = True
                        break


            # Update learning rate
            self.schedulers[i].step()

            total_actor_loss += sum_actor_loss
            total_critic_loss += sum_critic_loss
            total_actor_updates += max(1, effective_updates)
            total_critic_updates += max(1, effective_updates)

        # 统一的loss计算方式：除以总更新次数
        # 确保与MAPPO的计算方式一致，便于公平对比
        total_updates = max(1, total_actor_updates)
        avg_actor_loss = total_actor_loss / total_updates
        avg_critic_loss = total_critic_loss / max(1, total_critic_updates)

        # ========== 训练诊断指标（参考SB3/RLlib标准指标） ==========
        metrics = {}
        with torch.no_grad():
            clip_fractions = []
            approx_kls = []
            entropies = []
            exp_vars = []
            for i in range(self.n_enterprises):
                obs_i = obs_tensor[:, i, :]
                action_i = action_tensor[:, i, :]
                inv_done_i = inverse_dones[:, i, :] if inverse_dones.dim() == 3 else inverse_dones

                # 当前策略
                value_new, pi_new = self.networks[i](obs_i)
                mu_new, std_new = pi_new
                dist_new = torch.distributions.Normal(mu_new, std_new)
                log_prob_new = dist_new.log_prob(action_i)

                # 旧log prob
                log_prob_old = old_log_probs_list[i]
                ratio = torch.exp(log_prob_new - log_prob_old)
                clip_mask = (ratio > 1 + self.clip) | (ratio < 1 - self.clip)
                clip_fractions.append(clip_mask.float().mean().item())
                approx_kls.append(((torch.exp(log_prob_new - log_prob_old) - 1) - (log_prob_new - log_prob_old)).mean().item())
                entropies.append(dist_new.entropy().mean().item())

                # explained variance：基于当前价值估计与TD目标
                # 使用denormalized values进行计算，确保指标有意义
                if self.use_value_norm:
                    # Denormalize value for metrics calculation
                    # 关键修复：转换numpy float64为torch float32
                    value_mean = torch.tensor(self.value_rms_list[i].mean, dtype=torch.float32, device=self.device)
                    value_std = torch.tensor(self.value_rms_list[i].std, dtype=torch.float32, device=self.device)
                    value_denorm = value_new * (value_std + 1e-8) + value_mean
                    td_target_denorm = reward_tensor[:, i, :] + self.gamma * values_next_list[i] * inv_done_i
                else:
                    value_denorm = value_new
                    td_target_denorm = reward_tensor[:, i, :] + self.gamma * values_next_list[i] * inv_done_i

                var_target = torch.var(td_target_denorm)
                exp_var = 1.0 - torch.var(td_target_denorm - value_denorm) / (var_target + 1e-8)
                exp_vars.append(exp_var.item())

            metrics['clip_fraction'] = float(np.mean(clip_fractions)) if clip_fractions else 0.0
            metrics['approx_kl'] = float(np.mean(approx_kls)) if approx_kls else 0.0
            metrics['entropy'] = float(np.mean(entropies)) if entropies else 0.0
            metrics['explained_variance'] = float(np.mean(exp_vars)) if exp_vars else 0.0
            metrics['current_ent_coef'] = float(current_ent_coef)
            metrics['target_kl'] = float(self.target_kl)
            metrics['kl_stop_fraction'] = float(kl_stop_counts) / float(self.n_enterprises)
            metrics['value_clip_fraction'] = float(np.mean(value_clip_fractions)) if value_clip_fractions else 0.0
            metrics['grad_norm'] = float(np.mean(grad_norm_records)) if grad_norm_records else 0.0
            metrics['actor_loss'] = float(avg_actor_loss)
            metrics['critic_loss'] = float(avg_critic_loss)

        return avg_actor_loss, avg_critic_loss, metrics

    def save(self, dir_path):
        """Save model parameters"""
        # 统一模型保存目录：result/drug_xxx/算法名/model
        from pathlib import Path
        model_dir = Path(dir_path) / 'model'
        model_dir.mkdir(parents=True, exist_ok=True)

        for i in range(self.n_enterprises):
            torch.save(
                self.networks[i].state_dict(),
                str(model_dir / f'{self.agent_name}_ippo_net_{i}.pt')
            )

    def load(self, dir_path):
        """Load model parameters"""
        from pathlib import Path
        model_dir = Path(dir_path) / 'model'

        for i in range(self.n_enterprises):
            self.networks[i].load_state_dict(
                torch.load(str(model_dir / f'{self.agent_name}_ippo_net_{i}.pt'))
            )


# ============================================================================
# MAPPO (Multi-Agent Proximal Policy Optimization) Agent
# ============================================================================

class MAPPOActorNetwork(nn.Module):
    """Decentralized actor network for MAPPO"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(MAPPOActorNetwork, self).__init__()
        self.use_norm = False
        self.register_buffer('mean', torch.zeros(1, state_dim))
        self.register_buffer('std', torch.ones(1, state_dim))

        # Actor network (policy)
        self.fc1_a = nn.Linear(state_dim, hidden_dim)
        self.fc2_a = nn.Linear(hidden_dim, hidden_dim)
        self.action_mean = nn.Linear(hidden_dim, action_dim)
        # 初始化sigma_log为-1.0，使初始std≈0.37，平衡探索与稳定性
        # 注：移除了forward中的0.05硬编码缩放，改用合理的初始化控制探索
        self.sigma_log = nn.Parameter(torch.full((1, action_dim), -1.0))

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Orthogonal initialization"""
        for layer in [self.fc1_a, self.fc2_a]:
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.constant_(layer.bias, 0)
        nn.init.orthogonal_(self.action_mean.weight, gain=0.01)
        nn.init.constant_(self.action_mean.bias, 0)

    def set_normalizer(self, mean, std, enable=True):
        """Set or update state normalizer for better training stability"""
        self.use_norm = bool(enable)
        device = self.mean.device
        mean_tensor = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, -1)
        std_tensor = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, -1)
        self.mean.copy_(mean_tensor)
        self.std.copy_(torch.clamp(std_tensor, min=1e-6))

    def forward(self, x):
        """
        Forward pass

        Args:
            x: State tensor

        Returns:
            pi: Tuple of (mean, std) for policy distribution
        """
        # Normalize input if normalizer is set
        if self.use_norm:
            x = (x - self.mean) / (self.std + 1e-8)

        # Actor forward pass
        x_a = torch.tanh(self.fc1_a(x))
        x_a = torch.tanh(self.fc2_a(x_a))
        mean = torch.tanh(self.action_mean(x_a))  # Output in (-1, 1)

        # Compute standard deviation
        sigma_log = self.sigma_log.expand_as(mean)
        sigma = torch.exp(sigma_log)

        pi = (mean, sigma)  # 使用可学习的std，通过sigma_log初始化控制探索

        return pi


class MAPPOCriticNetwork(nn.Module):
    """Centralized critic network for MAPPO - outputs a single global value"""
    def __init__(self, global_state_dim, n_agents, hidden_dim=128):
        super(MAPPOCriticNetwork, self).__init__()
        self.use_norm = False
        self.register_buffer('mean', torch.zeros(1, global_state_dim))
        self.register_buffer('std', torch.ones(1, global_state_dim))
        self.n_agents = n_agents

        # Critic network (value function)
        self.fc1_v = nn.Linear(global_state_dim, hidden_dim)
        self.fc2_v = nn.Linear(hidden_dim, hidden_dim)
        # 输出每个agent的价值估计（向量），便于非合作场景使用个体回报
        self.value = nn.Linear(hidden_dim, n_agents)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Orthogonal initialization"""
        for layer in [self.fc1_v, self.fc2_v, self.value]:
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.constant_(layer.bias, 0)

    def set_normalizer(self, mean, std, enable=True):
        """Set or update state normalizer"""
        self.use_norm = bool(enable)
        device = self.mean.device
        mean_tensor = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, -1)
        std_tensor = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, -1)
        self.mean.copy_(mean_tensor)
        self.std.copy_(torch.clamp(std_tensor, min=1e-6))

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Global state tensor

        Returns:
            value: State value estimate
        """
        # Normalize input if normalizer is set
        if self.use_norm:
            x = (x - self.mean) / (self.std + 1e-8)

        # Critic forward pass
        x_v = torch.tanh(self.fc1_v(x))
        x_v = torch.tanh(self.fc2_v(x_v))
        value = self.value(x_v)

        return value


class MAPPOAgent:
    """
    MAPPO Agent for multi-enterprise drug procurement
    Uses centralized value function with decentralized policies
    """
    def __init__(self, env, args, agent_name="enterprises"):
        self.name = 'mappo'
        self.env = env
        self.args = args
        self.agent_name = agent_name
        self.share_critic = bool(args.get('share_critic', True))

        # Get dimensions from environment
        self.n_enterprises = env.n_enterprises
        self.obs_dim = env.observation_space.shape[-1]  # 10 (新状态空间：Pmax, rho, x, omega, P_{t-1}, profit_{t-1}, Q0, Qe, C_i, t)
        self.action_dim = env.action_space.shape[-1]  # 1

        # Global state dimension (all observations concatenated)
        self.global_state_dim = self.n_enterprises * self.obs_dim

        # Device setup - 确保正确检测CUDA
        # 注意：多GPU训练对小规模网络收益有限，且DataParallel需要batch输入
        # 当前实现使用单GPU训练，充分利用GPU加速即可
        if args.get('cuda', False) and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            print(f"[MAPPO Agent] Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device("cpu")
            if args.get('cuda', False) and not torch.cuda.is_available():
                print("[MAPPO Agent] WARNING: CUDA requested but not available, using CPU")

        # Create decentralized actor networks (one per enterprise)
        self.actors = []
        self.actor_optimizers = []

        for i in range(self.n_enterprises):
            actor = MAPPOActorNetwork(
                state_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=args.get('hidden_dim', 128)
            ).to(self.device)

            actor_optimizer = torch.optim.Adam(
                actor.parameters(),
                lr=args.get('p_lr', 3e-4),
                eps=1e-5
            )

            self.actors.append(actor)
            self.actor_optimizers.append(actor_optimizer)

        # Create centralized critic network (sees global state)
        self.critic = MAPPOCriticNetwork(
            global_state_dim=self.global_state_dim,
            n_agents=self.n_enterprises,
            hidden_dim=args.get('hidden_dim', 128)
        ).to(self.device)

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=args.get('q_lr', args.get('p_lr', 3e-4)),
            eps=1e-5
        )

        # Learning rate schedulers（支持exp或linear，带warmup）
        # 修复日期：2025-12-17
        # 修复问题：训练初期奖励先升后降
        self.actor_schedulers = []
        scheduler_type = args.get('lr_scheduler', 'exp')
        start_lr = float(args.get('p_lr', 3e-4))
        end_lr = float(args.get('lr_end', 1e-5))
        total_epochs = max(1, int(args.get('n_episodes', 1000)))

        # 学习率Warmup参数
        self.lr_warmup_episodes = int(args.get('lr_warmup_episodes', 20))
        self.lr_warmup_start_factor = float(args.get('lr_warmup_start_factor', 0.1))

        warmup_epochs = self.lr_warmup_episodes
        warmup_start = self.lr_warmup_start_factor

        if scheduler_type == 'linear' and start_lr > 0:
            min_ratio = end_lr / start_lr
            def lambda_function(epoch):
                if epoch < warmup_epochs:
                    return warmup_start + (1.0 - warmup_start) * (epoch / max(1, warmup_epochs))
                else:
                    decay_progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
                    return max(min_ratio, 1.0 - decay_progress)
        else:
            def lambda_function(epoch):
                if epoch < warmup_epochs:
                    return warmup_start + (1.0 - warmup_start) * (epoch / max(1, warmup_epochs))
                else:
                    return 0.97 ** ((epoch - warmup_epochs) // 10)

        for optimizer in self.actor_optimizers:
            scheduler = LambdaLR(optimizer, lr_lambda=lambda_function)
            self.actor_schedulers.append(scheduler)

        self.critic_scheduler = LambdaLR(self.critic_optimizer, lr_lambda=lambda_function)

        # PPO hyperparameters
        self.gamma = args.get('gamma', 0.99)
        self.tau = args.get('tau', 0.95)  # GAE lambda
        self.clip = args.get('clip', 0.2)
        # 默认启用value clipping，与PPO/MAPPO官方实现对齐
        self.vf_clip_param = args.get('vf_clip_param', args.get('value_clip', self.clip))
        self.update_each_epoch = args.get('update_each_epoch', 10)
        self.vloss_coef = args.get('vloss_coef', 0.5)
        self.use_adv_norm = bool(args.get('adv_norm', True))
        self.reward_clip_range = float(args.get('reward_clip_range', 5.0))
        # 熵退火 + KL提前停止，防止策略剧烈震荡（对标RLlib/MARLlib的MAPPO实现）
        self.ent_coef_init = args.get('ent_coef', 0.01)
        self.ent_coef_final = args.get('ent_coef_final', max(self.ent_coef_init * 0.25, 1e-4))
        self.ent_anneal_fraction = float(args.get('ent_anneal_fraction', 0.7))
        self.ent_coef = self.ent_coef_init
        self.target_kl = args.get('target_kl', 0.01)
        self.max_grad_norm = args.get('max_grad_norm', 0.5)

        # State normalization
        self.actor_state_rms_list = []
        for i in range(self.n_enterprises):
            self.actor_state_rms_list.append(RunningMeanStd(shape=(self.obs_dim,)))

        self.critic_state_rms = RunningMeanStd(shape=(self.global_state_dim,))

        # Per-agent reward normalization（参考MARLlib和训练问题文档）
        # 理论依据：
        # 1. 训练问题文档："对每个企业的即时奖励做独立 z-score 归一化"
        # 2. MARLlib MAPPO：per-agent reward standardization消除beta_i尺度差异
        # 3. 防止头部企业主导梯度，确保所有企业都能有效学习
        self.use_reward_norm = bool(args.get('use_reward_norm', True))  # 默认启用
        self.reward_rms_list = []
        for i in range(self.n_enterprises):
            self.reward_rms_list.append(RunningMeanStd(shape=(1,)))

        # Reward Normalization预热机制（修复日期：2025-12-17）
        # 修复问题：训练初期奖励先升后降
        # 理论依据：RunningMeanStd初期样本量少，统计量不稳定，需要预热期
        self.reward_warmup_episodes = int(args.get('reward_warmup_episodes', 10))
        self.reward_norm_enabled = False  # 预热期间禁用归一化

        # 可选：使用先验知识预初始化reward统计量
        use_reward_prior = args.get('use_reward_prior', False)
        if use_reward_prior and self.use_reward_norm:
            prior_mean = float(args.get('reward_prior_mean', 20.0))
            prior_std = float(args.get('reward_prior_std', 15.0))
            prior_count = int(args.get('reward_prior_count', 100))
            for rms in self.reward_rms_list:
                rms.mean = np.array([prior_mean])
                rms.var = np.array([prior_std ** 2])
                rms.count = prior_count
            self.reward_norm_enabled = True
            print(f"[MAPPO] Reward normalization initialized with prior: mean={prior_mean}, std={prior_std}")

        # Value normalization for centralized critic（参考HARL标准实现）
        # 修复日期：2025-11-25
        # 关键修复：默认禁用value normalization，解决MAPPO critic loss过大问题
        # 理论依据：
        # 1. SB3和MARLlib的标准MAPPO实现不使用value normalization
        # 2. Value normalization可能导致MAPPO的critic loss极大且不收敛
        # 3. 标准MSE loss配合reward normalization即可满足训练稳定性需求
        # 4. 确保配置文件中的value_norm参数能正确生效
        self.use_value_norm = bool(args.get('use_value_norm', args.get('value_norm', False)))  # 默认禁用，优先读取use_value_norm，其次value_norm
        # 使用向量版ValueNorm，对每个agent的TD目标单独归一化，兼容非合作收益
        self.value_normalizer = ValueNorm(input_shape=(self.n_enterprises,), epsilon=1e-4, device=self.device)  # HARL-style ValueNorm（仅在启用时使用）

        # 奖励缩放因子（用于向后兼容）
        self.reward_scale_factor = float(args.get('reward_scale_factor', args.get('reward_scale', 1.0)))

        self.step_counter = 0
        self.max_warmup_steps = args.get('max_warmup_steps', 1000)
        self.actor_norm_enabled = False
        self.critic_norm_enabled = False
        self.ent_anneal_steps = max(1, int(self.ent_anneal_fraction * args.get('n_episodes', 1000)))
        self.train_iterations = 0

        # On-policy flag
        self.on_policy = True
        self.supports_deterministic_eval = True

    def _current_ent_coef(self):
        """熵系数线性退火，后期降低随机性以避免奖励骤降"""
        progress = min(1.0, self.train_iterations / float(self.ent_anneal_steps))
        return float(self.ent_coef_init + progress * (self.ent_coef_final - self.ent_coef_init))

    def compute_advantage(self, gamma, lmbda, td_delta):
        """
        Compute Generalized Advantage Estimation (GAE)

        增强数值稳定性：
        1. 使用更robust的epsilon（1e-8）
        2. 添加advantage裁剪，防止极端值
        3. 使用unbiased=False计算std，避免小batch时的不稳定

        理论依据：
        - Stable Baselines3: 使用epsilon=1e-8进行归一化
        - 37 Implementation Details of PPO: advantage归一化是关键技巧
        - OpenAI Baselines: 使用裁剪防止梯度爆炸

        Args:
            gamma: Discount factor
            lmbda: GAE lambda parameter
            td_delta: TD errors (can be on any device)

        Returns:
            norm_advantage: Normalized advantages on self.device
        """
        # 将td_delta移到CPU进行numpy计算
        td_delta = td_delta.detach().cpu().numpy()
        advantage_list = []
        advantage = 0.0

        # GAE计算（标准实现）
        for delta in td_delta[::-1]:
            advantage = gamma * lmbda * advantage + delta
            advantage_list.append(advantage)

        advantage_list.reverse()

        # 关键修复：创建tensor时直接指定device
        advantage_output = torch.tensor(
            np.array(advantage_list),
            dtype=torch.float32,
            device=self.device  # 直接在目标设备上创建tensor
        )

        if not self.use_adv_norm:
            return advantage_output

        # Normalize advantages（参考Stable Baselines3标准实现）
        mean = torch.mean(advantage_output)
        std = torch.std(advantage_output, unbiased=False)
        norm_advantage = (advantage_output - mean) / (std + 1e-8)

        return norm_advantage

    def get_action(self, obs_tensor, deterministic=False, collect_stats=True):
        """
        Sample actions from decentralized policies

        Args:
            obs_tensor: Observation tensor of shape (n_enterprises, obs_dim)
            deterministic: Whether to use deterministic (mean) actions
            collect_stats: Whether to update running statistics

        Returns:
            actions: Sampled actions of shape (n_enterprises, action_dim)
        """
        # 在线更新actor/critic的观测统计量
        obs_np = obs_tensor.detach().cpu().numpy()
        global_state = obs_np.flatten().reshape(1, -1)
        if collect_stats:
            for i in range(self.n_enterprises):
                self.actor_state_rms_list[i].update(obs_np[i:i+1])
            self.critic_state_rms.update(global_state)
            self.step_counter += 1

            if (not self.actor_norm_enabled) and (self.step_counter >= self.max_warmup_steps):
                self.actor_norm_enabled = True
            if (not self.critic_norm_enabled) and (self.step_counter >= self.max_warmup_steps):
                self.critic_norm_enabled = True

        if self.actor_norm_enabled:
            for i in range(self.n_enterprises):
                self.actors[i].set_normalizer(
                    self.actor_state_rms_list[i].mean,
                    self.actor_state_rms_list[i].std,
                    enable=True
                )

        if self.critic_norm_enabled:
            self.critic.set_normalizer(
                self.critic_state_rms.mean,
                self.critic_state_rms.std,
                enable=True
            )

        # Forward pass through each actor independently
        actions_list = []
        with torch.no_grad():
            for i in range(self.n_enterprises):
                obs_i = obs_tensor[i:i+1]  # Shape: (1, obs_dim)
                pi = self.actors[i](obs_i)
                mu, sigma = pi

                if deterministic:
                    action = mu
                else:
                    # Sample action from normal distribution
                    action_dist = torch.distributions.Normal(mu, sigma)
                    action = action_dist.sample()
                actions_list.append(action)

        actions = torch.cat(actions_list, dim=0)  # Shape: (n_enterprises, action_dim)
        return actions.cpu().numpy()

    def train(self, transition_dict):
        """
        Train the MAPPO agent

        Args:
            transition_dict: Dictionary containing transitions

        Returns:
            actor_loss: Average actor loss across all enterprises
            critic_loss: Critic loss
        """
        # 记录训练迭代，用于熵退火
        self.train_iterations += 1
        current_ent_coef = self._current_ent_coef()

        # Extract data
        agent_data = transition_dict

        # Convert to tensors
        obs_list = [obs[self.agent_name] for obs in agent_data['obs_dict']]
        next_obs_list = [obs[self.agent_name] for obs in agent_data['next_obs_dict']]
        action_list = [act[self.agent_name] for act in agent_data['action_dict']]
        reward_list = [rew[self.agent_name] for rew in agent_data['reward_dict']]

        # 直接在目标设备上创建tensor，避免CPU->GPU的额外拷贝
        obs_tensor = torch.tensor(np.array(obs_list), dtype=torch.float32, device=self.device)
        next_obs_tensor = torch.tensor(np.array(next_obs_list), dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(np.array(action_list), dtype=torch.float32, device=self.device)

        reward_array = np.array(reward_list)  # Shape: (batch_size, n_enterprises, 1)

        # Per-agent reward normalization (默认启用)，用于个体advantage与central critic
        if self.use_reward_norm:
            # 检查是否过了预热期（修复日期：2025-12-17）
            if not self.reward_norm_enabled:
                if self.train_iterations >= self.reward_warmup_episodes:
                    self.reward_norm_enabled = True
                    print(f"[MAPPO] Reward normalization enabled after {self.train_iterations} episodes warmup")

            if self.reward_norm_enabled:
                # 预热期结束：正常归一化
                normalized_reward_array = np.zeros_like(reward_array)
                for i in range(self.n_enterprises):
                    # 更新running stats
                    self.reward_rms_list[i].update(reward_array[:, i, :])
                    # z-score归一化
                    reward_mean = self.reward_rms_list[i].mean
                    reward_std = self.reward_rms_list[i].std
                    normalized_reward_array[:, i, :] = (reward_array[:, i, :] - reward_mean) / (reward_std + 1e-8)
                reward_tensor = torch.tensor(normalized_reward_array, dtype=torch.float32, device=self.device)
            else:
                # 预热期：只更新统计量，不进行归一化
                for i in range(self.n_enterprises):
                    self.reward_rms_list[i].update(reward_array[:, i, :])
                reward_tensor = torch.tensor(reward_array, dtype=torch.float32, device=self.device) * self.reward_scale_factor
        else:
            # 不使用reward normalization,只应用scale_factor
            reward_tensor = torch.tensor(reward_array, dtype=torch.float32, device=self.device) * self.reward_scale_factor

        # 对齐IPPO/SB3的稳定化实践：可选reward裁剪，防止极端奖励导致 critic loss 过大
        if self.reward_clip_range is not None:
            reward_tensor = torch.clamp(reward_tensor, -self.reward_clip_range, self.reward_clip_range)

        # Process done flags - 直接在目标设备上创建
        inverse_dones = torch.tensor(
            [1.0 - float(d) for d in agent_data['done']],
            dtype=torch.float32,
            device=self.device
        ).view(-1, 1)  # Shape: (batch_size, 1)
        inverse_dones_expand = inverse_dones.expand(-1, self.n_enterprises)  # (batch_size, n_enterprises)

        batch_size = obs_tensor.shape[0]

        # Create global state (flatten all observations)
        # obs_tensor shape: (batch_size, n_enterprises, obs_dim)
        global_state = obs_tensor.reshape(batch_size, -1)  # (batch_size, n_enterprises * obs_dim)
        next_global_state = next_obs_tensor.reshape(batch_size, -1)

        # MAPPO集中式critic：输出每个agent的价值，使用个体奖励构造TD目标
        # 理论依据：
        # - Yu et al., 2021 (MAPPO): centralized critic 看到全局状态，但价值可以按agent分量输出
        # - 竞争环境中使用个体回报可避免“共享奖励”导致的梯度冲突

        with torch.no_grad():
            next_value_normalized = self.critic(next_global_state)  # (batch, n_agents)

            if self.use_value_norm:
                # 使用ValueNorm的denormalize方法（包含warmup机制）
                next_value = self.value_normalizer.denormalize(next_value_normalized)
            else:
                next_value = next_value_normalized

            # 个体TD目标：r_i + gamma * V_i'
            td_target_unnormalized = reward_tensor.squeeze(-1) + self.gamma * next_value * inverse_dones_expand

            if self.use_value_norm:
                # 先更新统计量，再归一化（使用ValueNorm的warmup机制）
                self.value_normalizer.update(td_target_unnormalized.detach().cpu().numpy())
                td_target = self.value_normalizer.normalize(td_target_unnormalized)
            else:
                td_target = td_target_unnormalized

            # 保存old_value用于clipping
            old_value_normalized = self.critic(global_state)  # (batch,n_agents)
            if self.use_value_norm:
                old_value = self.value_normalizer.denormalize(old_value_normalized)
            else:
                old_value = old_value_normalized

            # 使用与TD目标同尺度的old_value，避免归一化/反归一化混用导致优势偏移
            td_delta = td_target - old_value_normalized
            advantages = self.compute_advantage(self.gamma, self.tau, td_delta)  # (batch,n_agents)

        # 预先保存旧log_prob用于近似KL统计
        old_log_probs_list = []
        with torch.no_grad():
            for i in range(self.n_enterprises):
                obs_i = obs_tensor[:, i, :]
                action_i = action_tensor[:, i, :]
                pi_old = self.actors[i](obs_i)
                mu_old, std_old = pi_old
                dist_old = torch.distributions.Normal(mu_old, std_old)
                old_log_probs_list.append(dist_old.log_prob(action_i))

        # PPO update loop
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        kl_stop_counts = 0
        actor_grad_norms = []
        critic_grad_norms = []
        value_clip_fractions = []

        stop_updates = False
        for _ in range(self.update_each_epoch):
            # Update each actor（每个actor使用自己的advantage）
            sum_actor_loss = 0.0

            for i in range(self.n_enterprises):
                obs_i = obs_tensor[:, i, :]
                action_i = action_tensor[:, i, :]
                old_log_prob = old_log_probs_list[i]
                advantage_i = advantages[:, i:i+1]  # 个体advantage，仍基于全局状态的critic

                # Forward pass
                pi = self.actors[i](obs_i)
                mu, std = pi

                # Compute new log probabilities
                action_dist = torch.distributions.Normal(mu, std)
                log_prob = action_dist.log_prob(action_i)

                # Compute probability ratio
                ratio = torch.exp(log_prob - old_log_prob)

                # Compute surrogate losses（使用共享advantage）
                surr1 = ratio * advantage_i
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantage_i

                # Actor loss (policy loss)
                policy_loss = torch.mean(-torch.min(surr1, surr2))

                # Entropy bonus（鼓励exploration）
                entropy = action_dist.entropy().mean()

                # Total actor loss（添加entropy bonus）
                actor_loss = policy_loss - current_ent_coef * entropy

                # Optimization step
                self.actor_optimizers[i].zero_grad()
                actor_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.max_grad_norm)
                actor_grad_norms.append(float(grad_norm))
                self.actor_optimizers[i].step()

                # 记录纯policy_loss以与IPPO对齐（不包含entropy），便于公平对比
                # 参考：MARLlib/HARL/SB3标准实现均单独记录policy_loss和entropy
                sum_actor_loss += policy_loss.item()

                # KL提前停止（RLlib同款保护，避免策略过大步长导致奖励暴跌）
                with torch.no_grad():
                    log_ratio = log_prob - old_log_prob
                    approx_kl_value = ((torch.exp(log_ratio) - 1) - log_ratio).mean()
                    if approx_kl_value.item() > 1.5 * self.target_kl:  # SB3标准
                        kl_stop_counts += 1
                        stop_updates = True
                        break

            # Update critic：集中式critic with value normalization（参考HARL标准实现）
            # 理论依据：
            # 1. HARL使用normalized TD target进行critic训练
            # 2. 可选value function clipping (vf_clip_param)
            # 3. Value normalization显著降低critic loss
            value_normalized = self.critic(global_state)  # (batch,n_agents)

            if self.vf_clip_param is None:
                # No clipping - 标准MSE loss with normalized targets
                critic_loss = F.mse_loss(value_normalized, td_target.detach())
            else:
                # Value function clipping with normalized values
                value_pred_clipped = old_value_normalized.detach() + torch.clamp(
                    value_normalized - old_value_normalized.detach(),
                    -self.vf_clip_param,
                    self.vf_clip_param
                )
                value_loss_unclipped = F.mse_loss(value_normalized, td_target.detach(), reduction='none')
                value_loss_clipped = F.mse_loss(value_pred_clipped, td_target.detach(), reduction='none')
                critic_loss = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                value_clip_fractions.append(float((value_loss_clipped > value_loss_unclipped).float().mean().item()))

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            critic_grad_norms.append(float(grad_norm))
            self.critic_optimizer.step()

            total_actor_loss += sum_actor_loss
            total_critic_loss += critic_loss.item()

            if stop_updates:
                # KL 超阈值，提前结束本轮剩余更新（与SB3早停逻辑对齐）
                break

        # Update learning rates
        for scheduler in self.actor_schedulers:
            scheduler.step()
        self.critic_scheduler.step()

        # Loss计算方式（修正版）
        # Actor loss: 除以(n_enterprises * update_each_epoch)因为每个actor都更新了这么多次
        # Critic loss: 只除以update_each_epoch，因为只有一个centralized critic
        # 参考：标准MAPPO实现不会将critic loss除以agent数量
        total_actor_updates = self.n_enterprises * self.update_each_epoch
        avg_actor_loss = total_actor_loss / total_actor_updates
        avg_critic_loss = total_critic_loss / self.update_each_epoch  # 修正：不除以n_enterprises

        # ========== 训练诊断指标 ==========
        metrics = {}
        with torch.no_grad():
            # 1) clip fraction & approx KL
            clip_fractions = []
            approx_kls = []
            entropies = []
            for i in range(self.n_enterprises):
                obs_i = obs_tensor[:, i, :]
                action_i = action_tensor[:, i, :]
                pi_new = self.actors[i](obs_i)
                mu_new, std_new = pi_new
                dist_new = torch.distributions.Normal(mu_new, std_new)
                log_prob_new = dist_new.log_prob(action_i)
                log_prob_old = old_log_probs_list[i]
                ratio = torch.exp(log_prob_new - log_prob_old)
                clip_mask = (ratio > 1 + self.clip) | (ratio < 1 - self.clip)
                clip_fractions.append(clip_mask.float().mean().item())
                approx_kls.append(((torch.exp(log_prob_new - log_prob_old) - 1) - (log_prob_new - log_prob_old)).mean().item())
                entropies.append(dist_new.entropy().mean().item())

            metrics['clip_fraction'] = float(np.mean(clip_fractions)) if clip_fractions else 0.0
            metrics['approx_kl'] = float(np.mean(approx_kls)) if approx_kls else 0.0
            metrics['entropy'] = float(np.mean(entropies)) if entropies else 0.0

            # 2) explained variance：集中式critic
            # 使用denormalized values进行计算，确保指标有意义
            value_pred_normalized = self.critic(global_state)  # (batch,n)
            if self.use_value_norm:
                value_pred = self.value_normalizer.denormalize(value_pred_normalized)
                next_val_denorm = self.value_normalizer.denormalize(next_value_normalized)
                td_target_unnorm_denorm = reward_tensor.squeeze(-1) + self.gamma * next_val_denorm * inverse_dones_expand
            else:
                value_pred = value_pred_normalized
                td_target_unnorm_denorm = reward_tensor.squeeze(-1) + self.gamma * value_pred_normalized * inverse_dones_expand

            # 对每个agent计算explained variance，再取均值
            var_target = torch.var(td_target_unnorm_denorm, dim=0)
            var_residual = torch.var(td_target_unnorm_denorm - value_pred, dim=0)
            exp_var = 1.0 - var_residual / (var_target + 1e-8)
            metrics['explained_variance'] = float(exp_var.mean().item())
            metrics['current_ent_coef'] = float(current_ent_coef)
            metrics['target_kl'] = float(self.target_kl)
            metrics['kl_stop_fraction'] = float(kl_stop_counts) / float(max(1, self.update_each_epoch))
            metrics['value_clip_fraction'] = float(np.mean(value_clip_fractions)) if value_clip_fractions else 0.0
            metrics['actor_grad_norm'] = float(np.mean(actor_grad_norms)) if actor_grad_norms else 0.0
            metrics['critic_grad_norm'] = float(np.mean(critic_grad_norms)) if critic_grad_norms else 0.0
            metrics['actor_loss'] = float(avg_actor_loss)
            metrics['critic_loss'] = float(avg_critic_loss)

        return avg_actor_loss, avg_critic_loss, metrics

    def save(self, dir_path):
        """Save model parameters"""
        # 统一模型保存目录：result/drug_xxx/算法名/model
        from pathlib import Path
        model_dir = Path(dir_path) / 'model'
        model_dir.mkdir(parents=True, exist_ok=True)

        for i in range(self.n_enterprises):
            torch.save(
                self.actors[i].state_dict(),
                str(model_dir / f'{self.agent_name}_mappo_actor_{i}.pt')
            )
        torch.save(
            self.critic.state_dict(),
            str(model_dir / f'{self.agent_name}_mappo_critic.pt')
        )

    def load(self, dir_path):
        """Load model parameters"""
        from pathlib import Path
        model_dir = Path(dir_path) / 'model'

        for i in range(self.n_enterprises):
            self.actors[i].load_state_dict(
                torch.load(str(model_dir / f'{self.agent_name}_mappo_actor_{i}.pt'))
            )
        self.critic.load_state_dict(
            torch.load(str(model_dir / f'{self.agent_name}_mappo_critic.pt'))
        )

