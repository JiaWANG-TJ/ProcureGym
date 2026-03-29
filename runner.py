"""
Training Runner for Drug Procurement PPO Agent
Based on EconGym's Runner implementation
"""
import numpy as np
import torch
import os
import json
import warnings
from datetime import datetime
from pathlib import Path
import time

# 归一化工具，引用自 agents.ppo_agent 中的实现，保持与SB3 VecNormalize一致的接口
from agents.ppo_agent import RunningMeanStd

# 抑制matplotlib字体相关的警告信息
# 这些警告通常是由于中文字符在默认字体中缺失导致的，但不影响实际渲染
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', message='.*Glyph.*missing from.*font.*')

# SwanLab监控（可选）
try:
    import swanlab
    SWANLAB_AVAILABLE = True
except ImportError:
    SWANLAB_AVAILABLE = False
    print("Warning: SwanLab not installed. Install with: pip install swanlab")


# ============================================================================
# 中文字体配置 - 使用mplfonts确保中文正确显示
# ============================================================================
_CJK_FONT_NAME = None  # 缓存已加载的字体名称


def _init_cjk_font():
    """
    基于mplfonts初始化中文字体，确保中文正常显示。
    首次调用时尝试加载并缓存字体名称。
    """
    global _CJK_FONT_NAME
    import matplotlib.pyplot as plt

    try:
        from mplfonts import use_font
    except ImportError:
        print("[WARNING] 未安装mplfonts，中文可能无法正常显示；请执行 `pip install mplfonts`")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.unicode_minus'] = False
        return None

    # mplfonts自带的常用CJK字体列表，按优先级尝试
    font_candidates = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "Source Han Sans SC",
        "Source Han Serif SC",
        "Noto Sans Mono CJK SC"
    ]

    for name in font_candidates:
        try:
            use_font(name)
            _CJK_FONT_NAME = name
            plt.rcParams['axes.unicode_minus'] = False
            print(f"[INFO] 已通过mplfonts设置中文字体：{name}")
            return name
        except Exception:
            continue

    print("[WARNING] mplfonts已安装但未能加载内置字体，回退到DejaVu Sans")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False
    return None


def _apply_cjk_font():
    """
    在plt.style.use()之后重新应用中文字体设置。
    必须在每次plt.style.use()调用后立即调用此函数，因为plt.style.use()会重置所有rcParams。
    """
    global _CJK_FONT_NAME
    import matplotlib.pyplot as plt

    try:
        from mplfonts import use_font
    except ImportError:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.unicode_minus'] = False
        return

    if _CJK_FONT_NAME:
        try:
            use_font(_CJK_FONT_NAME)
            plt.rcParams['axes.unicode_minus'] = False
        except Exception:
            pass
    else:
        # 如果之前没有成功加载字体，尝试重新初始化
        _init_cjk_font()


# 模块加载时初始化中文字体
_init_cjk_font()


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder for numpy arrays"""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def round_float(value, decimals=3):
    """递归地将数字四舍五入到指定小数位"""
    if isinstance(value, float):
        return round(value, decimals)
    elif isinstance(value, dict):
        return {k: round_float(v, decimals) for k, v in value.items()}
    elif isinstance(value, list):
        return [round_float(item, decimals) for item in value]
    else:
        return value


class Runner:
    """
    Training runner for drug procurement environment
    Manages the training loop, data collection, and evaluation
    """
    def __init__(self, env, agent, args, drug_id, round_id=None):
        self.env = env
        self.agent = agent
        self.args = args
        self.drug_id = drug_id
        self.round_id = round_id
        self.run_start_time = time.time()
        self.run_time_seconds = None

        # ========== 全局归一化/长度缩放参数（对齐 SB3 VecNormalize） ==========
        # 默认关闭Runner层的全局归一化，避免与agent层重复归一化造成奖励尺度漂移
        # 如需对齐VecNormalize，可通过参数开启，但不再叠加长度缩放
        self.use_global_norm = bool(args.get('use_global_norm', False))
        self.clip_obs_global = float(args.get('clip_obs_global', 10.0))
        self.clip_reward_global = float(args.get('clip_reward_global', 5.0))
        self.eps_global = 1e-8

        if self.use_global_norm:
            # 仅在显式开启时启用，防止与agent的RunningMeanStd重复
            self.global_obs_rms = RunningMeanStd(shape=(self.env.observation_space.shape[-1],))
            self.global_rew_rms = RunningMeanStd(shape=())

        # 保存drug_data引用，用于提取真实报价等信息
        self.drug_data = env.drug_data if hasattr(env, 'drug_data') else None

        # 提取真实报价信息（FinalPrice字段）
        self.real_bid_prices = {}
        if self.drug_data is not None:
            for i in range(len(self.drug_data)):
                enterprise_name = self.drug_data.iloc[i]['pharmc_name']
                real_price = self.drug_data.iloc[i]['FinalPrice']
                self.real_bid_prices[enterprise_name] = float(real_price)

        # Training parameters
        self.n_episodes = args.get('n_episodes', 2000)
        self.episode_length = args.get('episode_length', 100)
        self.eval_interval = args.get('eval_interval', 100)
        self.save_interval = args.get('save_interval', 500)

        # Device - 确保与agent使用相同的device
        if args.get('cuda', False) and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        else:
            self.device = torch.device("cpu")

        # 验证agent和runner的device一致性
        if hasattr(agent, 'device'):
            if str(agent.device) != str(self.device):
                print(f"[WARNING] Device mismatch: Agent={agent.device}, Runner={self.device}")
                print(f"[WARNING] Forcing Runner to use Agent's device: {agent.device}")
                self.device = agent.device

        # Create output directories with round_id layer
        self.output_dir = Path(args.get('output_dir', 'result'))
        if round_id is not None:
            self.output_dir = self.output_dir / f"round_id_{round_id}"

        algo_name = agent.name if hasattr(agent, 'name') else 'ppo'
        if drug_id.startswith('drug_'):
            folder_name = drug_id
        else:
            folder_name = f"drug_{drug_id}"
        self.drug_dir = self.output_dir / folder_name / algo_name
        self.excel_dir = self.drug_dir / "excel"
        self.json_dir = self.drug_dir / "json"
        self.figures_dir = self.drug_dir / "figures"

        for dir_path in [self.excel_dir, self.json_dir, self.figures_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Training history
        self.training_history = {
            'episode_rewards': [],
            'episode_total_rewards': [],
            'episode_raw_rewards': [],
            'actor_losses': [],
            'critic_losses': [],
            'clip_fraction': [],
            'approx_kl': [],
            'entropy': [],
            'value_clip_fraction': [],
            'grad_norm': [],
            'explained_variance': [],
            'episode_lengths': [],
            'auto_tune_flag': [],
            'enterprise_rewards': [[] for _ in range(env.n_enterprises)],
            'enterprise_prices': [[] for _ in range(env.n_enterprises)],
            'enterprise_profits': [[] for _ in range(env.n_enterprises)],
            'enterprise_price_rank_advantages': [[] for _ in range(env.n_enterprises)],  # 价格优势排位系数
            'enterprise_selection_probabilities': [[] for _ in range(env.n_enterprises)],  # episode级别中选概率（timestep中选次数/总timestep数）
            'enterprise_final_selection_status': [[] for _ in range(env.n_enterprises)],  # 最终timestep的0/1中选状态
            'enterprise_selection_consistency': [[] for _ in range(env.n_enterprises)]  # 策略稳定性指标：max(selection_rate, 1-selection_rate)
        }

        # Final strategy (包含初始状态和最终状态)
        self.final_strategy = None
        self.initial_state = None  # 存储初始状态
        self.eval_episodes = max(0, int(args.get('eval_episodes', 5)))
        self.eval_deterministic = bool(args.get('eval_deterministic', True))
        self.evaluation_summary = None
        self.best_eval_episode = None
        self.is_llm_agent = hasattr(agent, 'name') and agent.name == 'llm'
        self.single_episode_llm = self.is_llm_agent and self.n_episodes <= 1
        if self.single_episode_llm and self.eval_episodes > 0:
            print("[INFO] LLM单episode训练，跳过额外评估以直接使用训练回合结果构建final_strategy")
            self.eval_episodes = 0

        # SwanLab监控初始化
        self.use_swanlab = args.get('use_swanlab', False) and SWANLAB_AVAILABLE
        if self.use_swanlab:
            # 准备配置字典
            config_dict = {
                'algorithm': algo_name,
                'drug_id': drug_id,
                'n_episodes': self.n_episodes,
                'episode_length': self.episode_length,
                'n_enterprises': env.n_enterprises,
                'seed': args.get('seed', 42),
                'cuda': args.get('cuda', False)
            }
            # 添加算法特定参数
            for key in ['gamma', 'tau', 'clip', 'p_lr', 'q_lr', 'hidden_dim',
                       'update_each_epoch', 'vloss_coef', 'ent_coef',
                       'exploration_noise', 'buffer_size', 'batch_size']:
                if key in args:
                    config_dict[key] = args[key]

            # 初始化SwanLab
            swanlab_project = args.get('swanlab_project', f'Drug-Procurement-{algo_name}')
            swanlab_entity = args.get('swanlab_entity', '')

            swanlab.init(
                config=config_dict,
                project=swanlab_project,
                entity=swanlab_entity if swanlab_entity else None,
                name=f"{drug_id}_{algo_name}_seed{args.get('seed', 42)}",
                dir=str(self.drug_dir),
                job_type="training"
            )
            print(f"SwanLab监控已启用: 项目={swanlab_project}")
        elif args.get('use_swanlab', False) and not SWANLAB_AVAILABLE:
            print("Warning: use_swanlab=True但SwanLab未安装，监控功能已禁用")

        # 自适应参数（默认关闭，保持可比性）
        self.auto_tune_cfg = args.get('auto_tune', {
            'enable': False,
            'metric': 'critic_loss',        # 可选：critic_loss / actor_loss / reward
            'threshold': 5.0,               # 触发阈值
            'lr_decay': 0.7,                # 触发时乘以此衰减
            'min_lr': 1e-5
        })
        self.auto_tune_events = []

    # ------------------------------------------------------------------ #
    # 观测与奖励的统一归一化/长度缩放（参考 SB3 VecNormalize, MARLlib MAPPO）
    # ------------------------------------------------------------------ #
    def _normalize_obs_dict(self, obs_dict):
        """对观测做全局RMS归一化并裁剪"""
        if not self.use_global_norm:
            return obs_dict
        obs = obs_dict['enterprises']
        # 更新统计
        self.global_obs_rms.update(obs.reshape(-1, obs.shape[-1]))
        mean = self.global_obs_rms.mean
        std = np.sqrt(self.global_obs_rms.var)
        obs_norm = (obs - mean) / (std + self.eps_global)
        obs_norm = np.clip(obs_norm, -self.clip_obs_global, self.clip_obs_global)
        return {'enterprises': obs_norm}

    def _process_rewards(self, reward_dict, info):
        """
        统一奖励处理：
        仅在用户显式开启时做全局归一化，默认直接传递原始奖励
        """
        rewards_raw = reward_dict['enterprises']
        rewards_scaled = rewards_raw  # 保持与环境一致，不再做长度缩放

        if self.use_global_norm:
            # 可选的全局归一化，用于与VecNormalize对齐；默认关闭以避免双重归一化
            self.global_rew_rms.update(rewards_scaled.flatten())
            mean = self.global_rew_rms.mean
            std = np.sqrt(self.global_rew_rms.var)
            rewards_norm = (rewards_scaled - mean) / (std + self.eps_global)
            rewards_norm = np.clip(rewards_norm, -self.clip_reward_global, self.clip_reward_global)
            reward_out = rewards_norm
        else:
            reward_out = rewards_scaled

        # 将原始/缩放奖励写入info便于经济意义解读
        info['raw_rewards'] = rewards_raw
        info['scaled_rewards'] = rewards_scaled
        reward_dict['enterprises'] = reward_out
        return reward_dict, info, rewards_raw, rewards_scaled
        
    def _get_tensor_inputs(self, obs_dict):
        """
        Convert observations to tensors on the correct device

        This method ensures all numpy arrays from the environment are converted
        to torch tensors on the correct device (CPU or GPU).

        Args:
            obs_dict: Dictionary containing numpy arrays from environment

        Returns:
            Dictionary with tensors on self.device
        """
        def to_tensor(x):
            """Recursively convert numpy arrays to tensors on correct device"""
            if isinstance(x, dict):
                return {k: to_tensor(v) for k, v in x.items()}
            else:
                # 关键修复：使用torch.as_tensor并明确指定device
                # torch.as_tensor会尽可能避免数据拷贝，但会确保在正确设备上
                return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        return {k: to_tensor(v) for k, v in obs_dict.items()}

    def _capture_initial_state(self):
        """记录环境reset后的初始状态，用于对比最终策略"""
        if self.initial_state is not None:
            return

        prices = self.env.prices.flatten() if self.env.prices is not None else np.zeros(self.env.n_enterprises)
        costs = self.env.costs.flatten()
        profits = self.env.profits.flatten() if self.env.profits is not None else np.zeros(self.env.n_enterprises)
        price_rank_advantages = self.env._compute_price_rank_advantage(self.env.prices).flatten()

        self.initial_state = {'enterprises': []}
        for i in range(self.env.n_enterprises):
            self.initial_state['enterprises'].append({
                'enterprise_id': i + 1,
                'enterprise_name': self.env.enterprise_names[i],
                'initial_bid_price': float(prices[i]),
                'cost': float(costs[i]),
                'initial_profit': float(profits[i]),
                'initial_price_rank_advantage': float(price_rank_advantages[i]),
                'price_reduction_pct': float((self.env.Pmax - prices[i]) / self.env.Pmax * 100),
                'profit_margin_pct': 0.0
            })
        self.initial_state['total_profit'] = float(np.sum(profits))
        self.initial_state['avg_price'] = float(np.mean(prices))
        self.initial_state['avg_price_rank_advantage'] = float(np.mean(price_rank_advantages))

    def _get_policy_action(self, enterprise_obs_tensor, step=0, deterministic_eval=False, info=None):
        """统一封装智能体的动作获取逻辑

        Args:
            enterprise_obs_tensor: 企业观测张量
            step: 当前步数
            deterministic_eval: 是否使用确定性评估
            info: 环境返回的info字典，用于LLM agent获取动态指标
        """
        # LLM agent: 传递step和info
        if hasattr(self.agent, 'name') and self.agent.name == 'llm':
            return self.agent.get_action(enterprise_obs_tensor, step=step, info=info)

        # Rule-Based agent: 只依赖obs，不需要info（已简化规则）
        if hasattr(self.agent, 'name') and self.agent.name == 'rule_based':
            return self.agent.get_action(enterprise_obs_tensor, deterministic=deterministic_eval)

        # RL agents (IPPO/MAPPO): 神经网络自动学习观测映射，不需要info字典
        deterministic_supported = getattr(self.agent, 'supports_deterministic_eval', False)
        action_kwargs = {}
        if deterministic_eval and deterministic_supported:
            action_kwargs['deterministic'] = True
            action_kwargs['collect_stats'] = False

        try:
            return self.agent.get_action(enterprise_obs_tensor, **action_kwargs)
        except TypeError:
            if action_kwargs.get('deterministic', False):
                return self.agent.get_action(enterprise_obs_tensor, deterministic=True)
            return self.agent.get_action(enterprise_obs_tensor)

    def _collect_optimizers(self):
        """收集当前agent的优化器句柄，支持多种算法的命名差异"""
        opts = []
        for name in ['optimizers', 'actor_optimizers', 'critic_optimizer', 'optimizer', 'p_optimizer', 'q_optimizer']:
            obj = getattr(self.agent, name, None)
            if obj is None:
                continue
            if isinstance(obj, list):
                opts.extend(obj)
            else:
                opts.append(obj)
        return opts

    def _maybe_auto_tune(self, metrics, episode_idx):
        """根据配置自动调节学习率（默认关闭，以保证可比性）"""
        cfg = self.auto_tune_cfg or {}
        if not cfg.get('enable', False):
            return False

        metric_key = cfg.get('metric', 'critic_loss')
        metric_value = metrics.get(metric_key)
        if metric_value is None:
            return False
        threshold = float(cfg.get('threshold', 5.0))
        if metric_value < threshold:
            return False

        decay = float(cfg.get('lr_decay', 0.7))
        min_lr = float(cfg.get('min_lr', 1e-5))
        tuned = False
        for opt in self._collect_optimizers():
            for group in opt.param_groups:
                old_lr = group.get('lr', 0.0)
                new_lr = max(min_lr, old_lr * decay)
                if new_lr < old_lr:
                    group['lr'] = new_lr
                    tuned = True
        if tuned:
            self.auto_tune_events.append({
                'episode': episode_idx,
                'metric': metric_key,
                'value': metric_value,
                'decay': decay
            })
        return tuned
        
    def run(self):
        """Main training loop"""
        print(f"\n{'='*80}")
        print(f"Starting training for {self.drug_id}")
        print(f"Number of enterprises: {self.env.n_enterprises}")
        print(f"Episodes: {self.n_episodes}")
        print(f"Episode length: {self.episode_length}")
        print(f"{'='*80}\n")
        
        for episode in range(self.n_episodes):
            # Reset environment
            obs_dict = self.env.reset()
            obs_dict = self._normalize_obs_dict(obs_dict)
            self._capture_initial_state()

            # Storage for this episode
            transition_dict = {
                "obs_dict": [],
                "action_dict": [],
                "reward_dict": [],
                "next_obs_dict": [],
                "done": []
            }

            episode_reward = 0.0
            episode_raw_reward = 0.0
            episode_rewards_per_enterprise = np.zeros(self.env.n_enterprises)
            # 新增：追踪每个episode中每个企业的中选次数（基于价格排名的硬选择）
            episode_selection_counts = np.zeros(self.env.n_enterprises)
            episode_timestep_count = 0
            # 新增：保存上一步的info字典，用于LLM agent获取动态指标
            prev_info = None

            # Collect trajectory for one episode
            for t in range(self.episode_length):
                # Get actions from agent
                obs_tensor = self._get_tensor_inputs(obs_dict)
                with torch.no_grad():
                    actions = self._get_policy_action(
                        obs_tensor['enterprises'],
                        step=t,
                        deterministic_eval=False,
                        info=prev_info
                    )

                # Prepare action dict
                action_dict = {'enterprises': actions}

                # Step environment
                next_obs_dict, reward_dict, done, info = self.env.step(action_dict)

                # 统一奖励处理（长度缩放 + RMS归一化）
                reward_dict, info, raw_rewards, scaled_rewards = self._process_rewards(reward_dict, info)

                # Store transition
                transition_dict["obs_dict"].append(obs_dict)
                transition_dict["action_dict"].append(action_dict)
                transition_dict["reward_dict"].append(reward_dict)
                transition_dict["next_obs_dict"].append(next_obs_dict)
                transition_dict["done"].append(done)

                # Accumulate rewards
                # processed rewards用于训练，raw_rewards用于可视化诊断
                rewards = reward_dict['enterprises']
                episode_reward += np.sum(scaled_rewards)  # 使用长度缩放后的奖励进行可比性统计
                episode_raw_reward += np.sum(raw_rewards)
                episode_rewards_per_enterprise += scaled_rewards.flatten()

                # 追踪每个timestep的硬选择状态（基于价格排名）
                step_prices = info['prices'].flatten()
                step_sorted_indices = np.argsort(step_prices)
                step_selection = np.zeros(self.env.n_enterprises)
                step_selection[step_sorted_indices[:self.env.x]] = 1
                episode_selection_counts += step_selection
                episode_timestep_count += 1

                # 更新prev_info供下一轮使用（LLM agent需要）
                prev_info = info

                # Update observation（先归一化）
                obs_dict = self._normalize_obs_dict(next_obs_dict)

                if done:
                    break

            # 在episode结束后记录最终状态信息
            prices = info['prices'].flatten()
            costs = info['costs'].flatten()
            profits = info['profits'].flatten()
            price_rank_advantages = info['price_rank_advantages'].flatten()
            selection_probs = info.get('selection_prob', np.zeros_like(prices)).flatten()

            # 计算新的中选概率（基于最终报价排名的0/1分布）
            sorted_indices = np.argsort(prices)
            final_selection_status = np.zeros(len(prices), dtype=int)
            final_selection_status[sorted_indices[:self.env.x]] = 1

            # Store final strategy (last episode) - 包含初始状态和最终状态
            if episode == self.n_episodes - 1:
                self.final_strategy = {
                    'episode': episode + 1,
                    'initial_state': self.initial_state,  # 添加初始状态
                    'final_state': {
                        'enterprises': []
                    }
                }
                if self.single_episode_llm:
                    # 标记聚合方式，避免后续被多episode平均覆盖
                    self.final_strategy['aggregation_method'] = 'single_episode_training'
                    self.final_strategy['eval_episodes'] = 0
                for i in range(self.env.n_enterprises):
                    # 计算episode级别中选概率
                    selection_probability = episode_selection_counts[i] / max(episode_timestep_count, 1)
                    selection_consistency = max(selection_probability, 1 - selection_probability)
                    self.final_strategy['final_state']['enterprises'].append({
                        'enterprise_id': i + 1,
                        'enterprise_name': self.env.enterprise_names[i],
                        'final_bid_price': float(prices[i]),
                        'cost': float(costs[i]),
                        'final_profit': float(profits[i]),
                        'final_reward': float(rewards[i, 0]),
                        'price_rank_advantage': float(price_rank_advantages[i]),
                        'final_selection_status': int(final_selection_status[i]),  # 最终timestep的0/1状态
                        'selection_probability': float(selection_probability),  # episode级别中选概率（timestep中选次数/总timestep数）
                        'selection_consistency': float(selection_consistency),  # 策略稳定性指标
                        'price_reduction_pct': float((self.env.Pmax - prices[i]) / self.env.Pmax * 100),
                        'profit_margin_pct': float((prices[i] - costs[i]) / prices[i] * 100) if prices[i] > 0 else 0
                    })
                self.final_strategy['final_state']['total_profit'] = float(np.sum(profits))
                self.final_strategy['final_state']['total_reward'] = float(np.sum(rewards))
                self.final_strategy['final_state']['avg_price'] = float(np.mean(prices))
                self.final_strategy['final_state']['avg_price_rank_advantage'] = float(np.mean(price_rank_advantages))
                self.final_strategy['final_state']['num_selected'] = int(np.sum(final_selection_status))

                # 计算改进幅度
                if self.initial_state:
                    # 由于初始状态的avg_price和total_profit都是0，需要特殊处理百分比计算
                    initial_avg_price = self.initial_state['avg_price']
                    initial_total_profit = self.initial_state['total_profit']

                    self.final_strategy['improvement'] = {
                        'profit_improvement': float(self.final_strategy['final_state']['total_profit'] - initial_total_profit),
                        'profit_improvement_pct': float((self.final_strategy['final_state']['total_profit'] - initial_total_profit) / max(abs(initial_total_profit), 1e-6) * 100),
                        'price_change': float(self.final_strategy['final_state']['avg_price'] - initial_avg_price),
                        # 初始价格为0时，百分比变化无意义，设为None或使用绝对值
                        'price_change_pct': float((self.final_strategy['final_state']['avg_price'] - initial_avg_price) / max(abs(initial_avg_price), 1e-6) * 100) if initial_avg_price != 0 else None
                    }

            # Train agent with collected trajectory
            train_result = self.agent.train(transition_dict)
            if isinstance(train_result, tuple) and len(train_result) == 3:
                actor_loss, critic_loss, metrics = train_result
            else:
                actor_loss, critic_loss = train_result
                metrics = {}

            auto_tuned = self._maybe_auto_tune(metrics, episode + 1)

            # Record history
            self.training_history['episode_rewards'].append(episode_reward)  # 长度缩放后的总奖励
            self.training_history['episode_total_rewards'].append(episode_reward)
            self.training_history['episode_raw_rewards'].append(episode_raw_reward)
            self.training_history['auto_tune_flag'].append(auto_tuned)

            # 记录loss；若无梯度更新则填None以保持长度一致（兼容off-policy/LLM）
            self.training_history['actor_losses'].append(actor_loss)
            self.training_history['critic_losses'].append(critic_loss)
            # 训练诊断指标
            self.training_history['clip_fraction'].append(metrics.get('clip_fraction', 0.0))
            self.training_history['approx_kl'].append(metrics.get('approx_kl', 0.0))
            self.training_history['entropy'].append(metrics.get('entropy', 0.0))
            # 价值裁剪比例与梯度范数用于诊断 critic loss 异常
            if 'value_clip_fraction' in metrics:
                self.training_history['value_clip_fraction'].append(metrics.get('value_clip_fraction', 0.0))
            else:
                self.training_history['value_clip_fraction'].append(0.0)
            grad_metric = metrics.get('grad_norm', metrics.get('actor_grad_norm', 0.0))
            self.training_history['grad_norm'].append(grad_metric)
            self.training_history['explained_variance'].append(metrics.get('explained_variance', 0.0))

            self.training_history['episode_lengths'].append(t + 1)
            # 记录每个企业的各项指标
            for i in range(self.env.n_enterprises):
                self.training_history['enterprise_rewards'][i].append(episode_rewards_per_enterprise[i])
                self.training_history['enterprise_profits'][i].append(float(profits[i]))
                self.training_history['enterprise_price_rank_advantages'][i].append(float(price_rank_advantages[i]))
                # 记录企业报价（最终timestep的价格）
                self.training_history['enterprise_prices'][i].append(float(prices[i]))
                # 记录最终timestep的0/1中选状态
                self.training_history['enterprise_final_selection_status'][i].append(int(final_selection_status[i]))
                # 记录episode级别中选概率 = 该episode中被选中的timestep数 / 总timestep数
                selection_probability = episode_selection_counts[i] / max(episode_timestep_count, 1)
                self.training_history['enterprise_selection_probabilities'][i].append(float(selection_probability))
                # 记录策略稳定性：max(selection_rate, 1-selection_rate)，值越接近1表示策略越稳定
                selection_consistency = max(selection_probability, 1 - selection_probability)
                self.training_history['enterprise_selection_consistency'][i].append(float(selection_consistency))
            
            # Print progress and log to SwanLab
            if (episode + 1) % self.eval_interval == 0:
                avg_reward = np.mean(self.training_history['episode_rewards'][-self.eval_interval:])

                # Only calculate损失/诊断指标（LLM无损失）
                actor_window = [x for x in self.training_history['actor_losses'][-self.eval_interval:] if x is not None]
                critic_window = [x for x in self.training_history['critic_losses'][-self.eval_interval:] if x is not None]
                avg_actor_loss = np.mean(actor_window) if len(actor_window) > 0 else None
                avg_critic_loss = np.mean(critic_window) if len(critic_window) > 0 else None
                avg_clip_fraction = np.mean(self.training_history['clip_fraction'][-self.eval_interval:]) if len(self.training_history['clip_fraction']) > 0 else None
                avg_approx_kl = np.mean(self.training_history['approx_kl'][-self.eval_interval:]) if len(self.training_history['approx_kl']) > 0 else None
                avg_entropy = np.mean(self.training_history['entropy'][-self.eval_interval:]) if len(self.training_history['entropy']) > 0 else None
                avg_explained_var = np.mean(self.training_history['explained_variance'][-self.eval_interval:]) if len(self.training_history['explained_variance']) > 0 else None

                # 计算各企业的平均奖励、利润等指标
                enterprise_avg_rewards = []
                enterprise_avg_profits = []
                enterprise_avg_price_advantages = []
                enterprise_avg_selection_probs = []

                for i in range(self.env.n_enterprises):
                    ent_avg_reward = np.mean(self.training_history['enterprise_rewards'][i][-self.eval_interval:])
                    ent_avg_profit = np.mean(self.training_history['enterprise_profits'][i][-self.eval_interval:])
                    ent_avg_price_adv = np.mean(self.training_history['enterprise_price_rank_advantages'][i][-self.eval_interval:])
                    ent_avg_sel_prob = np.mean(self.training_history['enterprise_selection_probabilities'][i][-self.eval_interval:])

                    enterprise_avg_rewards.append(ent_avg_reward)
                    enterprise_avg_profits.append(ent_avg_profit)
                    enterprise_avg_price_advantages.append(ent_avg_price_adv)
                    enterprise_avg_selection_probs.append(ent_avg_sel_prob)

                # SwanLab日志记录
                if self.use_swanlab:
                    log_dict = {
                        'episode': episode + 1,
                        'avg_reward': avg_reward,
                        'episode_reward': episode_reward,
                        'episode_length': t + 1,
                        'total_profit': float(np.sum(profits)),
                        'avg_price': float(np.mean(prices)),
                        'avg_price_rank_advantage': float(np.mean(price_rank_advantages)),
                        'num_selected': int(np.sum(final_selection_status))
                    }

                    # 添加损失（如果可用）
                    if avg_actor_loss is not None:
                        log_dict['actor_loss'] = avg_actor_loss
                    if avg_critic_loss is not None:
                        log_dict['critic_loss'] = avg_critic_loss
                    if avg_clip_fraction is not None:
                        log_dict['clip_fraction'] = avg_clip_fraction
                    if avg_approx_kl is not None:
                        log_dict['approx_kl'] = avg_approx_kl
                    if avg_entropy is not None:
                        log_dict['entropy'] = avg_entropy
                    if avg_explained_var is not None:
                        log_dict['explained_variance'] = avg_explained_var

                    # 添加每个企业的指标
                    for i in range(self.env.n_enterprises):
                        log_dict[f'enterprise_{i+1}_reward'] = enterprise_avg_rewards[i]
                        log_dict[f'enterprise_{i+1}_profit'] = enterprise_avg_profits[i]
                        log_dict[f'enterprise_{i+1}_price_advantage'] = enterprise_avg_price_advantages[i]
                        log_dict[f'enterprise_{i+1}_selection_prob'] = enterprise_avg_selection_probs[i]

                    swanlab.log(log_dict)

                print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Episode: {episode + 1}/{self.n_episodes}")
                print(f"  Total Avg Reward: {avg_reward:.4f}")

                # Only print losses if available
                if avg_actor_loss is not None and avg_critic_loss is not None:
                    print(f"  Actor Loss: {avg_actor_loss:.6f}, Critic Loss: {avg_critic_loss:.6f}")

                print(f"  Enterprise Rewards: ", end="")
                for i, rew in enumerate(enterprise_avg_rewards):
                    print(f"E{i+1}={rew:.4f} ", end="")
                print()  # 换行
            
            # Save model periodically
            if (episode + 1) % self.save_interval == 0:
                self.agent.save(self.drug_dir)
                print(f"Model saved at episode {episode + 1}")
        
        # Final save
        self.agent.save(self.drug_dir)

        # Post-training evaluation (align with EconGym/TaxAI outputs)
        self._evaluate_policy()

        # 记录运行耗时（从Runner初始化到评估结束）
        self.run_time_seconds = time.time() - self.run_start_time

        # Save training history
        self._save_results()

        # Generate plots
        self._generate_plots()

        # 结束SwanLab监控
        if self.use_swanlab:
            swanlab.finish()
            print("SwanLab监控已结束")

        print(f"\n{'='*80}")
        print(f"Training completed for {self.drug_id}")
        print(f"Results saved to: {self.drug_dir}")
        print(f"{'='*80}\n")

    def _evaluate_policy(self):
        """
        Run post-training evaluation episodes to gather aggregated metrics.

        Following TaxAI and EconGym standards:
        1. Run multiple evaluation episodes (eval_episodes)
        2. Aggregate data within each episode (sum for rewards, mean for other metrics)
        3. Average across all episodes to get final metrics
        4. Use multi-episode average as final_strategy (not best episode)
        """
        if self.eval_episodes <= 0:
            return

        eval_records = []
        best_episode = None

        # 用于聚合所有episode的per_enterprise数据
        all_episodes_per_enterprise = {
            'prices': [[] for _ in range(self.env.n_enterprises)],
            'rewards': [[] for _ in range(self.env.n_enterprises)],
            'profits': [[] for _ in range(self.env.n_enterprises)],
            'selection': [[] for _ in range(self.env.n_enterprises)],
            'price_rank_advantage': [[] for _ in range(self.env.n_enterprises)]
        }

        for eval_idx in range(self.eval_episodes):
            obs_dict = self.env.reset()
            step_records = []
            per_step_prices = []
            per_step_rewards = []
            per_step_profits = []
            per_step_selection = []
            per_step_price_adv = []
            # 新增：保存上一步的info字典，用于LLM agent获取动态指标
            prev_info = None

            for step in range(self.episode_length):
                obs_tensor = self._get_tensor_inputs(obs_dict)
                actions = self._get_policy_action(
                    obs_tensor['enterprises'],
                    step=step,
                    deterministic_eval=self.eval_deterministic,
                    info=prev_info
                )
                next_obs, reward_dict, done, info = self.env.step({'enterprises': actions})

                prices = info['prices'].flatten()
                profits = info['profits'].flatten()
                rewards = reward_dict['enterprises'].flatten()
                price_rank_advantages = info['price_rank_advantages'].flatten()
                selection = np.zeros_like(prices, dtype=int)
                selection[np.argsort(prices)[:self.env.x]] = 1

                step_records.append({
                    'step': step + 1,
                    'avg_price': float(np.mean(prices)),
                    'min_price': float(np.min(prices)),
                    'max_price': float(np.max(prices)),
                    'avg_profit': float(np.mean(profits)),
                    'total_profit': float(np.sum(profits)),
                    'total_reward': float(np.sum(rewards)),
                    'prices': prices.tolist(),
                    'profits': profits.tolist(),
                    'rewards': rewards.tolist(),
                    'price_rank_advantage': price_rank_advantages.tolist(),
                    'selection': selection.tolist()
                })

                per_step_prices.append(prices)
                per_step_rewards.append(rewards)
                per_step_profits.append(profits)
                per_step_selection.append(selection)
                per_step_price_adv.append(price_rank_advantages)

                # 更新prev_info供下一轮使用（LLM agent需要）
                prev_info = info

                obs_dict = next_obs
                if done:
                    break

            step_prices_arr = np.array(per_step_prices)
            step_rewards_arr = np.array(per_step_rewards)
            step_profits_arr = np.array(per_step_profits)
            step_selection_arr = np.array(per_step_selection)
            step_price_adv_arr = np.array(per_step_price_adv)

            # 对单个episode内的数据进行聚合（遵循EconGym标准）
            per_enterprise_summary = []
            for idx in range(self.env.n_enterprises):
                # 单个episode内：price/profit/price_rank_advantage求平均，reward求和，selection求平均（即中选率）
                avg_price = float(np.mean(step_prices_arr[:, idx]))
                sum_reward = float(np.sum(step_rewards_arr[:, idx]))  # reward在episode内求和
                avg_profit = float(np.mean(step_profits_arr[:, idx]))
                selection_rate = float(np.mean(step_selection_arr[:, idx]))
                avg_price_adv = float(np.mean(step_price_adv_arr[:, idx]))

                per_enterprise_summary.append({
                    'enterprise_id': idx + 1,
                    'enterprise_name': self.env.enterprise_names[idx],
                    'avg_price': avg_price,
                    'sum_reward': sum_reward,  # 改为sum_reward
                    'avg_profit': avg_profit,
                    'selection_rate': selection_rate,
                    'avg_price_rank_advantage': avg_price_adv
                })

                # 收集到all_episodes_per_enterprise用于后续跨episode平均
                all_episodes_per_enterprise['prices'][idx].append(avg_price)
                all_episodes_per_enterprise['rewards'][idx].append(sum_reward)
                all_episodes_per_enterprise['profits'][idx].append(avg_profit)
                all_episodes_per_enterprise['selection'][idx].append(selection_rate)
                all_episodes_per_enterprise['price_rank_advantage'][idx].append(avg_price_adv)

            # 单个episode的总体指标
            total_reward = float(np.sum(step_rewards_arr))  # episode内所有step的reward求和
            avg_reward = float(np.mean(step_rewards_arr))
            total_profit = float(np.sum(step_profits_arr))  # episode内所有step的profit求和
            avg_price = float(np.mean(step_prices_arr))
            min_price = float(np.min(step_prices_arr))
            max_price = float(np.max(step_prices_arr))
            selection_rate = float(np.mean(step_selection_arr))
            episode_summary = {
                'episode_index': eval_idx + 1,
                'steps': len(step_records),
                'total_reward': total_reward,
                'avg_reward': avg_reward,
                'total_profit': total_profit,
                'avg_price': avg_price,
                'min_price': min_price,
                'max_price': max_price,
                'mean_selection_rate': selection_rate,
                'per_enterprise': per_enterprise_summary
            }
            eval_records.append(episode_summary)

            if (best_episode is None) or (total_reward > best_episode['episode_summary']['total_reward']):
                best_episode = {
                    'episode_summary': episode_summary,
                    'step_records': step_records
                }

        if not eval_records:
            return

        # 对多个episode的结果求平均（遵循TaxAI/EconGym标准）
        total_rewards = [rec['total_reward'] for rec in eval_records]
        total_profits = [rec['total_profit'] for rec in eval_records]
        avg_prices = [rec['avg_price'] for rec in eval_records]

        self.evaluation_summary = {
            'eval_episodes': len(eval_records),
            'avg_total_reward': float(np.mean(total_rewards)),
            'avg_total_profit': float(np.mean(total_profits)),
            'avg_price': float(np.mean(avg_prices)),
            'best_episode_index': best_episode['episode_summary']['episode_index'] if best_episode else None,
            'best_episode_total_reward': best_episode['episode_summary']['total_reward'] if best_episode else None,
            'records': eval_records
        }
        self.best_eval_episode = best_episode

        # 关键修改：使用多episode平均值构建final_strategy，而非best_episode
        # 这与TaxAI和EconGym的标准做法一致
        self.final_strategy = self._build_final_strategy_from_average(all_episodes_per_enterprise, eval_records)

    def _build_final_strategy_from_average(self, all_episodes_per_enterprise, eval_records):
        """
        基于多个评估episode的平均值构建final_strategy

        遵循TaxAI和EconGym的标准做法：
        - 对多个评估episode的结果求平均值
        - 使用平均值作为最终策略，而非单个最佳episode

        Args:
            all_episodes_per_enterprise: 所有episode的per_enterprise数据
            eval_records: 所有episode的summary记录

        Returns:
            final_strategy字典，包含平均值
        """
        n_enterprises = self.env.n_enterprises

        # 对每个企业的数据求平均值
        final_state = {'enterprises': []}
        for idx in range(n_enterprises):
            # 提取该企业在所有episode中的数据
            prices = np.array(all_episodes_per_enterprise['prices'][idx])
            rewards = np.array(all_episodes_per_enterprise['rewards'][idx])
            profits = np.array(all_episodes_per_enterprise['profits'][idx])
            selection = np.array(all_episodes_per_enterprise['selection'][idx])
            price_adv = np.array(all_episodes_per_enterprise['price_rank_advantage'][idx])

            # 计算平均值
            avg_price = float(np.mean(prices))
            avg_reward = float(np.mean(rewards))
            avg_profit = float(np.mean(profits))
            avg_selection = float(np.mean(selection))
            avg_price_adv = float(np.mean(price_adv))

            cost = float(self.env.costs[idx, 0])

            final_state['enterprises'].append({
                'enterprise_id': idx + 1,
                'enterprise_name': self.env.enterprise_names[idx],
                'final_bid_price': avg_price,
                'cost': cost,
                'final_profit': avg_profit,
                'final_reward': avg_reward,
                'price_rank_advantage': avg_price_adv,
                'selection_probability': avg_selection,  # episode级别中选概率（timestep中选次数/总timestep数）
                'selection_consistency': float(max(avg_selection, 1 - avg_selection)),  # 策略稳定性指标
                'price_reduction_pct': float((self.env.Pmax - avg_price) / self.env.Pmax * 100),
                'profit_margin_pct': float((avg_price - cost) / avg_price * 100) if avg_price > 0 else 0.0
            })

        # 计算总体指标（从evaluation_summary中获取）
        final_state['total_profit'] = self.evaluation_summary['avg_total_profit']
        final_state['total_reward'] = self.evaluation_summary['avg_total_reward']
        final_state['avg_price'] = self.evaluation_summary['avg_price']

        # 计算平均price_rank_advantage
        all_price_advs = [ent['price_rank_advantage'] for ent in final_state['enterprises']]
        final_state['avg_price_rank_advantage'] = float(np.mean(all_price_advs))

        # 计算平均中选概率
        all_selection_probs = [ent['selection_probability'] for ent in final_state['enterprises']]
        final_state['avg_selection_probability'] = float(np.mean(all_selection_probs))

        strategy = {
            'episode': self.n_episodes,
            'eval_episodes': self.evaluation_summary['eval_episodes'],
            'aggregation_method': 'multi_episode_average',  # 标记使用的聚合方法
            'initial_state': self.initial_state,
            'final_state': final_state
        }

        # 计算改进幅度
        if self.initial_state:
            initial_avg_price = self.initial_state.get('avg_price', 0.0)
            initial_total_profit = self.initial_state.get('total_profit', 0.0)
            strategy['improvement'] = {
                'profit_improvement': float(final_state['total_profit'] - initial_total_profit),
                'profit_improvement_pct': float(
                    (final_state['total_profit'] - initial_total_profit) / max(abs(initial_total_profit), 1e-6) * 100
                ),
                'price_change': float(final_state['avg_price'] - initial_avg_price),
                'price_change_pct': float(
                    (final_state['avg_price'] - initial_avg_price) / max(abs(initial_avg_price), 1e-6) * 100
                ) if initial_avg_price != 0 else None
            }

        return strategy

    def _build_final_strategy_from_eval(self, best_episode):
        """
        将最佳评估回合转换为final_strategy结构

        注意：此函数保留用于向后兼容，但不再作为主要的final_strategy构建方法
        新的标准做法是使用_build_final_strategy_from_average
        """
        final_step = best_episode['step_records'][-1]
        prices = np.array(final_step['prices'])
        profits = np.array(final_step['profits'])
        rewards = np.array(final_step['rewards'])
        price_rank_adv = np.array(final_step['price_rank_advantage'])
        selection = np.array(final_step['selection'])

        # 计算episode级别的selection_probability（从所有step_records计算）
        all_selections = np.array([step['selection'] for step in best_episode['step_records']])
        episode_selection_probs = np.mean(all_selections, axis=0)  # shape: (n_enterprises,)

        final_state = {'enterprises': []}
        for i in range(self.env.n_enterprises):
            cost = float(self.env.costs[i, 0])
            bid_price = float(prices[i])
            selection_prob = float(episode_selection_probs[i])
            selection_consistency = float(max(selection_prob, 1 - selection_prob))
            final_state['enterprises'].append({
                'enterprise_id': i + 1,
                'enterprise_name': self.env.enterprise_names[i],
                'final_bid_price': bid_price,
                'cost': cost,
                'final_profit': float(profits[i]),
                'final_reward': float(rewards[i]),
                'price_rank_advantage': float(price_rank_adv[i]),
                'final_selection_status': int(selection[i]),  # 最终timestep的0/1状态
                'selection_probability': selection_prob,  # episode级别中选概率
                'selection_consistency': selection_consistency,  # 策略稳定性指标
                'price_reduction_pct': float((self.env.Pmax - bid_price) / self.env.Pmax * 100),
                'profit_margin_pct': float((bid_price - cost) / bid_price * 100) if bid_price > 0 else 0.0
            })

        final_state['total_profit'] = float(best_episode['episode_summary']['total_profit'])
        final_state['total_reward'] = float(best_episode['episode_summary']['total_reward'])
        final_state['avg_price'] = float(best_episode['episode_summary']['avg_price'])
        final_state['avg_price_rank_advantage'] = float(np.mean(price_rank_adv))
        final_state['num_selected'] = int(np.sum(selection))

        strategy = {
            'episode': self.n_episodes,
            'evaluation_episode': best_episode['episode_summary']['episode_index'],
            'aggregation_method': 'best_episode',  # 标记使用的聚合方法
            'initial_state': self.initial_state,
            'final_state': final_state
        }

        if self.initial_state:
            initial_avg_price = self.initial_state.get('avg_price', 0.0)
            initial_total_profit = self.initial_state.get('total_profit', 0.0)
            strategy['improvement'] = {
                'profit_improvement': float(final_state['total_profit'] - initial_total_profit),
                'profit_improvement_pct': float(
                    (final_state['total_profit'] - initial_total_profit) / max(abs(initial_total_profit), 1e-6) * 100
                ),
                'price_change': float(final_state['avg_price'] - initial_avg_price),
                'price_change_pct': float(
                    (final_state['avg_price'] - initial_avg_price) / max(abs(initial_avg_price), 1e-6) * 100
                ) if initial_avg_price != 0 else None
            }

        return strategy

    def _build_formatted_json(self):
        """
        构建带metadata和格式化数字的JSON结构

        适配新的final_strategy结构：
        - 支持multi_episode_average方法（包含标准差）
        - 支持best_episode方法（向后兼容）
        """
        # 提取初始状态和最终状态的企业数据
        initial_enterprises = self.final_strategy.get('initial_state', {}).get('enterprises', [])
        final_enterprises = self.final_strategy['final_state']['enterprises']
        aggregation_method = self.final_strategy.get('aggregation_method', 'unknown')

        # 构建enterprises字典
        enterprises_dict = {}
        for i in range(len(final_enterprises)):
            initial_ent = initial_enterprises[i] if i < len(initial_enterprises) else {}
            final_ent = final_enterprises[i]

            # 提取初始状态数据
            initial_bid_price = round(initial_ent.get('initial_bid_price', 0), 3)
            initial_reward = 0.0  # 初始奖励总是0
            initial_price_rank_advantage = round(initial_ent.get('initial_price_rank_advantage', 0), 3)

            # 提取最终状态数据（根据聚合方法不同，字段可能不同）
            final_bid_price = round(final_ent.get('final_bid_price', 0), 3)
            final_reward = round(final_ent.get('final_reward', 0), 3)
            final_price_rank_advantage = round(final_ent.get('price_rank_advantage', 0), 3)
            final_profit = round(final_ent.get('final_profit', 0), 3)

            # 计算变化
            price_change = round(final_bid_price - initial_bid_price, 3)
            reward_change = round(final_reward - initial_reward, 3)
            price_rank_advantage_change = round(final_price_rank_advantage - initial_price_rank_advantage, 3)

            # 获取真实报价（从输入Excel文件）
            enterprise_name = final_ent['enterprise_name']
            real_bid_price = self.real_bid_prices.get(enterprise_name, None)

            # 基础字段
            ent_dict = {
                'enterprise_id': final_ent['enterprise_id'],
                'enterprise_name': enterprise_name,
                'cost': round(final_ent['cost'], 3),
                'real_bid_price': round(real_bid_price, 3) if real_bid_price is not None else None,
                'initial_state_bid_price': initial_bid_price,
                'initial_state_reward': initial_reward,
                'initial_state_price_rank_advantage': initial_price_rank_advantage,
                'final_state_bid_price': final_bid_price,
                'final_state_reward': final_reward,
                'final_state_price_rank_advantage': final_price_rank_advantage,
                'final_state_profit': final_profit,
                'price_change': price_change,
                'reward_change': reward_change,
                'price_rank_advantage_change': price_rank_advantage_change
            }

            # 根据聚合方法添加不同的字段
            if aggregation_method == 'multi_episode_average':
                # 多episode平均方法：添加selection_rate
                ent_dict['final_selection_rate'] = round(final_ent.get('final_selection_rate', 0), 3)
            else:
                # best_episode方法：使用final_selection_status
                ent_dict['final_selection_status'] = final_ent.get('final_selection_status', 0)

            enterprises_dict[f'enterprise_{i+1}'] = ent_dict

        # 构建summary
        initial_state = self.final_strategy.get('initial_state', {})
        final_state = self.final_strategy['final_state']

        summary = {
            'initial_state_avg_price': round(initial_state.get('avg_price', 0), 3),
            'initial_state_avg_reward': 0.0,
            'initial_state_avg_price_rank_advantage': round(initial_state.get('avg_price_rank_advantage', 0), 3),
            'final_state_avg_price': round(final_state.get('avg_price', 0), 3),
            'final_state_avg_reward': round(final_state.get('total_reward', 0) / len(final_enterprises), 3),
            'final_state_avg_price_rank_advantage': round(final_state.get('avg_price_rank_advantage', 0), 3),
            'final_state_total_profit': round(final_state.get('total_profit', 0), 3),
            'final_state_avg_profit': round(final_state.get('total_profit', 0) / len(final_enterprises), 3),
            'avg_price_change': round(final_state.get('avg_price', 0) - initial_state.get('avg_price', 0), 3),
            'avg_reward_change': round(final_state.get('total_reward', 0) / len(final_enterprises), 3),
            'avg_price_rank_advantage_change': round(final_state.get('avg_price_rank_advantage', 0) - initial_state.get('avg_price_rank_advantage', 0), 3)
        }

        # 根据聚合方法添加不同的summary字段
        if aggregation_method == 'multi_episode_average':
            summary['final_state_avg_selection_rate'] = round(final_state.get('avg_selection_rate', 0), 3)
        else:
            summary['final_state_num_selected'] = final_state.get('num_selected', 0)

        # 构建完整的JSON结构
        # 根据聚合方法构建不同的变量定义
        variable_definitions = {
            'enterprise_id': '企业编号',
            'enterprise_name': '企业名称',
            'cost': '企业成本（元）',
            'real_bid_price': '真实报价（元）- 从输入Excel文件读取的企业实际报价',
            'initial_state_bid_price': '初始报价（元）',
            'initial_state_reward': '初始奖励',
            'initial_state_price_rank_advantage': '初始价格排位优势系数（0-1）',
            'final_state_bid_price': '最终报价（元）- 多个评估episode的平均值' if aggregation_method == 'multi_episode_average' else '最终报价（元）',
            'final_state_reward': '最终奖励 - 多个评估episode的平均值' if aggregation_method == 'multi_episode_average' else '最终奖励',
            'final_state_price_rank_advantage': '最终价格排位优势系数（0-1）- 多个评估episode的平均值' if aggregation_method == 'multi_episode_average' else '最终价格排位优势系数（0-1）',
            'final_state_profit': '最终利润（元）- 多个评估episode的平均值' if aggregation_method == 'multi_episode_average' else '最终利润（元）',
            'price_change': '报价变化（元）',
            'reward_change': '奖励变化',
            'price_rank_advantage_change': '价格排位优势系数变化'
        }

        # 根据聚合方法添加特定的变量定义
        if aggregation_method == 'multi_episode_average':
            variable_definitions['final_selection_rate'] = '中选率（0-1）- 在多个评估episode中被选中的比例'
        else:
            variable_definitions['final_selection_status'] = '最终中选状态（0或1，1表示中选）'

        formatted_json = {
            'metadata': {
                'document_version': '3.0',  # 升级版本号以反映新的输出逻辑
                'generation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'aggregation_method': aggregation_method,
                'description': f'药品集采训练最终策略 - 基于{aggregation_method}方法聚合多个评估episode的结果' if aggregation_method == 'multi_episode_average' else '药品集采训练最终策略 - 基于最佳episode的结果',
                'note': '遵循TaxAI和EconGym的标准输出规范：使用多个评估episode的平均值作为最终策略，而非单个最佳episode' if aggregation_method == 'multi_episode_average' else '使用单个最佳episode的结果（向后兼容模式）',
                'variable_definitions': variable_definitions,
                'environment_parameters': {
                    'Q0': f'{float(np.asarray(self.env.Q0).item()):.3f} (集采需求量)',
                    'rho': f'{float(np.asarray(self.env.rho).item()):.3f} (集采分配比例)',
                    'x': f'{int(np.asarray(self.env.x).item())} (中标企业数)',
                    'Qe': f'{float(np.asarray(self.env.Qe).item()):.3f} (非集采需求)',
                    'omega': [float(np.asarray(self.env.omega[i, 0]).item()) for i in range(self.env.n_enterprises)],
                    'omega_description': '价格联动系数 (per-enterprise数组，对应各企业)',
                    'Pmax': f'{float(np.asarray(self.env.Pmax).item()):.3f} (最高限价)',
                    'alpha': f'{float(self.env.alpha):.3f} (价格敏感度)'
                }
            },
            'episode': self.final_strategy['episode'],
            'enterprises': enterprises_dict,
            'summary': summary
        }

        # 添加聚合方法相关的元数据
        if aggregation_method == 'multi_episode_average':
            formatted_json['eval_episodes'] = self.final_strategy.get('eval_episodes', 0)
        elif 'evaluation_episode' in self.final_strategy:
            formatted_json['evaluation_episode'] = self.final_strategy['evaluation_episode']

        # 添加评估摘要和最佳episode信息
        if self.evaluation_summary:
            formatted_json['evaluation_summary'] = round_float(self.evaluation_summary)
        if self.best_eval_episode:
            formatted_json['best_episode_summary'] = round_float(self.best_eval_episode['episode_summary'])
            formatted_json['best_episode_step_metrics'] = round_float(self.best_eval_episode['step_records'])

        return formatted_json

    def _save_results(self):
        """Save training results to JSON and Excel"""
        # 只保存最终策略到JSON（删除training_history.json）
        if self.final_strategy:
            # 附加运行耗时信息
            if self.run_time_seconds is None:
                self.run_time_seconds = time.time() - self.run_start_time
            self.final_strategy['run_time_seconds'] = float(self.run_time_seconds)

            # 构建带metadata的JSON结构
            formatted_json = self._build_formatted_json()

            # 将耗时信息写入输出
            formatted_json['run_time_seconds'] = float(self.run_time_seconds)
            formatted_json['run_time_human'] = f"{self.run_time_seconds/60:.2f} min"

            # For LLM agent, add dialogue history
            if hasattr(self.agent, 'name') and self.agent.name == 'llm':
                formatted_json['dialogue_history'] = self.agent.dialogue_history

            final_strategy_path = self.json_dir / "final_strategy.json"
            with open(final_strategy_path, 'w', encoding='utf-8') as f:
                json.dump(formatted_json, f, indent=2, ensure_ascii=False)
            print(f"Final strategy saved to: {final_strategy_path}")
            if self.evaluation_summary:
                eval_summary_path = self.json_dir / "evaluation_summary.json"
                with open(eval_summary_path, 'w', encoding='utf-8') as f:
                    json.dump(round_float(self.evaluation_summary), f, indent=2, ensure_ascii=False)
                print(f"Evaluation summary saved to: {eval_summary_path}")
            if self.best_eval_episode:
                best_timeseries_path = self.json_dir / "best_episode_timeseries.json"
                with open(best_timeseries_path, 'w', encoding='utf-8') as f:
                    json.dump(round_float(self.best_eval_episode['step_records']), f, indent=2, ensure_ascii=False)
                print(f"Best episode timeseries saved to: {best_timeseries_path}")

        # Save to Excel
        try:
            import pandas as pd

            # Create DataFrame with episode-level data
            # For LLM, actor_loss and critic_loss may be empty
            df_data = {
                'episode': range(1, len(self.training_history['episode_rewards']) + 1),
                'total_reward': self.training_history['episode_rewards'],
                'episode_length': self.training_history['episode_lengths'],
                'value_clip_fraction': self.training_history['value_clip_fraction'],
                'grad_norm': self.training_history['grad_norm'],
                'auto_tune_flag': self.training_history['auto_tune_flag'],
                'run_time_seconds': [self.run_time_seconds] * len(self.training_history['episode_rewards']) if self.run_time_seconds else []
            }

            # Only add loss columns if they exist (not for LLM)
            if len(self.training_history['actor_losses']) > 0:
                df_data['actor_loss'] = self.training_history['actor_losses']
            if len(self.training_history['critic_losses']) > 0:
                df_data['critic_loss'] = self.training_history['critic_losses']
            if len(self.training_history['clip_fraction']) > 0:
                df_data['clip_fraction'] = self.training_history['clip_fraction']
            if len(self.training_history['approx_kl']) > 0:
                df_data['approx_kl'] = self.training_history['approx_kl']
            if len(self.training_history['entropy']) > 0:
                df_data['entropy'] = self.training_history['entropy']
            if len(self.training_history['explained_variance']) > 0:
                df_data['explained_variance'] = self.training_history['explained_variance']

            df_episodes = pd.DataFrame(df_data)

            # Add derived metrics for fair cross-algorithm comparison
            try:
                if 'total_reward' in df_episodes.columns:
                    df_episodes['avg_reward_per_enterprise'] = df_episodes['total_reward'] / float(self.env.n_enterprises)
            except Exception:
                pass

            # Add per-enterprise rewards
            for i in range(self.env.n_enterprises):
                df_episodes[f'enterprise_{i+1}_reward'] = self.training_history['enterprise_rewards'][i]
                df_episodes[f'enterprise_{i+1}_profit'] = self.training_history['enterprise_profits'][i]
                df_episodes[f'enterprise_{i+1}_selection_prob'] = self.training_history['enterprise_selection_probabilities'][i]
                df_episodes[f'enterprise_{i+1}_price_rank_adv'] = self.training_history['enterprise_price_rank_advantages'][i]

            # 保存episode级别的数据
            excel_path = self.excel_dir / "training_results.xlsx"
            df_episodes.to_excel(excel_path, index=False)
            print(f"Episode-level results saved to: {excel_path}")

            # 删除detailed_timesteps.xlsx的生成（避免文件过大）

            # 保存最终策略到Excel
            if self.final_strategy:
                # 创建初始状态和最终状态的对比表
                initial_enterprises = self.final_strategy.get('initial_state', {}).get('enterprises', [])
                final_enterprises = self.final_strategy['final_state']['enterprises']
                aggregation_method = self.final_strategy.get('aggregation_method', 'unknown')

                comparison_data = []
                for i in range(len(final_enterprises)):
                    # 基础行数据
                    row = {
                        'enterprise_id': final_enterprises[i]['enterprise_id'],
                        'enterprise_name': final_enterprises[i]['enterprise_name'],
                        'cost': final_enterprises[i]['cost'],
                        'initial_bid_price': initial_enterprises[i]['initial_bid_price'] if i < len(initial_enterprises) else '-',
                        'final_bid_price': final_enterprises[i]['final_bid_price'],
                        'initial_profit': initial_enterprises[i]['initial_profit'] if i < len(initial_enterprises) else '-',
                        'final_profit': final_enterprises[i]['final_profit'],
                        'final_reward': final_enterprises[i]['final_reward'],
                        'price_rank_advantage': final_enterprises[i]['price_rank_advantage'],
                        'price_reduction_pct': final_enterprises[i]['price_reduction_pct'],
                        'profit_margin_pct': final_enterprises[i]['profit_margin_pct'],
                        'run_time_seconds': self.run_time_seconds
                    }

                    # 根据聚合方法添加不同的字段
                    if aggregation_method == 'multi_episode_average':
                        # 多episode平均方法：添加selection_rate
                        row['final_selection_rate'] = final_enterprises[i].get('final_selection_rate', 0)
                    else:
                        # best_episode方法：使用final_selection_status
                        row['final_selection_status'] = final_enterprises[i].get('final_selection_status', 0)

                    comparison_data.append(row)

                # 添加汇总行
                summary_row = {
                    'enterprise_id': 'TOTAL',
                    'enterprise_name': '汇总',
                    'cost': '-',
                    'initial_bid_price': self.final_strategy.get('initial_state', {}).get('avg_price', '-'),
                    'final_bid_price': self.final_strategy['final_state']['avg_price'],
                    'initial_profit': self.final_strategy.get('initial_state', {}).get('total_profit', '-'),
                    'final_profit': self.final_strategy['final_state']['total_profit'],
                    'final_reward': self.final_strategy['final_state']['total_reward'],
                    'price_rank_advantage': self.final_strategy['final_state']['avg_price_rank_advantage'],
                    'price_reduction_pct': '-',
                    'profit_margin_pct': '-',
                    'run_time_seconds': self.run_time_seconds
                }

                # 根据聚合方法添加汇总行的不同字段
                if aggregation_method == 'multi_episode_average':
                    summary_row['final_selection_rate'] = self.final_strategy['final_state'].get('avg_selection_rate', 0)
                else:
                    summary_row['final_selection_status'] = self.final_strategy['final_state'].get('num_selected', '-')

                comparison_data.append(summary_row)

                df_final = pd.DataFrame(comparison_data)
                final_excel_path = self.excel_dir / "final_strategy.xlsx"
                df_final.to_excel(final_excel_path, index=False)
                print(f"Final strategy saved to: {final_excel_path}")
            if self.evaluation_summary:
                eval_records = self.evaluation_summary.get('records', [])
                if eval_records:
                    df_eval = pd.DataFrame(eval_records)
                    eval_excel_path = self.excel_dir / "evaluation_summary.xlsx"
                    df_eval.to_excel(eval_excel_path, index=False)
                    print(f"Evaluation episodes saved to: {eval_excel_path}")
                if self.best_eval_episode:
                    df_best_steps = pd.DataFrame(self.best_eval_episode['step_records'])
                    best_steps_path = self.excel_dir / "best_episode_steps.xlsx"
                    df_best_steps.to_excel(best_steps_path, index=False)
                    print(f"Best episode step metrics saved to: {best_steps_path}")

        except ImportError:
            print("Warning: pandas not available, skipping Excel export")
        
    def _generate_plots(self):
        """Generate training plots - 2x2 layout with improved styling"""
        try:
            import matplotlib
            matplotlib.use('Agg')  # Use non-interactive backend
            import matplotlib.pyplot as plt
            import seaborn as sns

            # 在绘图函数内部也抑制字体警告
            warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib.font_manager')

            # 设置美化样式（与其他图表保持一致）
            plt.style.use('seaborn-v0_8-whitegrid')
            _apply_cjk_font()  # 重新应用中文字体（plt.style.use会重置rcParams）
            sns.set_palette("husl")

            # 配置matplotlib参数以获得更好的外观（不覆盖字体设置）
            plt.rcParams.update({
                'font.size': 12,
                'axes.titlesize': 14,
                'axes.labelsize': 13,
                'xtick.labelsize': 11,
                'ytick.labelsize': 11,
                'legend.fontsize': 10,
                'figure.titlesize': 16,
                'lines.linewidth': 2.5,
                'lines.markersize': 6,
                'axes.linewidth': 1.2,
                'grid.linewidth': 0.8,
                'grid.alpha': 0.3,
                'axes.grid': True,
                'axes.axisbelow': True,
            })

            # Check if we have loss data (not for LLM)
            has_loss_data = len(self.training_history['actor_losses']) > 0

            # Create figure layout based on whether we have loss data
            if has_loss_data:
                # 2x2 layout for RL algorithms
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                ax1, ax2, ax3, ax4 = axes.flatten()
            else:
                # 1x2 layout for LLM (no loss plots)
                fig, axes = plt.subplots(1, 2, figsize=(16, 6))
                ax1, ax2 = axes.flatten()

            episodes = range(1, len(self.training_history['episode_rewards']) + 1)

            # ========== Subplot 1: Total Reward over Episodes ==========
            ax1.plot(episodes, self.training_history['episode_rewards'],
                    alpha=0.7, linewidth=2.5, label='Episode Reward', color='#3498db')

            ax1.set_xlabel('Episode', fontsize=13, fontweight='bold')
            ax1.set_ylabel('Total Reward', fontsize=13, fontweight='bold')
            ax1.set_title('Total Reward over Episodes', fontsize=14, fontweight='bold', pad=10)
            ax1.legend(fontsize=10, framealpha=0.9, loc='best')
            ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            # ========== Subplot 2: Per-Enterprise Rewards ==========
            colors = sns.color_palette("husl", self.env.n_enterprises)
            for i in range(self.env.n_enterprises):
                rewards = self.training_history['enterprise_rewards'][i]
                ax2.plot(episodes, rewards, alpha=0.7, linewidth=2.2,
                        label=f'Enterprise {i+1}', color=colors[i])

            ax2.set_xlabel('Episode', fontsize=13, fontweight='bold')
            ax2.set_ylabel('Reward', fontsize=13, fontweight='bold')
            ax2.set_title('Per-Enterprise Rewards', fontsize=14, fontweight='bold', pad=10)
            ax2.legend(fontsize=10, framealpha=0.9, loc='best', ncol=2)
            ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            # Only plot losses if available (not for LLM)
            if has_loss_data:
                # ========== Subplot 3: Actor Loss ==========
                ax3.plot(episodes, self.training_history['actor_losses'],
                        color='#2ecc71', alpha=0.7, linewidth=2.5, label='Actor Loss')

                ax3.set_xlabel('Episode', fontsize=13, fontweight='bold')
                ax3.set_ylabel('Actor Loss', fontsize=13, fontweight='bold')
                ax3.set_title('Actor Loss over Episodes', fontsize=14, fontweight='bold', pad=10)
                ax3.legend(fontsize=10, framealpha=0.9, loc='best')
                ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

                # ========== Subplot 4: Critic Loss ==========
                ax4.plot(episodes, self.training_history['critic_losses'],
                        color='#e67e22', alpha=0.7, linewidth=2.5, label='Critic Loss')

                ax4.set_xlabel('Episode', fontsize=13, fontweight='bold')
                ax4.set_ylabel('Critic Loss', fontsize=13, fontweight='bold')
                ax4.set_title('Critic Loss over Episodes', fontsize=14, fontweight='bold', pad=10)
                ax4.legend(fontsize=10, framealpha=0.9, loc='best')
                ax4.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            # Add overall title with algorithm name
            algo_name = self.agent.name.upper() if hasattr(self.agent, 'name') else 'PPO'
            fig.suptitle(f'{algo_name} Training Results - {self.drug_id}',
                        fontsize=16, fontweight='bold', y=0.995)

            plt.tight_layout(rect=[0, 0, 1, 0.99])
            plt.savefig(self.figures_dir / 'combined_training_results.png', dpi=300, bbox_inches='tight')
            plt.close()

            # ========== 新增：企业训练过程综合可视化（利润、价格优势、中选概率） ==========
            self._generate_enterprise_training_visualization()

            # ========== 新增：生成Smooth版本的训练曲线图 ==========
            self._generate_smooth_plots()

            print(f"Combined training plot saved to: {self.figures_dir / 'combined_training_results.png'}")
            print(f"Smoothed training plot saved to: {self.figures_dir / 'combined_training_results_smoothed.png'}")

        except ImportError as e:
            print(f"Warning: matplotlib not available, skipping plot generation: {e}")

    def _smooth_curve(self, data, window_size=50):
        """
        使用移动平均对曲线进行平滑处理

        参数:
            data: 原始数据列表或numpy数组
            window_size: 滑动窗口大小，默认50

        返回:
            smoothed_data: 平滑后的数据
            std_data: 标准差数据（用于置信区间）
        """
        import numpy as np
        if len(data) == 0:
            return [], []

        # 将None填充为nan，避免均值计算报错
        data = np.array([np.nan if d is None else d for d in data], dtype=np.float32)
        n = len(data)

        # 如果数据长度小于窗口大小，使用较小的窗口
        window_size = min(window_size, max(1, n // 10))

        smoothed_data = np.zeros(n)
        std_data = np.zeros(n)

        for i in range(n):
            # 计算窗口范围
            start = max(0, i - window_size // 2)
            end = min(n, i + window_size // 2 + 1)
            window_data = data[start:end]

            # 计算均值和标准差
            smoothed_data[i] = np.nanmean(window_data)
            std_data[i] = np.nanstd(window_data)

        return smoothed_data, std_data

    def _generate_smooth_plots(self):
        """
        生成平滑后的训练曲线图，包含置信区间阴影
        参考OpenAI Spinning Up和强化学习论文的标准可视化方法
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            import numpy as np

            # 在绘图函数内部也抑制字体警告
            warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib.font_manager')

            # 设置美化样式
            plt.style.use('seaborn-v0_8-whitegrid')
            _apply_cjk_font()  # 重新应用中文字体（plt.style.use会重置rcParams）
            sns.set_palette("husl")

            # 配置matplotlib参数以获得更好的外观（不覆盖字体设置）
            plt.rcParams.update({
                'font.size': 12,
                'axes.titlesize': 14,
                'axes.labelsize': 13,
                'xtick.labelsize': 11,
                'ytick.labelsize': 11,
                'legend.fontsize': 10,
                'figure.titlesize': 16,
                'lines.linewidth': 2.5,
                'lines.markersize': 6,
                'axes.linewidth': 1.2,
                'grid.linewidth': 0.8,
                'grid.alpha': 0.3,
                'axes.grid': True,
                'axes.axisbelow': True,
            })

            # 检查是否有loss数据
            has_loss_data = len(self.training_history['actor_losses']) > 0

            # 根据是否有loss数据创建图形布局
            if has_loss_data:
                # 2x2布局用于RL算法
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                ax1, ax2, ax3, ax4 = axes.flatten()
            else:
                # 1x2布局用于LLM
                fig, axes = plt.subplots(1, 2, figsize=(16, 6))
                ax1, ax2 = axes.flatten()

            episodes = np.array(range(1, len(self.training_history['episode_rewards']) + 1))

            # ========== 子图1: 总奖励随Episode变化（平滑版本） ==========
            rewards = np.array(self.training_history['episode_rewards'])
            smoothed_rewards, std_rewards = self._smooth_curve(rewards)

            # 绘制原始数据（半透明）
            ax1.plot(episodes, rewards, alpha=0.2, linewidth=1.0,
                    color='#3498db', label='Raw Data')

            # 绘制平滑曲线
            ax1.plot(episodes, smoothed_rewards, alpha=0.9, linewidth=2.5,
                    color='#2c3e50', label='Smoothed Curve', zorder=10)

            # 添加置信区间阴影（±1标准差）
            ax1.fill_between(episodes,
                            smoothed_rewards - std_rewards,
                            smoothed_rewards + std_rewards,
                            alpha=0.25, color='#3498db', label='Confidence Interval (±1σ)')

            ax1.set_xlabel('Episode', fontsize=13, fontweight='bold')
            ax1.set_ylabel('Total Reward', fontsize=13, fontweight='bold')
            ax1.set_title('Total Reward Trend (Smoothed)', fontsize=14, fontweight='bold', pad=10)
            ax1.legend(fontsize=10, framealpha=0.9, loc='best')
            ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            # ========== 子图2: 各企业奖励（平滑版本） ==========
            colors = sns.color_palette("husl", self.env.n_enterprises)

            for i in range(self.env.n_enterprises):
                enterprise_rewards = np.array(self.training_history['enterprise_rewards'][i])
                smoothed_ent_rewards, std_ent_rewards = self._smooth_curve(enterprise_rewards)

                # 绘制原始数据（半透明）
                ax2.plot(episodes, enterprise_rewards, alpha=0.15, linewidth=0.8,
                        color=colors[i])

                # 绘制平滑曲线
                ax2.plot(episodes, smoothed_ent_rewards, alpha=0.9, linewidth=2.2,
                        label=f'Enterprise {i+1}', color=colors[i], zorder=10)

                # 添加置信区间阴影
                ax2.fill_between(episodes,
                                smoothed_ent_rewards - std_ent_rewards,
                                smoothed_ent_rewards + std_ent_rewards,
                                alpha=0.15, color=colors[i])

            ax2.set_xlabel('Episode', fontsize=13, fontweight='bold')
            ax2.set_ylabel('Reward', fontsize=13, fontweight='bold')
            ax2.set_title('Per-Enterprise Rewards (Smoothed)', fontsize=14, fontweight='bold', pad=10)
            ax2.legend(fontsize=10, framealpha=0.9, loc='best', ncol=2)
            ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            # 仅在有loss数据时绘制loss图（不适用于LLM）
            if has_loss_data:
                # ========== 子图3: Actor Loss（平滑版本） ==========
                actor_losses = np.array(self.training_history['actor_losses'])
                smoothed_actor_losses, std_actor_losses = self._smooth_curve(actor_losses)

                # 绘制原始数据（半透明）
                ax3.plot(episodes, actor_losses, alpha=0.2, linewidth=1.0,
                        color='#2ecc71', label='Raw Data')

                # 绘制平滑曲线
                ax3.plot(episodes, smoothed_actor_losses, alpha=0.9, linewidth=2.5,
                        color='#27ae60', label='Smoothed Curve', zorder=10)

                # 添加置信区间阴影
                ax3.fill_between(episodes,
                                smoothed_actor_losses - std_actor_losses,
                                smoothed_actor_losses + std_actor_losses,
                                alpha=0.25, color='#2ecc71', label='Confidence Interval (±1σ)')

                ax3.set_xlabel('Episode', fontsize=13, fontweight='bold')
                ax3.set_ylabel('Actor Loss', fontsize=13, fontweight='bold')
                ax3.set_title('Actor Loss Trend (Smoothed)', fontsize=14, fontweight='bold', pad=10)
                ax3.legend(fontsize=10, framealpha=0.9, loc='best')
                ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

                # ========== 子图4: Critic Loss（平滑版本） ==========
                critic_losses = np.array(self.training_history['critic_losses'])
                smoothed_critic_losses, std_critic_losses = self._smooth_curve(critic_losses)

                # 绘制原始数据（半透明）
                ax4.plot(episodes, critic_losses, alpha=0.2, linewidth=1.0,
                        color='#e67e22', label='Raw Data')

                # 绘制平滑曲线
                ax4.plot(episodes, smoothed_critic_losses, alpha=0.9, linewidth=2.5,
                        color='#d35400', label='Smoothed Curve', zorder=10)

                # 添加置信区间阴影
                ax4.fill_between(episodes,
                                smoothed_critic_losses - std_critic_losses,
                                smoothed_critic_losses + std_critic_losses,
                                alpha=0.25, color='#e67e22', label='Confidence Interval (±1σ)')

                ax4.set_xlabel('Episode', fontsize=13, fontweight='bold')
                ax4.set_ylabel('Critic Loss', fontsize=13, fontweight='bold')
                ax4.set_title('Critic Loss Trend (Smoothed)', fontsize=14, fontweight='bold', pad=10)
                ax4.legend(fontsize=10, framealpha=0.9, loc='best')
                ax4.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            # 添加总标题
            algo_name = self.agent.name.upper() if hasattr(self.agent, 'name') else 'PPO'
            fig.suptitle(f'{algo_name} Training Results (Smoothed) - {self.drug_id}',
                        fontsize=16, fontweight='bold', y=0.995)

            plt.tight_layout(rect=[0, 0, 1, 0.99])
            plt.savefig(self.figures_dir / 'combined_training_results_smoothed.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

        except ImportError as e:
            print(f"Warning: matplotlib not available for smooth plots: {e}")

    def _generate_enterprise_training_visualization(self):
        """
        生成企业训练过程可视化图表
        2行×5列布局：
        - Row 1: 整体企业汇总数据（平均值，无±1标准差）
        - Row 2: 各个企业的个体数据
        - 5列: RMSE, ACC, Bid Price, Profit, 中选概率
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            import numpy as np

            # 在绘图函数内部也抑制字体警告
            warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib.font_manager')

            # 设置美化样式（与其他图表保持一致）
            plt.style.use('seaborn-v0_8-whitegrid')
            _apply_cjk_font()  # 重新应用中文字体（plt.style.use会重置rcParams）
            sns.set_palette("husl")

            # 配置matplotlib参数以获得更好的外观（不覆盖字体设置）
            plt.rcParams.update({
                'font.size': 10,
                'axes.titlesize': 12,
                'axes.labelsize': 10,
                'xtick.labelsize': 9,
                'ytick.labelsize': 9,
                'legend.fontsize': 8,
                'figure.titlesize': 14,
                'lines.linewidth': 2.0,
                'lines.markersize': 5,
                'axes.linewidth': 1.0,
                'grid.linewidth': 0.6,
                'grid.alpha': 0.3,
                'axes.grid': True,
                'axes.axisbelow': True,
            })

            n_enterprises = self.env.n_enterprises
            n_episodes = len(self.training_history['episode_rewards'])
            episodes = np.array(range(1, n_episodes + 1))
            algo_name = self.agent.name.upper() if hasattr(self.agent, 'name') else 'ALGORITHM'

            # 获取真实报价和真实中选状态
            real_prices = np.array([self.real_bid_prices.get(name, np.nan)
                                   for name in self.env.enterprise_names])
            has_real_data = not np.any(np.isnan(real_prices))

            # 计算真实中选状态（基于真实报价排名）
            if has_real_data:
                real_sorted_indices = np.argsort(real_prices)
                real_selection = np.zeros(n_enterprises)
                real_selection[real_sorted_indices[:self.env.x]] = 1
            else:
                real_selection = None

            # 计算每个episode的RMSE和ACC
            rmse_per_episode = []
            acc_per_episode = []
            rmse_per_enterprise_per_episode = [[] for _ in range(n_enterprises)]
            acc_per_enterprise_per_episode = [[] for _ in range(n_enterprises)]

            for ep in range(n_episodes):
                # 获取该episode的预测价格
                pred_prices = np.array([self.training_history['enterprise_prices'][i][ep]
                                       for i in range(n_enterprises)])

                # 计算预测中选状态
                pred_sorted_indices = np.argsort(pred_prices)
                pred_selection = np.zeros(n_enterprises)
                pred_selection[pred_sorted_indices[:self.env.x]] = 1

                if has_real_data:
                    # RMSE（基于降幅比例）
                    pmax = float(self.env.Pmax)
                    pred_drop = (pmax - pred_prices) / pmax
                    real_drop = (pmax - real_prices) / pmax
                    rmse = np.sqrt(np.mean((pred_drop - real_drop) ** 2))
                    rmse_per_episode.append(rmse)

                    # 各企业的RMSE（单个企业的绝对误差）
                    for i in range(n_enterprises):
                        ent_rmse = abs(pred_drop[i] - real_drop[i])
                        rmse_per_enterprise_per_episode[i].append(ent_rmse)

                    # ACC（中选状态准确率）
                    acc = np.mean(pred_selection == real_selection)
                    acc_per_episode.append(acc)

                    # 各企业的ACC（单个企业是否匹配）
                    for i in range(n_enterprises):
                        ent_acc = 1.0 if pred_selection[i] == real_selection[i] else 0.0
                        acc_per_enterprise_per_episode[i].append(ent_acc)
                else:
                    rmse_per_episode.append(np.nan)
                    acc_per_episode.append(np.nan)
                    for i in range(n_enterprises):
                        rmse_per_enterprise_per_episode[i].append(np.nan)
                        acc_per_enterprise_per_episode[i].append(np.nan)

            # 定义5个指标的配置
            metrics_config = [
                {
                    'name': 'rmse',
                    'title': 'RMSE (Drop Ratio)',
                    'ylabel': 'RMSE',
                    'aggregate_data': np.array(rmse_per_episode),
                    'enterprise_data': rmse_per_enterprise_per_episode,
                    'color': '#E74C3C'
                },
                {
                    'name': 'acc',
                    'title': 'Accuracy',
                    'ylabel': 'ACC',
                    'aggregate_data': np.array(acc_per_episode),
                    'enterprise_data': acc_per_enterprise_per_episode,
                    'color': '#27AE60'
                },
                {
                    'name': 'price',
                    'title': 'Bid Price',
                    'ylabel': 'Price',
                    'data_key': 'enterprise_prices',
                    'color': '#3498DB'
                },
                {
                    'name': 'profit',
                    'title': 'Profit',
                    'ylabel': 'Profit',
                    'data_key': 'enterprise_profits',
                    'color': '#9B59B6'
                },
                {
                    'name': 'selection',
                    'title': 'Selection Probability',
                    'ylabel': 'Selection Probability',
                    'data_key': 'enterprise_selection_probabilities',
                    'color': '#F39C12'
                }
            ]

            # 创建2×5子图布局
            fig, axes = plt.subplots(2, 5, figsize=(28, 10))
            fig.suptitle(f'{algo_name} - Enterprise Training Metrics - {self.drug_id}',
                        fontsize=14, fontweight='bold', y=0.98)

            # 企业颜色配置
            enterprise_colors = sns.color_palette("husl", n_enterprises)

            # 遍历5个指标
            for col_idx, metric in enumerate(metrics_config):
                # ========== Row 1: 整体聚合视角（无±1标准差） ==========
                ax_aggregate = axes[0, col_idx]

                if 'aggregate_data' in metric:
                    # RMSE 和 ACC 使用预计算的聚合数据
                    avg_data = metric['aggregate_data']
                else:
                    # 其他指标从 training_history 计算
                    all_data = np.array([self.training_history[metric['data_key']][i]
                                        for i in range(n_enterprises)])
                    avg_data = np.mean(all_data, axis=0)

                # 绘制平均值曲线（无±1标准差阴影）
                ax_aggregate.plot(episodes, avg_data, color=metric['color'], linewidth=2.5,
                                 label=f'Average {metric["title"]}', alpha=0.9)

                # 设置标签和标题
                ax_aggregate.set_xlabel('Episode', fontsize=10, fontweight='bold')
                ax_aggregate.set_ylabel(metric['ylabel'], fontsize=10, fontweight='bold')
                ax_aggregate.set_title(f'{metric["title"]} (Overall)',
                                      fontsize=11, fontweight='bold', pad=8)

                # 添加网格和图例（图例放在图框内部）
                ax_aggregate.grid(True, alpha=0.3, linestyle='--', linewidth=0.6)
                ax_aggregate.legend(loc='upper right', fontsize=8, framealpha=0.9)

                # ========== Row 2: 各企业个体数据 ==========
                ax_individual = axes[1, col_idx]

                if 'enterprise_data' in metric:
                    # RMSE 和 ACC 使用预计算的per-enterprise数据
                    enterprise_data = metric['enterprise_data']
                else:
                    # 其他指标从 training_history 获取
                    enterprise_data = [self.training_history[metric['data_key']][i]
                                      for i in range(n_enterprises)]

                # 为每个企业绘制曲线
                for i in range(n_enterprises):
                    data = np.array(enterprise_data[i])
                    # 企业名称格式: "Enterprise {i+1}: {full_name}"
                    full_name = self.env.enterprise_names[i] if i < len(self.env.enterprise_names) else ''
                    label = f"Enterprise {i+1}: {full_name}"
                    ax_individual.plot(episodes, data, color=enterprise_colors[i], linewidth=1.8,
                                      alpha=0.8, label=label)

                # 设置标签和标题
                ax_individual.set_xlabel('Episode', fontsize=10, fontweight='bold')
                ax_individual.set_ylabel(metric['ylabel'], fontsize=10, fontweight='bold')
                ax_individual.set_title(f'{metric["title"]} (Per-Enterprise)',
                                       fontsize=11, fontweight='bold', pad=8)

                # 添加网格和图例（图例放在图框内部）
                ax_individual.grid(True, alpha=0.3, linestyle='--', linewidth=0.6)
                # 如果企业数量较多，使用较小字体和多列
                ncol = min(2, n_enterprises) if n_enterprises <= 6 else 3
                ax_individual.legend(loc='upper right', fontsize=7, framealpha=0.9, ncol=ncol)

            # 调整子图间距
            plt.tight_layout(rect=[0, 0, 1, 0.96])

            # 保存图表
            filename = 'enterprise_training_metrics.png'
            plt.savefig(self.figures_dir / filename, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  - {filename} saved (2x5 combined plot)")

            print(f"Enterprise training visualization completed (2 rows × 5 columns)")

        except Exception as e:
            print(f"Error generating enterprise training visualization: {str(e)}")

    def _plot_reward_distribution(self, tail_ratio=0.2):
        """
        绘制收敛阶段（默认后20%回合）的企业奖励与中选概率分布，解释企业间差异
        """
        # 需求调整：不再生成该图，直接跳过
        return
