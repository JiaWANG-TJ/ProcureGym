"""
Main entry point for Drug Procurement Multi-Agent RL Training
Supports IPPO and MAPPO algorithms
"""
import argparse
import os
import pandas as pd
import numpy as np
import torch
import random
import yaml
import warnings
import logging
from pathlib import Path

# 全局告警抑制，减少终端冗余输出（matplotlib重复配置、空切片等常见提示）
warnings.filterwarnings("ignore", category=UserWarning, message="Duplicate key.*matplotlibrc")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom <= 0 for slice")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
logging.getLogger('matplotlib').setLevel(logging.ERROR)

from env.drug_procurement_env import DrugProcurementEnv
from agents.ppo_agent import IPPOAgent, MAPPOAgent
from agents.llm_agent import LLMAgent
from agents.rule_based_agent import RuleBasedAgent
from runner import Runner


def str2bool(value):
    """Argparse helper to parse boolean flags from CLI/config"""
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in ('yes', 'true', 't', '1'):
        return True
    if value in ('no', 'false', 'f', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def load_config_file(algorithm):
    """
    加载算法对应的配置文件

    Args:
        algorithm: 算法名称 (ippo, mappo, llm, rule_based)

    Returns:
        配置字典，如果配置文件不存在则返回空字典
    """
    config_path = Path(__file__).parent / 'cfg' / f'{algorithm}.yaml'

    if not config_path.exists():
        print(f"Warning: Config file not found: {config_path}")
        return {}

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"Loaded configuration from {config_path}")
        return config if config else {}
    except Exception as e:
        print(f"Warning: Failed to load config file {config_path}: {e}")
        return {}


def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_all_drug_ids(data_path, round_id=None):
    """
    获取数据文件中所有可用的药品ID列表

    Args:
        data_path: Path to Excel file (can be relative or absolute)
        round_id: Round ID to filter (int or None for all rounds)

    Returns:
        List of unique drug IDs, sorted by numeric ID (e.g., drug_68, drug_70, ...)
    """
    data_path = Path(data_path)
    if not data_path.is_absolute():
        script_dir = Path(__file__).parent
        data_path = script_dir / data_path

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_excel(data_path)
    if round_id is not None:
        df = df[df['round_id'] == round_id]

    drug_ids = df['drug_id'].unique().tolist()

    def extract_number(drug_id):
        try:
            return int(drug_id.split('_')[1])
        except (IndexError, ValueError):
            return 999999

    return sorted(drug_ids, key=extract_number)


def validate_drug_data(drug_data, drug_id, round_id=None):
    """
    在进入环境前验证 Excel 关键字段，避免奖励因脏数据失真
    """
    ctx = f"drug_id={drug_id}" + (f", round_id={round_id}" if round_id is not None else "")
    required_cols = [
        'beta_i', 'Q0', 'Qe', 'rho', 'x', 'omega', 'Pmax',
        'enterprise_type', 'raw_material_self', 'pharmc_name', 'drug_name'
    ]
    missing_cols = [c for c in required_cols if c not in drug_data.columns]
    if missing_cols:
        raise ValueError(f"[数据缺失] {ctx} 缺少列: {missing_cols}")

    # NaN 检查
    nan_cols = {c: drug_data.index[drug_data[c].isna()].tolist() for c in required_cols if drug_data[c].isna().any()}
    if nan_cols:
        raise ValueError(f"[数据缺失] {ctx} 存在 NaN: {nan_cols}")

    # 数值有效性
    positive_cols = ['Q0', 'Qe', 'Pmax', 'beta_i']
    for col in positive_cols:
        bad = drug_data.index[drug_data[col] <= 0].tolist()
        if bad:
            raise ValueError(f"[数据异常] {ctx} 列 {col} 需为正数，行: {bad}")

    # rho ∈ (0,1]，omega 可为负但不能 NaN
    bad_rho = drug_data.index[(drug_data['rho'] <= 0) | (drug_data['rho'] > 1)].tolist()
    if bad_rho:
        raise ValueError(f"[数据异常] {ctx} rho 需在 (0,1]，行: {bad_rho}")

    # 赢家数量不得超过企业数量
    bad_x = drug_data.index[(drug_data['x'] < 1) | (drug_data['x'] > len(drug_data))].tolist()
    if bad_x:
        raise ValueError(f"[数据异常] {ctx} x 需在 [1, 企业数]，行: {bad_x}")

    # 原料自供标记限定 {0,1}
    try:
        raw_flags = drug_data['raw_material_self'].astype(int)
    except Exception:
        raise ValueError(f"[数据异常] {ctx} raw_material_self 无法转为整数，请确保为0/1")
    bad_raw = raw_flags[~raw_flags.isin([0, 1])].index.tolist()
    if bad_raw:
        raise ValueError(f"[数据异常] {ctx} raw_material_self 仅允许0/1，行: {bad_raw}")

    # beta_i 总和偏离 1 给出警告但不中断
    beta_sum = float(drug_data['beta_i'].sum())
    if beta_sum < 0.8 or beta_sum > 1.2:
        print(f"[Warning] {ctx} beta_i 总和={beta_sum:.3f}，偏离1.0，请检查市场份额归一化。", flush=True)


def load_drug_data(data_path, drug_id, round_id=None, exp_config=None):
    """
    Load data for a specific drug with optional parameter scaling

    Args:
        data_path: Path to Excel file (can be relative or absolute)
        drug_id: Drug ID to filter
        round_id: Round ID to filter (int or None for all rounds)
        exp_config: Optional dict with experiment scaling config
                   {'param': 'rho', 'value': 0.5, 'mode': 'absolute'}

    Returns:
        DataFrame containing data for the specified drug
    """
    data_path = Path(data_path)
    if not data_path.is_absolute():
        script_dir = Path(__file__).parent
        data_path = script_dir / data_path

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_excel(data_path)
    drug_data = df[df['drug_id'] == drug_id]
    if round_id is not None:
        drug_data = drug_data[drug_data['round_id'] == round_id]
    drug_data = drug_data.reset_index(drop=True)

    if len(drug_data) == 0:
        raise ValueError(f"No data found for drug_id: {drug_id}" + (f" and round_id: {round_id}" if round_id else ""))

    # ========== 应用实验参数缩放 ==========
    if exp_config and exp_config.get('param'):
        param = exp_config['param']
        value = exp_config['value']
        mode = exp_config['mode']

        # 只对非costs参数在此处缩放（costs在环境中采样后缩放）
        if param in ['rho', 'Pmax', 'Q0', 'Qe']:
            original_value = drug_data[param].values[0]

            if mode == 'absolute':
                new_value = value
            else:  # relative
                new_value = original_value * value

            # 创建副本并修改（避免修改原始DataFrame）
            drug_data = drug_data.copy()
            drug_data[param] = new_value

            print(f"\n[实验模式] 参数缩放已应用:")
            print(f"  参数: {param}")
            print(f"  模式: {mode}")
            print(f"  原始值: {original_value}")
            print(f"  缩放因子/值: {value}")
            print(f"  新值: {new_value}")

    # 统一数据校验：确保奖励输入无脏值
    validate_drug_data(drug_data, drug_id, round_id)

    print(f"\nLoaded data for {drug_id}" + (f" (round {round_id})" if round_id else "") + ":")
    print(f"  Drug name: {drug_data['drug_name'].iloc[0]}")
    print(f"  Number of enterprises: {len(drug_data)}")
    print(f"  Enterprise names: {drug_data['pharmc_name'].tolist()}")

    return drug_data

def evaluate_gpu_capability(args_dict):
    """
    基于硬件状态与算法类型决定是否启用CUDA，支持多GPU
    返回 (should_use_cuda, decision_msg, hw_snapshot)
    """
    hw_snapshot = {
        "cuda_available": torch.cuda.is_available(),
        "cudnn_available": torch.backends.cudnn.is_available() if hasattr(torch.backends, "cudnn") else False,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_names": [],
        "total_mem_gb": [],
    }

    if hw_snapshot["cuda_available"]:
        try:
            for i in range(hw_snapshot["device_count"]):
                props = torch.cuda.get_device_properties(i)
                hw_snapshot["device_names"].append(props.name)
                hw_snapshot["total_mem_gb"].append(round(props.total_memory / (1024 ** 3), 2))
        except Exception:
            pass

    non_gpu_algos = {"llm", "rule_based"}
    if args_dict.get("algorithm") in non_gpu_algos:
        return False, "当前算法（LLM/规则）对GPU收益有限，保持CPU运行", hw_snapshot

    if not hw_snapshot["cuda_available"]:
        return False, "未检测到可用CUDA，保持CPU运行", hw_snapshot

    if hw_snapshot["device_count"] > 1:
        return True, f"检测到{hw_snapshot['device_count']}个GPU，将使用主GPU(cuda:0)进行训练加速", hw_snapshot

    return True, "检测到可用GPU，将使用GPU加速训练", hw_snapshot


def detect_cpu_resources():
    """
    采集CPU核心信息，并给出推荐的计算线程数（逻辑核-1，至少1）
    """
    logical_cores = os.cpu_count() or 1
    # 如果安装了psutil，优先获取物理核，避免超线程误判
    physical_cores = None
    try:
        import psutil  # type: ignore
        physical_cores = psutil.cpu_count(logical=False)
    except Exception:
        physical_cores = logical_cores

    recommended_threads = max(1, logical_cores - 1)
    return {
        "logical_cores": logical_cores,
        "physical_cores": physical_cores,
        "recommended_threads": recommended_threads
    }


def create_args(args_dict=None):
    """Create arguments dictionary with default values"""
    default_args = {
        # Environment parameters
        'episode_length': 30,

        # Training parameters
        'n_episodes': 2500,
        'eval_interval': 100,
        'save_interval': 500,

    # PPO parameters
    'p_lr': 1e-4,
    'q_lr': 1e-4,
    'gamma': 0.99,
    'tau': 0.95,
    'clip': 0.1,
    'update_each_epoch': 10,
     'vloss_coef': 0.5,
     'ent_coef': 0.01,
     'ent_coef_final': 0.0025,
     'ent_anneal_fraction': 0.7,
     'target_kl': 0.01,
     'value_clip': 0.2,
     'vf_clip_param': 0.2,
     'value_norm': True,
     'reward_scale_factor': 1.0,
     'max_grad_norm': 0.5,
     'grad_clip': 0.5,
     'use_adv_norm': True,
     'adv_norm': True,
     'actor_state_norm': True,
     'critic_state_norm': True,
     'reward_norm': True,
     'use_reward_norm': True,
     'reward_clip_range': 5.0,
     'hidden_dim': 128,
     'critic_hidden_dim': 256,
     'max_warmup_steps': 1000,

     # Warmup机制参数（修复训练初期奖励先升后降问题 - 2025-12-17）
     # 学习率Warmup：初期使用较低学习率，防止策略更新过激
     'lr_warmup_episodes': 20,
     'lr_warmup_start_factor': 0.1,
     # Reward Normalization预热：初期只更新统计量，不进行归一化
     'reward_warmup_episodes': 10,
     # 可选：使用先验知识预初始化reward统计量（默认关闭）
     'use_reward_prior': False,
     'reward_prior_mean': 20.0,
     'reward_prior_std': 15.0,
     'reward_prior_count': 100,
     # 删除无依据的奖励平滑/裁剪参数 (训练问题文档 - 问题5)
     # 理由: 这些参数定义但未实现,且与SB3/HARL/MARLlib标准实践不符
     # reward_smooth_coef, reward_tanh_scale, reward_clip, reward_scale 已删除
     # reward normalization应由agent层的RunningMeanStd负责,不在环境层处理
     'include_price_rank': True,
     # Runner全局归一化默认关闭，避免与agent层重复
     'use_global_norm': False,

        # System parameters
        'cuda': torch.cuda.is_available(),  # Auto-detect CUDA availability
        'seed': 42,

        # Output parameters
        'output_dir': 'drug/MDP_Drug-Procurement-v1/result'
    }

    if args_dict is not None:
        default_args.update(args_dict)

    return default_args


def train_single_drug(args_dict, drug_id, round_id=None):
    """
    训练单个药品的完整流程

    Args:
        args_dict: 参数字典
        drug_id: 药品ID
        round_id: 批次ID (int or None)
    """
    print("\n" + "="*80)
    print(f"Training drug: {drug_id}" + (f" (round {round_id})" if round_id else ""))
    print(f"Algorithm: {args_dict['algorithm'].upper()}")
    print("="*80)

    # ========== 构建实验配置 ==========
    exp_config = None
    cost_scale_factor = None

    if args_dict.get('exp_param'):
        exp_config = {
            'param': args_dict['exp_param'],
            'value': args_dict['exp_scale_value'],
            'mode': args_dict['exp_scale_mode']
        }

        # 如果是成本缩放实验，提取缩放因子
        if args_dict['exp_param'] == 'costs':
            cost_scale_factor = args_dict['exp_scale_value']

        print(f"\n[实验模式] 敏感性分析")
        print(f"  目标参数: {exp_config['param']}")
        print(f"  缩放值: {exp_config['value']}")
        print(f"  缩放模式: {exp_config['mode']}")

    # 结合算法与硬件状态自动决策是否启用CUDA
    auto_cuda, decision_msg, hw_snapshot = evaluate_gpu_capability(args_dict)

    # 如果配置文件或命令行参数设置了cuda=True，且GPU可用，则使用GPU
    if args_dict.get("cuda", False) and torch.cuda.is_available():
        print(f"\n[Device Decision] {decision_msg}")
    elif auto_cuda and not args_dict.get("cuda", False):
        # 如果GPU可用但配置为False，自动启用
        print(f"\n[Device Decision] {decision_msg}，自动启用CUDA")
        args_dict["cuda"] = True
    elif not auto_cuda and args_dict.get("cuda", False):
        # 如果GPU不可用但配置为True，强制关闭
        print(f"\n[Device Decision] {decision_msg}，已强制关闭cuda开关")
        args_dict["cuda"] = False
    else:
        print(f"\n[Device Decision] {decision_msg}")

    # 显示设备信息
    print("\n[Device Detection]")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  cuDNN available: {torch.backends.cudnn.is_available() if hasattr(torch.backends, 'cudnn') else False}")
    if torch.cuda.is_available():
        print(f"  CUDA device count: {torch.cuda.device_count()}")
        print(f"  Primary GPU: {torch.cuda.get_device_name(0)}")
        if len(hw_snapshot.get("total_mem_gb", [])) > 0:
            print(f"  GPU memory: ~{hw_snapshot['total_mem_gb'][0]} GB")
        print(f"  CUDA version: {torch.version.cuda}")
    print(f"  Using CUDA: {args_dict.get('cuda', False)}")

    # CPU 资源检测与线程优化（在无CUDA或数据准备阶段同样生效）
    cpu_info = detect_cpu_resources()
    args_dict["cpu_logical_cores"] = cpu_info["logical_cores"]
    args_dict["cpu_physical_cores"] = cpu_info["physical_cores"]
    args_dict["recommended_threads"] = cpu_info["recommended_threads"]
    # 避免覆盖用户手动设置的环境变量
    if not os.environ.get("OMP_NUM_THREADS"):
        os.environ["OMP_NUM_THREADS"] = str(cpu_info["recommended_threads"])
    if not os.environ.get("MKL_NUM_THREADS"):
        os.environ["MKL_NUM_THREADS"] = str(cpu_info["recommended_threads"])
    torch.set_num_threads(cpu_info["recommended_threads"])

    print(f"  CPU logical cores: {cpu_info['logical_cores']}, physical cores: {cpu_info['physical_cores']}")
    print(f"  Recommended torch threads: {cpu_info['recommended_threads']}")

    # 确定实际使用的设备
    device = torch.device("cuda:0" if args_dict.get('cuda', False) and torch.cuda.is_available() else "cpu")
    print(f"  Selected device: {device}")

    # Load data（传入实验配置）
    drug_data = load_drug_data(args_dict['data_path'], drug_id, round_id, exp_config)

    # Create environment（只返回原始利润增量，忽略温度平滑开关）
    print("\nCreating environment...")
    if args_dict.get('use_temperature_smoothing', False):
        print("[Warning] 已忽略 use_temperature_smoothing，环境始终输出未平滑奖励。")

    env = DrugProcurementEnv(
        drug_data,
        episode_length=args_dict['episode_length'],
        include_price_rank=args_dict.get('include_price_rank', True),
        cost_scale_factor=cost_scale_factor  # 传入成本缩放因子（Ci实验）
    )
    print(f"Environment created successfully")
    print(f"  Observation space: {env.observation_space.shape}")
    print(f"  Action space: {env.action_space.shape}")

    # Create agent based on algorithm selection
    print(f"\nCreating {args_dict['algorithm'].upper()} agent...")

    # 修复reward_norm/value_norm参数名映射问题 (训练问题文档 - 问题3)
    # agent期望: use_reward_norm, use_value_norm
    # 用户提供: reward_norm, value_norm
    # 添加映射以确保用户参数生效
    args_dict['use_reward_norm'] = args_dict.get('use_reward_norm', args_dict.get('reward_norm', True))
    args_dict['use_value_norm'] = args_dict.get('value_norm', True)
    args_dict['adv_norm'] = args_dict.get('adv_norm', args_dict.get('use_adv_norm', True))

    if args_dict['algorithm'] == 'ippo':
        agent = IPPOAgent(env, args_dict, agent_name="enterprises")
        total_params = sum(sum(p.numel() for p in net.parameters()) for net in agent.networks)
    elif args_dict['algorithm'] == 'mappo':
        agent = MAPPOAgent(env, args_dict, agent_name="enterprises")
        actor_params = sum(sum(p.numel() for p in actor.parameters()) for actor in agent.actors)
        critic_params = sum(p.numel() for p in agent.critic.parameters())
        total_params = actor_params + critic_params
    elif args_dict['algorithm'] == 'llm':
        agent = LLMAgent(env, args_dict, agent_name="enterprises")
        total_params = 0  # LLM has no trainable parameters
    elif args_dict['algorithm'] == 'rule_based':
        agent = RuleBasedAgent(env, args_dict, agent_name="enterprises")
        total_params = 0  # Rule-based agent has no trainable parameters
    else:
        raise ValueError(f"Unknown algorithm: {args_dict['algorithm']}")

    print(f"Agent created successfully")
    print(f"  Algorithm: {args_dict['algorithm'].upper()}")
    if total_params > 0:
        print(f"  Total network parameters: {total_params:,}")
    print(f"  Device: {agent.device}")
    print(f"  On-policy: {agent.on_policy}")

    # Create runner
    print("\nCreating runner...")
    runner = Runner(env, agent, args_dict, drug_id, round_id)
    print(f"Runner created successfully")
    print(f"  Runner device: {runner.device}")

    # Start training
    print("\n" + "="*80)
    print("Starting training...")
    print("="*80 + "\n")

    runner.run()

    print("\n" + "="*80)
    print(f"Training completed successfully for {drug_id}" + (f" (round {round_id})" if round_id else "") + "!")
    print("="*80 + "\n")


def main():
    """Main function"""
    # 第一步：解析algorithm参数以确定要加载哪个配置文件
    # 使用临时parser只解析algorithm参数
    temp_parser = argparse.ArgumentParser(add_help=False)
    temp_parser.add_argument('--algorithm', type=str, default='ippo',
                            choices=['ippo', 'mappo', 'llm', 'rule_based'])
    temp_args, _ = temp_parser.parse_known_args()

    # 第二步：加载对应算法的配置文件
    config = load_config_file(temp_args.algorithm)

    # 第三步：创建完整的参数解析器，使用配置文件中的值作为默认值
    parser = argparse.ArgumentParser(description='Drug Procurement Multi-Agent RL Training')

    # Algorithm selection
    parser.add_argument('--algorithm', type=str, default='ippo',
                       choices=['ippo', 'mappo', 'llm', 'rule_based'],
                       help='Algorithm to use: ippo, mappo, llm, or rule_based')

    # Data parameters
    parser.add_argument('--data_path', type=str,
                       default='input_data/drug_input_allsample - rounds_all.xlsx',
                       help='Path to input data Excel file')
    parser.add_argument('--drug_id', type=str,
                       default=config.get('drug_id', 'drug_68'),
                       help='Drug ID to train on (e.g., drug_68, drug_70) or "all" to train on all available drugs')
    parser.add_argument('--round_id', type=str, nargs='+',
                       default=['2'],
                       help='Round ID(s) to filter drugs. Supports: single (2), multiple (4 5 6 7 8 9), or "all"')

    # Training parameters
    parser.add_argument('--n_episodes', type=int,
                       default=config.get('n_episodes', 2000),
                       help='Number of training episodes')
    parser.add_argument('--episode_length', type=int,
                       default=config.get('episode_length', 100),
                       help='Length of each episode')
    parser.add_argument('--eval_interval', type=int,
                       default=config.get('eval_interval', 100),
                       help='Evaluation interval')
    parser.add_argument('--save_interval', type=int,
                       default=config.get('save_interval', 500),
                       help='Model save interval')
    parser.add_argument('--eval_episodes', type=int,
                       default=config.get('eval_episodes', 5),
                       help='Number of evaluation episodes after training')
    # 温度调度（已在环境中禁用，保留参数仅为兼容旧脚本）
    parser.add_argument('--use_temperature_smoothing', type=str2bool,
                       default=config.get('use_temperature_smoothing', False),
                       help='[已禁用] 环境已固定返回原始奖励，此参数将被忽略')
    parser.add_argument('--initial_temperature', type=float,
                       default=config.get('initial_temperature', 1.0),
                       help='[已禁用] 仅为兼容旧脚本，无实际作用')
    parser.add_argument('--min_temperature', type=float,
                       default=config.get('min_temperature', 1.0),
                       help='[已禁用] 仅为兼容旧脚本，无实际作用')
    parser.add_argument('--temperature_anneal_episodes', type=int,
                       default=config.get('temperature_anneal_episodes', 0),
                       help='[已禁用] 仅为兼容旧脚本，无实际作用')
    parser.add_argument('--fixed_temperature', type=float,
                       default=config.get('fixed_temperature', 1.0),
                       help='[已禁用] 仅为兼容旧脚本，无实际作用')
    parser.add_argument('--include_price_rank', type=str2bool,
                       default=config.get('include_price_rank', True),
                       help='Whether to include price_rank feature in observations')

    # Algorithm parameters
    parser.add_argument('--p_lr', type=float,
                       default=config.get('p_lr', 3e-4),
                       help='Learning rate')
    parser.add_argument('--gamma', type=float,
                       default=config.get('gamma', 0.99),
                       help='Discount factor')
    parser.add_argument('--tau', type=float,
                       default=config.get('tau', 0.95),
                       help='GAE lambda (for IPPO/MAPPO)')
    parser.add_argument('--clip', type=float,
                       default=config.get('clip', 0.2),
                       help='PPO clip parameter (for IPPO/MAPPO)')
    parser.add_argument('--value_clip', type=float,
                       default=config.get('value_clip', config.get('vf_clip_param', 0.2)),
                       help='Value function clipping epsilon (PPO/MAPPO)')
    parser.add_argument('--vf_clip_param', type=float,
                       default=config.get('vf_clip_param', config.get('value_clip', 0.2)),
                       help='[兼容别名] 同 value_clip，指定value函数裁剪范围')
    parser.add_argument('--update_each_epoch', type=int,
                       default=config.get('update_each_epoch', 10),
                       help='Number of update iterations per epoch (for IPPO/MAPPO)')
    parser.add_argument('--vloss_coef', type=float,
                       default=config.get('vloss_coef', 0.5),
                       help='Value loss coefficient (for IPPO/MAPPO)')
    parser.add_argument('--hidden_dim', type=int,
                       default=config.get('hidden_dim', 128),
                       help='Hidden layer dimension')
    parser.add_argument('--critic_hidden_dim', type=int,
                       default=config.get('critic_hidden_dim', 256),
                       help='Hidden dimension for centralized critic (HAPPO/MADDPG)')
    parser.add_argument('--share_critic', type=str2bool,
                       default=config.get('share_critic', True),
                       help='是否在MAPPO中共享集中式critic（默认True）')
    parser.add_argument('--ent_coef', type=float,
                       default=config.get('ent_coef', 0.01),
                       help='Entropy coefficient for HAPPO/PPO variants')
    parser.add_argument('--entropy_coef', type=float,
                       default=config.get('entropy_coef', config.get('ent_coef', 0.01)),
                       help='同 ent_coef，便于与文献参数对齐')
    parser.add_argument('--ent_coef_final', type=float,
                       default=config.get('ent_coef_final', config.get('ent_coef', 0.01) * 0.25),
                       help='Final entropy coefficient after annealing (for PPO variants)')
    parser.add_argument('--ent_anneal_fraction', type=float,
                       default=config.get('ent_anneal_fraction', 0.7),
                       help='Fraction of total episodes to anneal entropy coefficient')
    parser.add_argument('--max_grad_norm', type=float,
                       default=config.get('max_grad_norm', 0.5),
                       help='Gradient clipping norm')
    parser.add_argument('--grad_clip', type=float,
                       default=config.get('grad_clip', config.get('max_grad_norm', 0.5)),
                       help='同 max_grad_norm，便于与论文参数命名对齐')
    parser.add_argument('--target_kl', type=float,
                       default=config.get('target_kl', 0.01),
                       help='KL early-stop threshold for PPO updates')
    parser.add_argument('--kl_target', type=float,
                       default=config.get('kl_target', config.get('target_kl', 0.01)),
                       help='同 target_kl，兼容命名')
    parser.add_argument('--adv_norm', type=str2bool,
                       default=config.get('adv_norm', True),
                       help='是否对GAE优势做标准化')
    parser.add_argument('--reward_norm', type=str2bool,
                       default=config.get('reward_norm', True),
                       help='Enable reward normalization (VecNormalize style)')
    parser.add_argument('--use_reward_norm', type=str2bool, dest='reward_norm',
                       default=config.get('use_reward_norm', config.get('reward_norm', True)),
                       help='同 reward_norm，显式控制RunningMeanStd奖励归一化')
    parser.add_argument('--reward_clip_range', type=float,
                       default=config.get('reward_clip_range', 5.0),
                       help='Clip normalized reward within +/- range')
    # 奖励平滑/裁剪参数（用于抑制奖励骤降）
    parser.add_argument('--reward_smooth_coef', type=float,
                       default=config.get('reward_smooth_coef', 0.2),
                       help='Reward EMA smoothing coefficient')
    parser.add_argument('--reward_tanh_scale', type=float,
                       default=config.get('reward_tanh_scale', 300.0),
                       help='Reward tanh scaling factor to suppress extremes')
    parser.add_argument('--reward_clip', type=float,
                       default=config.get('reward_clip', 800.0),
                       help='Hard clip threshold after tanh processing')
    parser.add_argument('--reward_scale', type=float,
                       default=config.get('reward_scale', 1.0),
                       help='Final multiplicative reward scale after smoothing')
    parser.add_argument('--reward_scale_factor', type=float,
                       default=config.get('reward_scale_factor', config.get('reward_scale', 1.0)),
                       help='Additional reward scale before normalization (PPO variants)')
    parser.add_argument('--value_norm', type=str2bool,
                       default=config.get('value_norm', True),
                       help='Enable value normalization for PPO/MAPPO critics')
    parser.add_argument('--use_adv_norm', type=str2bool,
                       default=config.get('use_adv_norm', True),
                       help='Normalize advantage (HAPPO)')
    parser.add_argument('--actor_state_norm', type=str2bool,
                       default=config.get('actor_state_norm', True),
                       help='State normalization for actor (HAPPO)')
    parser.add_argument('--critic_state_norm', type=str2bool,
                       default=config.get('critic_state_norm', True),
                       help='State normalization for critic (HAPPO)')
    parser.add_argument('--max_warmup_steps', type=int, default=1000,
                       help='Warmup steps for state normalization')
    parser.add_argument('--q_lr', type=float,
                       default=config.get('q_lr', 3e-4),
                       help='Critic learning rate (MADDPG/HAPPO)')
    parser.add_argument('--buffer_size', type=int,
                       default=config.get('buffer_size', 50000),
                       help='Replay buffer size for MADDPG')
    parser.add_argument('--batch_size', type=int,
                       default=config.get('batch_size', 256),
                       help='Batch size for MADDPG')
    parser.add_argument('--noise_sigma', type=float,
                       default=config.get('noise_sigma', 0.1),
                       help='Exploration noise sigma for MADDPG')
    parser.add_argument('--noise_decay', type=float,
                       default=config.get('noise_decay', 0.999),
                       help='Exploration noise decay for MADDPG')
    parser.add_argument('--min_noise', type=float,
                       default=config.get('min_noise', 0.01),
                       help='Minimum exploration noise for MADDPG')
    parser.add_argument('--update_after', type=int,
                       default=config.get('update_after', 500),
                       help='Warmup steps before MADDPG updates')
    parser.add_argument('--update_every', type=int,
                       default=config.get('update_every', 1),
                       help='MADDPG update frequency per episode')
    parser.add_argument('--train_iterations', type=int,
                       default=config.get('train_iterations', 4),
                       help='Gradient steps per MADDPG update call')

    # LLM parameters - 从配置文件读取默认值
    parser.add_argument('--llm_mode', type=str,
                       default=config.get('llm_mode', 'API'),
                       choices=['API', 'vllm'],
                       help='LLM mode: API (ModelScope) or vllm (local server)')
    parser.add_argument('--model_name', type=str,
                       default=config.get('model_name', 'ZhipuAI/GLM-4.6'),
                       help='Model name for LLM')
    parser.add_argument('--api_url', type=str,
                       default=config.get('api_url', None),
                       help='Base URL for custom API provider (e.g. https://api.deepseek.com/v1)')
    parser.add_argument('--temperature', type=float,
                       default=config.get('temperature', 0.3),
                       help='Temperature for LLM sampling')
    parser.add_argument('--max_tokens', type=int,
                       default=config.get('max_tokens', 256),
                       help='Maximum tokens in LLM response')
    parser.add_argument('--max_retries', type=int,
                       default=config.get('max_retries', 3),
                       help='Maximum retries for LLM API calls')
    parser.add_argument('--retry_delay', type=float,
                       default=config.get('retry_delay', 1.0),
                       help='Retry delay in seconds')
    parser.add_argument('--llm_timeout', type=float,
                       default=config.get('llm_timeout', 8.0),
                       help='Per-request timeout (seconds) for LLM API calls')
    parser.add_argument('--vllm_host', type=str,
                       default=config.get('vllm_host', 'localhost'),
                       help='VLLM server host')
    parser.add_argument('--vllm_port', type=int,
                       default=config.get('vllm_port', 8000),
                       help='VLLM server port')
    parser.add_argument('--use_concurrent', action='store_true',
                       default=config.get('use_concurrent', True),
                       help='Use concurrent requests for VLLM')
    parser.add_argument('--use_concurrent_api', action='store_true',
                       default=config.get('use_concurrent_api', False),
                       help='Use concurrent requests for API mode (speeds up multi-enterprise bidding)')
    parser.add_argument('--llm_verbose', type=str2bool,
                       default=config.get('llm_verbose', False),
                       help='Print full LLM dialogue context (prompt and response) to terminal')

    # System parameters
    parser.add_argument('--cuda', action='store_true',
                       default=config.get('cuda', torch.cuda.is_available()),
                       help='Use CUDA if available (default: auto-detect)')
    parser.add_argument('--seed', type=int,
                       default=config.get('seed', 42),
                       help='Random seed')

    # Output parameters
    parser.add_argument('--output_dir', type=str,
                       default=config.get('output_dir', 'result'),
                       help='Output directory')

    # ========== 实验参数（用于敏感性分析） ==========
    parser.add_argument('--exp_param', type=str, default=None,
                       choices=['rho', 'Pmax', 'Q0', 'Qe', 'costs'],
                       help='Parameter to scale for sensitivity experiment')
    parser.add_argument('--exp_scale_value', type=float, default=None,
                       help='Scale value for the experiment parameter')
    parser.add_argument('--exp_scale_mode', type=str, default='relative',
                       choices=['absolute', 'relative'],
                       help='Scale mode: absolute (use value directly) or relative (multiply)')
    parser.add_argument('--exp_apply_after_sampling', type=str2bool, default=False,
                       help='Apply scaling after cost sampling (for Ci experiment)')

    args = parser.parse_args()

    # Auto-enable CUDA for VLLM mode (VLLM server runs on GPU)
    if args.algorithm == 'llm' and args.llm_mode == 'vllm':
        if not args.cuda:
            print("\n[INFO] Auto-enabling CUDA for VLLM mode (VLLM server requires GPU)")
            args.cuda = True

    # Set random seed
    set_seed(args.seed)

    # Create args dictionary
    args_dict = vars(args)

    # ---------- 参数别名与兼容映射（统一稳定化超参命名） ----------
    # reward normalization
    args_dict['use_reward_norm'] = args_dict.get('reward_norm', True)
    # advantage normalization
    args_dict['adv_norm'] = args_dict.get('adv_norm', args_dict.get('use_adv_norm', True))
    # value clipping
    args_dict['vf_clip_param'] = args_dict.get('vf_clip_param', args_dict.get('value_clip'))
    args_dict['value_clip'] = args_dict.get('value_clip', args_dict.get('vf_clip_param'))
    # gradient clipping
    args_dict['max_grad_norm'] = args_dict.get('grad_clip', args_dict.get('max_grad_norm', 0.5))
    # entropy系数别名
    args_dict['ent_coef'] = args_dict.get('entropy_coef', args_dict.get('ent_coef'))
    # KL阈值别名
    args_dict['target_kl'] = args_dict.get('kl_target', args_dict.get('target_kl', 0.01))
    # share_critic标记（目前MAPPO默认共享）
    args_dict['share_critic'] = args_dict.get('share_critic', True)

    # Parse round_id parameter (supports multiple values: --round_id 4 5 6 7 8 9)
    if len(args.round_id) == 1 and args.round_id[0].lower() == 'all':
        round_ids = None
        round_id_display = "all rounds"
    else:
        round_ids = [int(r) for r in args.round_id]
        if len(round_ids) == 1:
            round_id_display = f"round {round_ids[0]}"
        else:
            round_id_display = f"rounds {', '.join(map(str, round_ids))}"

    # Check if training all drugs or a single drug
    if args.drug_id.lower() == 'all':
        print("\n" + "="*80)
        print(f"Drug Procurement Multi-Agent RL Training - {args.algorithm.upper()}")
        print(f"Training ALL available drugs ({round_id_display})")
        print("="*80)

        # Get all drug IDs from data file
        if round_ids is None:
            df = pd.read_excel(args.data_path if Path(args.data_path).is_absolute() else Path(__file__).parent / args.data_path)
            all_rounds = sorted(df['round_id'].unique())
            all_drug_ids = []
            for rid in all_rounds:
                drugs = get_all_drug_ids(args.data_path, rid)
                all_drug_ids.extend([(drug_id, rid) for drug_id in drugs])
        else:
            # 支持多个round_id: --round_id 4 5 6 7 8 9
            all_drug_ids = []
            for rid in round_ids:
                drugs = get_all_drug_ids(args.data_path, rid)
                all_drug_ids.extend([(drug_id, rid) for drug_id in drugs])

        print(f"\nFound {len(all_drug_ids)} drug-round combinations:")
        for drug_id, rid in all_drug_ids[:5]:
            print(f"  {drug_id} (round {rid})")
        if len(all_drug_ids) > 5:
            print(f"  ... and {len(all_drug_ids) - 5} more")
        print()

        successful_drugs = []
        failed_drugs = []

        for idx, (drug_id, rid) in enumerate(all_drug_ids, 1):
            print("\n" + "="*80)
            print(f"Progress: [{idx}/{len(all_drug_ids)}] Training drug: {drug_id} (round {rid})")
            print("="*80)

            try:
                train_single_drug(args_dict, drug_id, rid)
                successful_drugs.append((drug_id, rid))
                print(f"✓ Successfully completed training for {drug_id} (round {rid})")
            except Exception as e:
                failed_drugs.append((drug_id, rid))
                print(f"✗ Failed to train {drug_id} (round {rid}): {str(e)}")
                print("Continuing with next drug...")

            print(f"\nCurrent statistics - Successful: {len(successful_drugs)}, "
                  f"Failed: {len(failed_drugs)}, "
                  f"Remaining: {len(all_drug_ids) - idx}")

        print("\n" + "="*80)
        print("BATCH TRAINING SUMMARY")
        print("="*80)
        print(f"Total drug-round combinations: {len(all_drug_ids)}")
        print(f"Successful: {len(successful_drugs)}")
        print(f"Failed: {len(failed_drugs)}")

        if successful_drugs:
            print(f"\n✓ Successfully trained:")
            for drug_id, rid in successful_drugs:
                print(f"  - {drug_id} (round {rid})")

        if failed_drugs:
            print(f"\n✗ Failed:")
            for drug_id, rid in failed_drugs:
                print(f"  - {drug_id} (round {rid})")

        print("="*80 + "\n")

    else:
        print("\n" + "="*80)
        print(f"Drug Procurement Multi-Agent RL Training - {args.algorithm.upper()}")
        print(f"Training drug: {args.drug_id} ({round_id_display})")
        print("="*80)

        if round_ids is None:
            df = pd.read_excel(args.data_path if Path(args.data_path).is_absolute() else Path(__file__).parent / args.data_path)
            all_rounds = sorted(df[df['drug_id'] == args.drug_id]['round_id'].unique())
            for rid in all_rounds:
                print(f"\n--- Training {args.drug_id} for round {rid} ---")
                train_single_drug(args_dict, args.drug_id, rid)
        else:
            # 支持多个round_id: --round_id 4 5 6 7 8 9
            for rid in round_ids:
                print(f"\n--- Training {args.drug_id} for round {rid} ---")
                train_single_drug(args_dict, args.drug_id, rid)


if __name__ == "__main__":
    main()

