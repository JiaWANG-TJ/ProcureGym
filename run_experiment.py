"""
补充实验自动化运行脚本
读取实验YAML配置，自动化运行所有参数组合

使用方法：
    # 单个实验
    python run_experiment.py --config cfg/experiments/exp_rho.yaml
    python run_experiment.py --config cfg/experiments/exp_rho.yaml --dry-run
    python run_experiment.py --config cfg/experiments/exp_rho.yaml --algorithms ippo mappo

    # 批量运行所有实验
    python run_experiment.py --batch-config cfg/experiments/exp_all.yaml
"""
import argparse
import yaml
import subprocess
import sys
import os
import time
import pandas as pd
from pathlib import Path
from datetime import datetime


def load_experiment_config(config_path):
    """加载实验配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_all_drug_ids(data_path, round_id):
    """获取指定批次的所有药品ID"""
    data_path = Path(data_path)
    if not data_path.is_absolute():
        script_dir = Path(__file__).parent
        data_path = script_dir / data_path

    df = pd.read_excel(data_path)
    df_filtered = df[df['round_id'] == round_id]
    drug_ids = df_filtered['drug_id'].unique().tolist()

    # 按数字排序
    def extract_number(drug_id):
        try:
            return int(drug_id.split('_')[1])
        except (IndexError, ValueError):
            return 999999

    return sorted(drug_ids, key=extract_number)


def build_output_dir(output_config, round_id, scale_value):
    """构建输出目录路径"""
    # 格式化缩放值
    if isinstance(scale_value, float) and scale_value == int(scale_value):
        value_str = f"{output_config['value_prefix']}{int(scale_value)}"
    else:
        value_str = f"{output_config['value_prefix']}{scale_value}"

    if output_config.get('value_suffix'):
        value_str += output_config['value_suffix']

    # 构建路径：result/round_id_2_rho/rho_0.5
    output_dir = Path(output_config['base_dir']) / \
                 f"round_id_{round_id}_{output_config['experiment_suffix']}" / \
                 value_str

    return str(output_dir)


def run_single_experiment(drug_id, round_id, algorithm, exp_config, output_dir, dry_run=False, n_episodes=None, episode_length=None):
    """运行单个实验"""
    # 构建命令行参数
    cmd = [
        sys.executable, "main.py",
        "--algorithm", algorithm,
        "--drug_id", drug_id,
        "--round_id", str(round_id),
        "--output_dir", output_dir,
        "--exp_param", exp_config['target_param'],
        "--exp_scale_value", str(exp_config['scale_value']),
        "--exp_scale_mode", exp_config['mode'],
    ]

    # 如果是成本缩放，添加特殊标记
    if exp_config.get('apply_after_sampling'):
        cmd.extend(["--exp_apply_after_sampling", "true"])

    # 添加训练参数
    if n_episodes is not None:
        cmd.extend(["--n_episodes", str(n_episodes)])
    if episode_length is not None:
        cmd.extend(["--episode_length", str(episode_length)])

    print(f"\n{'='*70}")
    print(f"[实验] {drug_id} / {algorithm}")
    print(f"  参数: {exp_config['target_param']} = {exp_config['scale_value']}")
    print(f"  模式: {exp_config['mode']}")
    if n_episodes is not None or episode_length is not None:
        print(f"  训练: n_episodes={n_episodes}, episode_length={episode_length}")
    print(f"  输出: {output_dir}")
    print(f"{'='*70}")

    if not dry_run:
        try:
            start_time = time.time()
            result = subprocess.run(cmd, check=True, cwd=str(Path(__file__).parent))
            elapsed = time.time() - start_time
            print(f"[成功] {drug_id}/{algorithm} 完成，耗时 {elapsed:.1f}秒")
            return True, elapsed
        except subprocess.CalledProcessError as e:
            print(f"[失败] {drug_id}/{algorithm}: {e}")
            return False, 0
    else:
        print(f"[预览] 命令: {' '.join(cmd)}")
        return True, 0


def run_single_config_experiment(config_path, args, data_path):
    """
    运行单个配置文件的实验

    Args:
        config_path: 配置文件路径
        args: 命令行参数
        data_path: 数据文件路径

    Returns:
        tuple: (success_count, fail_count, total_time, failed_runs)
    """
    config = load_experiment_config(config_path)

    exp_info = config['experiment']
    params = config['parameters']
    scaling = config['scaling']
    output = config['output']

    round_id = params['round_id']

    if args.drug_ids:
        drug_ids = args.drug_ids
    elif params['drug_ids'] == 'all':
        drug_ids = get_all_drug_ids(data_path, round_id)
    else:
        drug_ids = params['drug_ids']

    algorithms = args.algorithms or params['algorithms']
    scale_values = args.scale_values or scaling['values']

    total_runs = len(drug_ids) * len(algorithms) * len(scale_values)

    print(f"\n{'#'*70}")
    print(f"# 实验名称: {exp_info['name']}")
    print(f"# 实验描述: {exp_info['description']}")
    print(f"# 目标参数: {exp_info['target_param']}")
    print(f"# 缩放模式: {scaling['mode']}")
    print(f"# 缩放值: {scale_values}")
    print(f"# 算法: {algorithms}")
    print(f"# 药品数量: {len(drug_ids)}")
    print(f"# 药品列表: {drug_ids[:5]}{'...' if len(drug_ids) > 5 else ''}")
    print(f"# 总运行数: {total_runs}")
    print(f"# 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}\n")

    success_count = 0
    fail_count = 0
    total_time = 0
    failed_runs = []

    run_idx = 0

    for scale_value in scale_values:
        output_dir = build_output_dir(output, round_id, scale_value)

        for drug_id in drug_ids:
            for algorithm in algorithms:
                run_idx += 1

                print(f"\n[进度 {run_idx}/{total_runs}]")

                exp_config = {
                    'target_param': exp_info['target_param'],
                    'scale_value': scale_value,
                    'mode': scaling['mode'],
                    'apply_after_sampling': scaling.get('apply_after_sampling', False)
                }

                success, elapsed = run_single_experiment(
                    drug_id, round_id, algorithm,
                    exp_config, output_dir, args.dry_run,
                    n_episodes=args.n_episodes,
                    episode_length=args.episode_length
                )

                if success:
                    success_count += 1
                    total_time += elapsed
                else:
                    fail_count += 1
                    failed_runs.append(f"{drug_id}/{algorithm}/{scale_value}")

    return success_count, fail_count, total_time, failed_runs


def run_batch_experiments(batch_config_path, args, data_path):
    """
    批量运行所有实验

    Args:
        batch_config_path: 批量配置文件路径
        args: 命令行参数
        data_path: 数据文件路径

    Returns:
        tuple: (total_success, total_fail, total_time, all_failed_runs)
    """
    batch_config = load_experiment_config(batch_config_path)

    batch_info = batch_config.get('batch', {})
    experiments = batch_config.get('experiments', [])

    enabled_experiments = [exp for exp in experiments if exp.get('enabled', True)]

    print(f"\n{'#'*70}")
    print(f"# 批量实验: {batch_info.get('name', '未命名')}")
    print(f"# 描述: {batch_info.get('description', '')}")
    print(f"# 启用的实验: {len(enabled_experiments)}/{len(experiments)}")
    for exp in enabled_experiments:
        print(f"#   - {exp['config']}: {exp.get('description', '')}")
    print(f"# 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}\n")

    total_success = 0
    total_fail = 0
    total_time = 0
    all_failed_runs = []
    experiment_results = []

    for exp_idx, exp in enumerate(enabled_experiments, 1):
        config_path = exp['config']
        config_full_path = Path(__file__).parent / config_path

        if not config_full_path.exists():
            print(f"\n[跳过] 配置文件不存在: {config_path}")
            continue

        print(f"\n{'='*70}")
        print(f"[批量实验 {exp_idx}/{len(enabled_experiments)}] 运行: {config_path}")
        print(f"{'='*70}")

        success, fail, elapsed, failed = run_single_config_experiment(
            config_full_path, args, data_path
        )

        total_success += success
        total_fail += fail
        total_time += elapsed
        all_failed_runs.extend([f"[{config_path}] {r}" for r in failed])

        experiment_results.append({
            'config': config_path,
            'success': success,
            'fail': fail,
            'time': elapsed
        })

    print(f"\n{'='*70}")
    print(f"批量实验总结")
    print(f"{'='*70}")
    print(f"实验配置数: {len(enabled_experiments)}")
    print(f"总成功: {total_success}")
    print(f"总失败: {total_fail}")
    if not args.dry_run:
        print(f"总耗时: {total_time:.1f}秒 ({total_time/3600:.2f}小时)")

    print(f"\n各实验结果:")
    for result in experiment_results:
        status = "成功" if result['fail'] == 0 else f"部分失败({result['fail']})"
        print(f"  {result['config']}: {status}, 耗时 {result['time']:.1f}秒")

    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    return total_success, total_fail, total_time, all_failed_runs


def main():
    parser = argparse.ArgumentParser(
        description='药品采购敏感性分析实验自动化运行脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
    # 运行单个实验（所有药品、所有算法、所有缩放值）
    python run_experiment.py --config cfg/experiments/exp_rho.yaml

    # 预览模式（不实际执行）
    python run_experiment.py --config cfg/experiments/exp_rho.yaml --dry-run

    # 只运行特定算法
    python run_experiment.py --config cfg/experiments/exp_rho.yaml --algorithms ippo mappo

    # 只运行特定药品
    python run_experiment.py --config cfg/experiments/exp_rho.yaml --drug-ids drug_68 drug_70

    # 只运行特定缩放值
    python run_experiment.py --config cfg/experiments/exp_rho.yaml --scale-values 0.5 0.75

    # 批量运行所有实验
    python run_experiment.py --batch-config cfg/experiments/exp_all.yaml
"""
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--config', type=str,
                       help='单个实验YAML配置文件路径')
    group.add_argument('--batch-config', type=str,
                       help='批量实验主配置文件路径（exp_all.yaml）')

    parser.add_argument('--dry-run', action='store_true',
                       help='预览模式，只打印命令不执行')
    parser.add_argument('--algorithms', type=str, nargs='+', default=None,
                       help='覆盖算法列表 (例如: --algorithms ippo mappo)')
    parser.add_argument('--drug-ids', type=str, nargs='+', default=None,
                       help='覆盖药品ID列表 (例如: --drug-ids drug_68 drug_70)')
    parser.add_argument('--scale-values', type=float, nargs='+', default=None,
                       help='覆盖缩放值列表 (例如: --scale-values 0.5 1.0)')
    parser.add_argument('--data-path', type=str,
                       default='input_data/drug_input_allsample - rounds_all.xlsx',
                       help='数据文件路径')
    parser.add_argument('--n_episodes', type=int, default=None,
                       help='训练回合数 (例如: --n_episodes 1000)')
    parser.add_argument('--episode_length', type=int, default=None,
                       help='每回合步数 (例如: --episode_length 50)')

    args = parser.parse_args()

    success_count = 0
    fail_count = 0
    total_time = 0
    failed_runs = []

    if args.batch_config:
        success_count, fail_count, total_time, failed_runs = run_batch_experiments(
            args.batch_config, args, args.data_path
        )
    else:
        success_count, fail_count, total_time, failed_runs = run_single_config_experiment(
            args.config, args, args.data_path
        )

        print(f"\n{'='*70}")
        print(f"实验总结")
        print(f"{'='*70}")
        print(f"成功: {success_count}")
        print(f"失败: {fail_count}")
        if not args.dry_run:
            print(f"总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        if failed_runs:
            print(f"\n失败的运行:")
            for run in failed_runs:
                print(f"  - {run}")

        print(f"{'='*70}\n")

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
