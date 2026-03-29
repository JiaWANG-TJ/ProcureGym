**[English](README_EN.md)** | 中文

<div align="center">

# 💊 ProcureGym

[快速开始](#-快速开始) • [安装指南](#-安装) • [项目结构](#-项目结构)

</div>

---

## 📖 简介

**ProcureGym**是首个面向国家药品集采的大模型智能体模拟平台，由**上海创智学院研究团队**联合复旦大学与同济大学的学者共同研发。我们将中国药品集中采购场景建模为多智能体的马尔可夫博弈过程，以研究企业的最优报价策略，并支持集采政策/市场参数的敏感性分析。

**核心特性：**

- 🏥 **首个面向集采场景的Markov Game多智能体平台**：完整建模状态空间、动作空间、转移函数与奖励函数
- 🧪 **权威渠道数据来源**：[上海阳光医药采购官网](https://www.smpaa.cn/)、[国家药品监督管理局药品审评中心官网](https://www.cde.org.cn/) 等，覆盖7批次、325种药品、2267家企业
- 🤖 **三类异构智能体建模**：支持强化学习（IPPO/MAPPO）、大语言模型（LLM）、启发式规则（Rule-Based）
- 📊 **完整实验工具链**：敏感性分析、批量实验、可视化演示

---

## 🚀 快速开始

### 单药品仿真示例

以第2批次之中的药品 `drug_68`为例，运行四种算法：

```bash
# IPPO 训练（强化学习）
python main.py --algorithm ippo --drug_id drug_68 --round_id 2 --n_episodes 1000 --episode_length 50

# MAPPO 训练（强化学习）
python main.py --algorithm mappo --drug_id drug_68 --round_id 2 --n_episodes 1000 --episode_length 50

# LLM Agent（大语言模型，需配置API）
python main.py --algorithm llm --drug_id drug_68 --round_id 2 --n_episodes 1 --episode_length 50

# Rule-Based（启发式规则）
python main.py --algorithm rule_based --drug_id drug_68 --round_id 2 --n_episodes 1 --episode_length 50
```

### 核心参数说明

| 参数                 | 说明              | 示例                                                      |
| -------------------- | ----------------- | --------------------------------------------------------- |
| `--algorithm`      | 选择算法类型      | `ippo`, `mappo`, `llm`, `rule_based`              |
| `--drug_id`        | 药品ID            | `drug_68`（单个药品）；`all`（当前批次所有药品）      |
| `--round_id`       | 采购批次ID        | `2`（单批次）；`2 3 4`（多批次）；`all`（所有批次） |
| `--n_episodes`     | 训练轮数          | RL算法建议 `1000`+；LLM/Rule建议 `1`                  |
| `--episode_length` | 每轮步数          | 建议 `50`                                               |
| `--llm_mode`       | LLM调用方式       | `API`（云端）；`vllm`（本地部署）                     |
| `--llm_verbose`    | 打印LLM上下文详情 | `true` 或 `false`                                     |

### 批量训练示例

```bash
# 训练第2批次所有药品（IPPO）
python main.py --algorithm ippo --drug_id all --n_episodes 1000 --episode_length 50  --round_id 2

# 训练第所有批次所有药品（IPPO）
python main.py --algorithm ippo --drug_id all --n_episodes 1000 --episode_length 50 --round_id all 
```

### 敏感性分析实验

支持对5个关键政策参数进行敏感性分析：

| 参数     | 含义           | 配置文件          |
| -------- | -------------- | ----------------- |
| `rho`  | 约定采购量比例 | `exp_rho.yaml`  |
| `Pmax` | 最高有效申报价 | `exp_Pmax.yaml` |
| `Ci`   | 企业生产成本   | `exp_Ci.yaml`   |
| `Q0`   | 约定采购量     | `exp_Q0.yaml`   |
| `Qe`   | 实际采购量     | `exp_Qe.yaml`   |

**运行示例：**

```bash
# rho 实验
python run_experiment.py --config cfg/experiments/exp_rho.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Pmax 实验
python run_experiment.py --config cfg/experiments/exp_Pmax.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Ci 实验
python run_experiment.py --config cfg/experiments/exp_Ci.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Q0 实验
python run_experiment.py --config cfg/experiments/exp_Q0.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Qe 实验
python run_experiment.py --config cfg/experiments/exp_Qe.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2
```

**命令行参数：**

| 参数             | 说明             | 示例                                     |
| ---------------- | ---------------- | ---------------------------------------- |
| `--config`     | 实验配置文件路径 | 见上表                                   |
| `--algorithms` | 算法类型         | `ippo`；`ippo mappo`（多个）         |
| `--drug-ids`   | 药品ID           | `drug_68`；`drug_68 drug_70`（多个） |
| `--round-ids`  | 批次ID           | `2`；`2 3 4`（多个）；`all`        |

---

## 📦 安装

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/yourusername/ProcureGym.git
cd ProcureGym

# 2. 安装依赖
pip install -r requirements.txt
```

### LLM Agent 配置（可选）

LLM Agent 支持两种运行模式：**API模式**（云端）和 **VLLM模式**（本地部署）。

#### 方式一：API 模式（例如: ModelScope/openAI API）

1. **获取 API Key**：访问 [ModelScope官网](https://www.modelscope.cn/) → 个人中心 → API Tokens
2. **设置环境变量**：

   ```bash
   # Linux/macOS
   export MODELSCOPE_API_KEY=ms-xxxxxxxxxxxxxx

   # Windows PowerShell
   $env:MODELSCOPE_API_KEY="ms-xxxxxxxxxxxxxx"
   ```
3. **运行**：

   ```bash
   python main.py --algorithm llm --llm_mode API --drug_id drug_68 --round_id 2
   ```

#### 方式二：VLLM 模式（本地部署）

1. **启动 VLLM 服务**：

   ```bash
   # 安装 vllm
   pip install vllm

   # 启动服务（以 Qwen2.5-7B 为例）
   vllm serve /path/to/Qwen2.5-7B-Instruct \
       --host 0.0.0.0 \
       --port 8000 \
       --trust-remote-code \
       --tensor-parallel-size 2 \
       --gpu-memory-utilization 0.9
   ```
2. **运行**：

   ```bash
   python main.py --algorithm llm --llm_mode vllm --drug_id drug_68 --round_id 2
   ```

---

## 📂 项目结构

```
ProcureGym/
├── main.py                 # 主入口
├── runner.py               # 训练管理
├── requirements.txt
├── agents/                 # 智能体
│   ├── ppo_agent.py       # IPPO/MAPPO
│   ├── llm_agent.py       # LLM Agent
│   └── rule_based_agent.py
├── env/
│   └── drug_procurement_env.py  # Markov Game环境
├── cfg/                    # 配置文件
│   ├── ippo.yaml
│   ├── mappo.yaml
│   ├── llm.yaml
│   └── rule_based.yaml
├── input_data/             # 输入数据
└── result/                 # 输出结果
```

---

## 📚 引用

```bibtex
@misc{wang2026procuregymmultiagentmarkovgame,
      title={ProcureGym: A Multi-Agent Markov Game Framework for Modeling National Volume-based Drug Procurement},
      author={Jia Wang and Qian Xu and Xuanwen Ding and Zhuangqi Li and Chao He and Bao Liu and Zhongyu Wei},
      year={2026},
      eprint={2603.23880},
      archivePrefix={arXiv},
      primaryClass={cs.SI},
      url={https://arxiv.org/abs/2603.23880},
}
```
