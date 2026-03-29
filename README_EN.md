
**English** | [中文](README.md)

<div align="center">

# 💊 ProcureGym

[Quick Start](#-quick-start) • [Installation Guide](#-installation) • [Project Structure](#-project-structure)

</div>

---

## 📖 Introduction

**ProcureGym** is the premier LLM-based agent simulation platform dedicated to national centralized drug procurement, jointly developed by the research team at the **Shanghai Innovation Institute** in collaboration with scholars from Fudan University and Tongji University. We model the centralized pharmaceutical procurement scenario in China as a multi-agent Markov game process to investigate the optimal bidding strategies of firms and support the sensitivity analysis of procurement policy/market parameters.

**Core Features:**

- 🏥 **First Markov Game Multi-Agent Platform for Procurement Scenarios**: Complete modeling of state space, action space, transition function, and reward function
- 🧪 **Authoritative Data Sources**: [Shanghai Sunshine Medical Procurement All-In-One](https://www.smpaa.cn/), [Center for Drug Evaluation (CDE), National Medical Products Administration](https://www.cde.org.cn/), among others, covering 7 batches, 325 drugs, and 2,267 companies
- 🤖 **Three Types of Heterogeneous Agents**: Support for Reinforcement Learning (IPPO/MAPPO), Large Language Models (LLM), and Rule-Based heuristics
- 📊 **Complete Experimental Toolkit**: Sensitivity analysis, batch experiments, and visualization demos

---

## 🚀 Quick Start

### Single Drug Simulation Example

Using `drug_68` from Batch 2 as an example, run four algorithms:

```bash
# IPPO Training (Reinforcement Learning)
python main.py --algorithm ippo --drug_id drug_68 --round_id 2 --n_episodes 1000 --episode_length 50

# MAPPO Training (Reinforcement Learning)
python main.py --algorithm mappo --drug_id drug_68 --round_id 2 --n_episodes 1000 --episode_length 50

# LLM Agent (Large Language Model, requires API configuration)
python main.py --algorithm llm --drug_id drug_68 --round_id 2 --n_episodes 1 --episode_length 50

# Rule-Based (Heuristic Rules)
python main.py --algorithm rule_based --drug_id drug_68 --round_id 2 --n_episodes 1 --episode_length 50
```

### Core Parameter Description

| Parameter            | Description                 | Example                                                                   |
| -------------------- | --------------------------- | ------------------------------------------------------------------------- |
| `--algorithm`      | Select algorithm type       | `ippo`, `mappo`, `llm`, `rule_based`                              |
| `--drug_id`        | Drug ID                     | `drug_68` (single drug); `all` (all drugs in current batch)           |
| `--round_id`       | Procurement batch ID        | `2` (single batch); `2 3 4` (multiple batches); `all` (all batches) |
| `--n_episodes`     | Number of training episodes | RL algorithms recommend `1000`+; LLM/Rule recommend `1`               |
| `--episode_length` | Number of steps per episode | Recommend `50`                                                          |
| `--llm_mode`       | LLM invocation mode         | `API` (cloud); `vllm` (local deployment)                              |
| `--llm_verbose`    | Print LLM context details   | `true` or `false`                                                     |

### Batch Training Example

```bash
# Train all drugs in Batch 2 (IPPO)
python main.py --algorithm ippo --drug_id all --n_episodes 1000 --episode_length 50 --round_id 2

# Train all drugs in all batches (IPPO)
python main.py --algorithm ippo --drug_id all --n_episodes 1000 --episode_length 50 --round_id all 
```

### Sensitivity Analysis Experiments

Supports sensitivity analysis on 5 key policy parameters:

| Parameter | Meaning                         | Configuration File |
| --------- | ------------------------------- | ------------------ |
| `rho`   | Agreed procurement volume ratio | `exp_rho.yaml`   |
| `Pmax`  | Maximum effective bid price     | `exp_Pmax.yaml`  |
| `Ci`    | Company production cost         | `exp_Ci.yaml`    |
| `Q0`    | Agreed procurement volume       | `exp_Q0.yaml`    |
| `Qe`    | Actual procurement volume       | `exp_Qe.yaml`    |

**Example Commands:**

```bash
# rho experiment
python run_experiment.py --config cfg/experiments/exp_rho.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Pmax experiment
python run_experiment.py --config cfg/experiments/exp_Pmax.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Ci experiment
python run_experiment.py --config cfg/experiments/exp_Ci.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Q0 experiment
python run_experiment.py --config cfg/experiments/exp_Q0.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2

# Qe experiment
python run_experiment.py --config cfg/experiments/exp_Qe.yaml --algorithms ippo --drug-ids drug_68 --round-ids 2
```

**Command-line Parameters:**

| Parameter        | Description            | Example                                     |
| ---------------- | ---------------------- | ------------------------------------------- |
| `--config`     | Experiment config file | See table above                             |
| `--algorithms` | Algorithm type         | `ippo`; `ippo mappo` (multiple)         |
| `--drug-ids`   | Drug ID                | `drug_68`; `drug_68 drug_70` (multiple) |
| `--round-ids`  | Batch ID               | `2`; `2 3 4` (multiple); `all`        |

---

## 📦 Installation

### Installation Steps

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/ProcureGym.git
cd ProcureGym

# 2. Install dependencies
pip install -r requirements.txt
```

### LLM Agent Configuration (Optional)

LLM Agent supports two running modes: **API Mode** (cloud) and **VLLM Mode** (local deployment).

#### Method 1: API Mode (e.g., ModelScope/OpenAI API)

1. **Get API Key**: Visit [ModelScope Official Website](https://www.modelscope.cn/) → Personal Center → API Tokens
2. **Set Environment Variable**:

   ```bash
   # Linux/macOS
   export MODELSCOPE_API_KEY=ms-xxxxxxxxxxxxxx

   # Windows PowerShell
   $env:MODELSCOPE_API_KEY="ms-xxxxxxxxxxxxxx"
   ```
3. **Run**:

   ```bash
   python main.py --algorithm llm --llm_mode API --drug_id drug_68 --round_id 2
   ```

#### Method 2: VLLM Mode (Local Deployment)

1. **Start VLLM Service**:

   ```bash
   # Install vllm
   pip install vllm

   # Start service (using Qwen2.5-7B as example)
   vllm serve /path/to/Qwen2.5-7B-Instruct \
       --host 0.0.0.0 \
       --port 8000 \
       --trust-remote-code \
       --tensor-parallel-size 2 \
       --gpu-memory-utilization 0.9
   ```
2. **Run**:

   ```bash
   python main.py --algorithm llm --llm_mode vllm --drug_id drug_68 --round_id 2
   ```

---

## 📂 Project Structure

```
ProcureGym/
├── main.py                 # Main entry point
├── runner.py               # Training management
├── requirements.txt
├── agents/                 # Agents
│   ├── ppo_agent.py       # IPPO/MAPPO
│   ├── llm_agent.py       # LLM Agent
│   └── rule_based_agent.py
├── env/
│   └── drug_procurement_env.py  # Markov Game environment
├── cfg/                    # Configuration files
│   ├── ippo.yaml
│   ├── mappo.yaml
│   ├── llm.yaml
│   └── rule_based.yaml
├── input_data/             # Input data
└── result/                 # Output results
```

---

## 📚 Citation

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
