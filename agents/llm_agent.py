"""
LLM Agent for Drug Procurement
Supports dual-mode API calling: ModelScope API and local VLLM
Based on EconGym's LLM Agent implementation
"""
import os
import json
import re
import time
import numpy as np
import torch
from openai import OpenAI
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from collections import deque
import concurrent.futures


class LLMAgent:
    """
    LLM-driven agent for drug procurement bidding
    Supports ModelScope API and local VLLM server
    """
    def __init__(self, env, args, agent_name="enterprises"):
        self.name = 'llm'
        self.env = env
        self.args = args
        self.agent_name = agent_name
        
        # Get dimensions from environment
        self.n_enterprises = env.n_enterprises
        self.obs_dim = env.observation_space.shape[-1]  # 7 (dynamic features only)
        self.action_dim = env.action_space.shape[-1]  # 1
        
        # Device (not used for LLM but kept for consistency)
        self.device = "cpu"
        self.on_policy = True  # LLM is considered on-policy
        
        # LLM configuration
        self.llm_mode = args.get('llm_mode', 'API')  # 'API' or 'vllm'
        self.api_url = args.get('api_url', None)  # 自定义API URL，默认为None使用ModelScope
        self.model_name = args.get('model_name', 'Qwen/Qwen3-235B-A22B-Instruct-2507')
        self.temperature = args.get('temperature', 0.3)
        self.max_tokens = args.get('max_tokens', 256)  # 限制最大生成token数，对于简单任务应该设置较小值
        self.max_retries = args.get('max_retries', 3)
        self.retry_delay = args.get('retry_delay', 1.0)  # seconds
        self.request_timeout = args.get('llm_timeout', 8.0)  # 单次调用超时，避免卡死
        self.use_concurrent_api = args.get('use_concurrent_api', False)
        self.api_rate_limited = False
        self.llm_verbose = args.get('llm_verbose', False)  # 是否打印完整对话上下文
        
        # Get drug name from environment's drug_data
        if hasattr(env, 'drug_data') and 'drug_name' in env.drug_data.columns:
            self.drug_name = env.drug_data['drug_name'].iloc[0]
        else:
            self.drug_name = "Unknown Drug"

        # Dialogue history for recording
        self.dialogue_history = []

        # 价格历史追踪（用于计算价格变化趋势）
        self.last_prices = {}  # 追踪每个企业的上轮价格
        self.price_history = {i: [] for i in range(self.n_enterprises)}

        # 新增：决策记忆存储（基于EconAgent的记忆架构）
        # 每个企业独立的决策-结果对，用于历史回顾和反思
        self.decision_memory = {i: deque(maxlen=3) for i in range(self.n_enterprises)}  # 3轮短期记忆
        self.reflection_step = 5  # 每5步触发一次反思

        # 企业属性差异化（参考EconAgent的设计）
        self.enterprise_attributes = {}
        for i in range(self.n_enterprises):
            # 获取企业类型
            enterprise_type = env.enterprise_types[i] if hasattr(env, 'enterprise_types') else "typeB"
            # 获取成本和市场份额
            cost_i = float(env.costs[i]) if hasattr(env, 'costs') else 0.1
            beta_i = float(env.beta_i[i]) if hasattr(env, 'beta_i') else 0.15
            Pmax = float(env.Pmax) if hasattr(env, 'Pmax') else 1.0

            # 计算成本水平（相对于Pmax）
            cost_ratio = cost_i / Pmax if Pmax > 0 else 0.1
            if cost_ratio < 0.1:
                cost_level = '低'
            elif cost_ratio > 0.2:
                cost_level = '高'
            else:
                cost_level = '中等'

            # 计算市场地位（基于市场份额）
            if beta_i > 0.2:
                market_position = '领先'
            elif beta_i < 0.1:
                market_position = '跟随'
            else:
                market_position = '挑战'

            self.enterprise_attributes[i] = {
                'type': enterprise_type,
                'cost_level': cost_level,
                'market_position': market_position,
                'cost_ratio': cost_ratio,
                'beta_i': beta_i
            }

        # Initialize LLM client based on mode
        self._initialize_client()
        
        print(f"LLM Agent initialized:")
        print(f"  Mode: {self.llm_mode}")
        print(f"  Model: {self.model_name}")
        print(f"  Number of enterprises: {self.n_enterprises}")
        
    def _initialize_client(self):
        """Initialize LLM client based on mode"""
        if self.llm_mode == 'API':
            # API mode: try to get OPENAI_API_KEY or MODELSCOPE_API
            api_key = os.environ.get('OPENAI_API_KEY') or os.environ.get('MODELSCOPE_API')
            if not api_key:
                raise ValueError(
                    "API mode requires an API key. "
                    "Please set OPENAI_API_KEY or MODELSCOPE_API environment variable."
                )

            # 使用自定义 URL 或默认的 ModelScope URL
            base_url = self.api_url or 'https://api-inference.modelscope.cn/v1'
            self.client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=self.request_timeout
            )
            print(f"  Using API: {base_url}")
            print(f"  API Key: {api_key[:10]}...")

        elif self.llm_mode == 'vllm':
            # Local VLLM server mode
            vllm_host = self.args.get('vllm_host', 'localhost')
            vllm_port = self.args.get('vllm_port', 8000)
            base_url = f"http://{vllm_host}:{vllm_port}/v1"

            self.client = OpenAI(
                base_url=base_url,
                api_key="EMPTY"  # VLLM doesn't require API key
            )
            print(f"  Using local VLLM server at {base_url}")

            # Auto-detect model name from VLLM server
            try:
                print(f"  Auto-detecting model from VLLM server...")
                models = self.client.models.list()
                if models.data and len(models.data) > 0:
                    # Use the first available model
                    detected_model = models.data[0].id
                    self.model_name = detected_model
                    print(f"  ✓ Detected model: {self.model_name}")
                else:
                    print(f"  ⚠ Warning: No models found on VLLM server, using configured model: {self.model_name}")
            except Exception as e:
                print(f"  ⚠ Warning: Failed to auto-detect model from VLLM server: {e}")
                print(f"  Using configured model: {self.model_name}")

        else:
            raise ValueError(f"Unknown llm_mode: {self.llm_mode}. Must be 'API' or 'vllm'")

    def _build_history_summary(self, enterprise_id: int) -> str:
        """
        构造最近3轮的历史决策摘要（基于EconAgent的记忆模块设计）

        Args:
            enterprise_id: 企业ID

        Returns:
            格式化的历史摘要字符串
        """
        memory = self.decision_memory[enterprise_id]
        if len(memory) == 0:
            return ""

        memory_list = list(memory)
        lines = ["\n【历史决策回顾】"]
        for i, record in enumerate(memory_list):
            trend = ""
            if i > 0:
                prev = memory_list[i-1]
                if record['profit'] > prev['profit']:
                    trend = "（利润↑）"
                elif record['profit'] < prev['profit']:
                    trend = "（利润↓）"
            lines.append(f"- 第{record['step']}轮：报价{record['price']:.2f}，"
                         f"利润{record['profit']:.4f}，排名第{record['rank']}，"
                         f"中标{record['prob']:.0%}{trend}")
        return "\n".join(lines)

    def _build_reflection_prompt(self, enterprise_id: int) -> str:
        """
        构造周期性反思提示（每5步触发，参考EconAgent的反思模块）

        Args:
            enterprise_id: 企业ID

        Returns:
            格式化的反思提示字符串
        """
        memory = self.decision_memory[enterprise_id]
        if len(memory) < 2:
            return ""

        memory_list = list(memory)
        profits = [m['profit'] for m in memory_list]
        prices = [m['price'] for m in memory_list]
        probs = [m['prob'] for m in memory_list]

        avg_profit = np.mean(profits)
        avg_prob = np.mean(probs)

        if prices[-1] > prices[0] * 1.01:
            price_trend = "上升"
        elif prices[-1] < prices[0] * 0.99:
            price_trend = "下降"
        else:
            price_trend = "稳定"

        return f"""
【策略反思】
过去{len(memory_list)}轮表现分析：
- 平均利润：{avg_profit:.4f}，平均中标概率：{avg_prob:.0%}
- 价格趋势：{price_trend}（{prices[0]:.2f}→{prices[-1]:.2f}）
- 思考：当前策略是否有效？是否需要调整报价以提高利润或中标概率？
"""

    def _explain_profit_change(self, obs: np.ndarray, enterprise_id: int) -> str:
        """
        解释利润变化原因，帮助LLM理解决策与结果的因果关系
        （参考EconAgent的感知模块设计）

        Args:
            obs: 当前观测向量
            enterprise_id: 企业ID

        Returns:
            格式化的利润变化解释字符串
        """
        memory = self.decision_memory[enterprise_id]
        if len(memory) < 2:
            return ""

        memory_list = list(memory)
        current = memory_list[-1]
        previous = memory_list[-2]

        profit_change = current['profit'] - previous['profit']
        price_change = current['price'] - previous['price']
        prob_change = current['prob'] - previous['prob']

        explanation = "\n【利润变化分析】\n"
        if abs(profit_change) < 0.0001:
            explanation += "利润基本持平，当前策略效果稳定。"
        elif profit_change > 0:
            if price_change < 0:
                explanation += f"利润上升{profit_change:.4f}，降价策略有效（中标概率{'+' if prob_change>0 else ''}{prob_change:.0%}）。"
            elif price_change > 0:
                explanation += f"利润上升{profit_change:.4f}，提价后仍保持竞争力。"
            else:
                explanation += f"利润上升{profit_change:.4f}，市场条件改善。"
        else:
            if price_change > 0:
                explanation += f"利润下降{abs(profit_change):.4f}，价格过高导致竞争力下降，建议降价。"
            elif price_change < 0:
                explanation += f"利润下降{abs(profit_change):.4f}，降价幅度可能过大，利润率压缩。"
            else:
                explanation += f"利润下降{abs(profit_change):.4f}，竞争加剧，需调整策略。"

        return explanation

    def build_prompt(self, obs: np.ndarray, enterprise_id: int, step: int,
                     info: Optional[Dict] = None) -> str:
        """
        构造LLM提示词（基于EconAgent的感知-记忆-决策架构增强）

        正确的10维观测向量定义（来自 drug_procurement_env.py 第346-357行）：
        obs[0]: Pmax - 最高有效申报价
        obs[1]: rho - 约定采购比例 (通常0.7)
        obs[2]: x - 中选企业数
        obs[3]: omega_i - 价格联动系数
        obs[4]: P_i^{t-1} - 上轮报价
        obs[5]: profit^{t-1} - 上轮利润
        obs[6]: Q0 - 约定采购量
        obs[7]: Qe - 实际采购量
        obs[8]: C_i - 企业私有成本
        obs[9]: t_norm - 归一化轮次
        """
        # 正确解析10维观测向量
        Pmax = float(obs[0])           # 最高有效申报价
        rho = float(obs[1])            # 约定采购比例
        x = int(obs[2])                # 中选企业数
        omega_i = float(obs[3])        # 价格联动系数
        price_prev = float(obs[4])     # 上轮报价 P_i^{t-1}
        profit_prev = float(obs[5])    # 上轮利润 profit^{t-1}
        Q0 = float(obs[6])             # 约定采购量
        Qe = float(obs[7])             # 实际采购量
        C_i = float(obs[8])            # 企业私有成本
        t_normalized = float(obs[9])   # 归一化轮次

        # 从环境获取市场份额 beta_i（固定参数，不在obs中）
        beta_i = float(self.env.beta_i[enterprise_id, 0]) if hasattr(self.env, 'beta_i') else 0.15

        # 从info字典获取动态指标
        if info is not None:
            # 计算对手平均报价
            all_prices = info.get('prices', np.zeros((self.n_enterprises, 1))).flatten()
            if np.sum(all_prices) > 0:
                opponent_prices = np.delete(all_prices, enterprise_id)
                mean_opponent_price = float(np.mean(opponent_prices)) if len(opponent_prices) > 0 else price_prev
            else:
                mean_opponent_price = price_prev

            # 获取中选状态 (0/1)
            selection_status = info.get('selection_status', np.zeros((self.n_enterprises, 1))).flatten()
            selection_prob_prev = float(selection_status[enterprise_id])

            # 计算价格排名 (1=最低价, n=最高价)
            price_rank_advantages = info.get('price_rank_advantages', np.ones((self.n_enterprises, 1))).flatten()
            price_rank_adv = price_rank_advantages[enterprise_id]
            price_rank = int(round(1 + (1 - price_rank_adv) * (self.n_enterprises - 1)))
        else:
            # 首轮或无info时使用默认值
            mean_opponent_price = price_prev
            selection_prob_prev = 0.0
            price_rank = self.n_enterprises

        # 企业信息
        enterprise_name = self.env.enterprise_names[enterprise_id]
        attr = self.enterprise_attributes.get(enterprise_id, {})
        cost_level = attr.get('cost_level', '中等')
        market_position = attr.get('market_position', '挑战')

        # 计算相对价格差异（用百分比表达，避免直接暴露绝对值）
        if mean_opponent_price > 0 and price_prev > 0:
            price_diff_pct = (price_prev - mean_opponent_price) / mean_opponent_price * 100
        else:
            price_diff_pct = 0.0

        # 计算价格变化趋势
        last_price = self.last_prices.get(enterprise_id, price_prev)
        price_trend = price_prev - last_price

        # 新增：构造历史记忆摘要（基于EconAgent的记忆模块）
        history_summary = self._build_history_summary(enterprise_id)

        # 新增：周期性反思提示（每5步触发，基于EconAgent的反思模块）
        reflection_prompt = ""
        if step > 0 and step % self.reflection_step == 0:
            reflection_prompt = self._build_reflection_prompt(enterprise_id)

        # 新增：利润变化解释（帮助LLM理解因果关系）
        profit_explanation = self._explain_profit_change(obs, enterprise_id)

        # 中选状态描述
        selection_status_desc = "已中选" if selection_prob_prev > 0.5 else "未中选"

        # 整合到prompt中（在"当前状态"之前插入历史和反思）
        prompt = f"""你是{enterprise_name}的定价策略师，参与药品「{self.drug_name}」的国家集中带量采购竞标。
企业特征：{cost_level}成本、{market_position}地位。

【集采机制】
- 最高限价(Pmax): {Pmax:.2f}元
- 约定采购比例(rho): {rho:.0%}
- 约定采购量(Q0): {Q0:.0f}单位
- 中选企业数(x): {x}家

{history_summary}{reflection_prompt}{profit_explanation}

【当前状态】(第{step+1}轮，进度{t_normalized:.0%})
- 上轮报价: {price_prev:.4f}元
- 上轮利润: {profit_prev:.2f}元
- 相对市场均价: {'+' if price_diff_pct >= 0 else ''}{price_diff_pct:.1f}%
- 价格排名: 第{price_rank}名/{self.n_enterprises}家
- 中选状态: {selection_status_desc}
- 价格趋势: {'上涨' if price_trend > 0.005 else '下降' if price_trend < -0.005 else '持平'}

【私有信息】
- 成本(C_i): {C_i:.4f}元
- 市场份额(beta_i): {beta_i:.2%}

【报价范围】[{C_i:.4f}, {Pmax:.4f}]

输出格式（严格JSON）：
{{"reasoning": "决策逻辑，3-5句话简单表述", "bid_price": <浮点数>}}"""

        return prompt
    
    def extract_json(self, llm_output: str) -> Optional[Dict]:
        """
        Extract JSON from LLM output
        Tries multiple strategies to parse JSON
        
        Args:
            llm_output: Raw output from LLM
            
        Returns:
            Parsed JSON dict or None if parsing fails
        """
        # Strategy 1: Direct parse
        try:
            return json.loads(llm_output)
        except:
            pass
        
        # Strategy 2: Extract ```json ... ``` block
        pattern_json = r"```json\s*([\s\S]*?)\s*```"
        match = re.search(pattern_json, llm_output, re.IGNORECASE)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except:
                pass
        
        # Strategy 3: Extract any ``` ... ``` block
        pattern_code = r"```([\s\S]*?)```"
        match = re.search(pattern_code, llm_output)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except:
                pass
        
        # Strategy 4: Extract from first { to last }
        start_idx = llm_output.find("{")
        end_idx = llm_output.rfind("}")
        if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
            try:
                return json.loads(llm_output[start_idx:end_idx+1].strip())
            except:
                pass
        
        return None
    
    def call_llm_with_retry(self, prompt: str, enterprise_id: int) -> Tuple[Optional[Dict], str]:
        """
        Call LLM API with retry mechanism
        
        Args:
            prompt: Input prompt
            enterprise_id: Enterprise ID for logging
            
        Returns:
            Tuple of (parsed_decision, raw_response)
        """
        if self.llm_mode == 'API' and self.api_rate_limited:
            # 已触发限流，直接走回退策略，避免重复请求
            return None, ""

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,  # 限制最大生成token数，加快推理速度
                    timeout=self.request_timeout,
                )
                
                raw_response = response.choices[0].message.content
                decision = self.extract_json(raw_response)
                
                if decision is not None and 'bid_price' in decision:
                    return decision, raw_response
                else:
                    print(f"Warning: Failed to parse LLM output for enterprise {enterprise_id+1}, attempt {attempt+1}/{self.max_retries}")
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay * (2 ** attempt))  # Exponential backoff
                    
            except Exception as e:
                err_msg = str(e)
                print(f"Error calling LLM for enterprise {enterprise_id+1}, attempt {attempt+1}/{self.max_retries}: {err_msg}")
                if "429" in err_msg or "Request limit exceeded" in err_msg:
                    self.api_rate_limited = True
                    break
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
        
        return None, ""

    def get_action_single(self, obs: np.ndarray, enterprise_id: int, step: int,
                          info: Optional[Dict] = None) -> float:
        """
        Get action for a single enterprise

        Args:
            obs: Observation for the enterprise (10-dim vector)
            enterprise_id: Enterprise ID
            step: Current step number
            info: Optional info dict from environment containing prices, selection_status, etc.

        Returns:
            Action (normalized to [-1, 1])
        """
        # Build prompt with info
        prompt = self.build_prompt(obs, enterprise_id, step, info=info)

        # Call LLM with retry
        decision, raw_response = self.call_llm_with_retry(prompt, enterprise_id)

        # Record dialogue history
        dialogue_entry = {
            'step': step,
            'enterprise_id': enterprise_id + 1,
            'enterprise_name': self.env.enterprise_names[enterprise_id],
            'timestamp': datetime.now().isoformat(),
            'input_prompt': prompt,
            'output_response': raw_response,
            'parsed_decision': decision
        }
        self.dialogue_history.append(dialogue_entry)

        # 打印完整对话上下文（如果启用llm_verbose）
        if self.llm_verbose:
            print(f"\n{'='*60}")
            print(f"[LLM对话] Enterprise {enterprise_id+1} - Step {step}")
            print(f"{'='*60}")
            print(f"[输入Prompt]\n{prompt}")
            print(f"\n[LLM输出]\n{raw_response}")
            print(f"{'='*60}\n")

        # Parse action
        if decision is not None and 'bid_price' in decision:
            bid_price = float(decision['bid_price'])

            # Validate bid price - 使用正确的10维观测索引
            # obs[0]: Pmax, obs[4]: price_prev, obs[8]: C_i
            Pmax = float(obs[0])   # 最高有效申报价
            C_i = float(obs[8])    # 企业私有成本

            # Clip to valid range
            bid_price = np.clip(bid_price, C_i, Pmax)

            # 更新价格历史（用于下一轮计算价格变化趋势）
            price_prev = float(obs[4])  # 正确: obs[4] 是上轮报价
            if self.price_history[enterprise_id]:
                self.last_prices[enterprise_id] = self.price_history[enterprise_id][-1]
            else:
                self.last_prices[enterprise_id] = price_prev
            self.price_history[enterprise_id].append(bid_price)

            # 更新决策记忆（用于历史回顾和反思）
            # 从obs获取正确的利润
            profit_prev = float(obs[5])  # 正确: obs[5] 是上轮利润

            # 从info获取价格排名和中选状态
            if info is not None:
                price_rank_advantages = info.get('price_rank_advantages', np.ones((self.n_enterprises, 1))).flatten()
                price_rank_adv = price_rank_advantages[enterprise_id]
                price_rank = int(round(1 + (1 - price_rank_adv) * (self.n_enterprises - 1)))

                selection_status = info.get('selection_status', np.zeros((self.n_enterprises, 1))).flatten()
                selection_prob_prev = float(selection_status[enterprise_id])
            else:
                price_rank = self.n_enterprises
                selection_prob_prev = 0.0

            self.decision_memory[enterprise_id].append({
                'step': step,
                'price': bid_price,
                'profit': profit_prev,
                'rank': price_rank,
                'prob': selection_prob_prev
            })

            # Convert to normalized action in [-1, 1]
            # bid_price = C_i + (action + 1) / 2 * (Pmax - C_i)
            # => action = 2 * (bid_price - C_i) / (Pmax - C_i) - 1
            action = 2.0 * (bid_price - C_i) / (Pmax - C_i + 1e-8) - 1.0
            action = np.clip(action, -1.0, 1.0)

            print(f"  Enterprise {enterprise_id+1}: bid_price={bid_price:.2f}, action={action:.3f}")
            return action
        else:
            raise RuntimeError(
                f"LLM 决策失败：enterprise {enterprise_id+1}, step {step}, 已用尽重试仍未获得有效bid_price。"
            )

    def get_action(self, obs_tensor: torch.Tensor, step: int = 0,
                   info: Optional[Dict] = None) -> np.ndarray:
        """
        Get actions for all enterprises
        Supports concurrent API calls for VLLM mode

        Args:
            obs_tensor: Observation tensor of shape (n_enterprises, obs_dim)
            step: Current step number
            info: Optional info dict from environment containing prices, selection_status, etc.

        Returns:
            Actions array of shape (n_enterprises, action_dim)
        """
        # Convert to numpy
        if isinstance(obs_tensor, torch.Tensor):
            obs_np = obs_tensor.cpu().numpy()
        else:
            obs_np = np.array(obs_tensor)

        print(f"\nStep {step}: Getting actions for {self.n_enterprises} enterprises...")

        # 并发调用：vllm 默认并发；API 若启用并发，可显著降低总时长
        use_concurrent = (
            (self.llm_mode == 'vllm' and self.args.get('use_concurrent', True)) or
            (self.llm_mode == 'API' and self.use_concurrent_api and not self.api_rate_limited)
        )

        if use_concurrent:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.n_enterprises) as executor:
                futures = [
                    executor.submit(self.get_action_single, obs_np[i], i, step, info)
                    for i in range(self.n_enterprises)
                ]
                actions = [future.result() for future in futures]
        else:
            # Sequential execution for ModelScope API (to avoid rate limits)
            actions = [
                self.get_action_single(obs_np[i], i, step, info)
                for i in range(self.n_enterprises)
            ]

        # Convert to array
        actions_array = np.array(actions).reshape(self.n_enterprises, self.action_dim)
        return actions_array

    def train(self, transition_dict):
        """
        Train method for LLM agent
        LLM agents don't require training, so this returns None for losses

        Args:
            transition_dict: Dictionary containing transitions (not used)

        Returns:
            Tuple of (None, None) for actor_loss and critic_loss
        """
        # LLM doesn't need training
        # Return None to indicate no loss values
        return None, None

    def save(self, dir_path):
        """
        Save dialogue history

        Args:
            dir_path: Directory to save to
        """
        import os
        from pathlib import Path

        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)

        # Save dialogue history
        dialogue_path = dir_path / "dialogue_history.json"
        with open(dialogue_path, 'w', encoding='utf-8') as f:
            json.dump(self.dialogue_history, f, indent=2, ensure_ascii=False)

        print(f"Dialogue history saved to: {dialogue_path}")

    def reset_dialogue_history(self):
        """Reset dialogue history for new episode"""
        self.dialogue_history = []