import os

import ray
import gym
import numpy as np
import pyspiel
import random
import copy
from typing import Dict, Any, List, Optional, Tuple
import re

@ray.remote(num_cpus=0.1)
class KuhnPokerWorker:
    """
    Ray actor that holds one Kuhn Poker instance and a fixed opponent policy.
    """

    def __init__(self, env_kwargs: Dict[str, Any] = None):
        if env_kwargs is None:
            env_kwargs = {}
        self.config = env_kwargs

        self.env = pyspiel.load_game("kuhn_poker")
        self.state = self.env.new_initial_state()

        # initial ante
        self.bets = [1, 1]

        # agent config
        self.agent_starts = env_kwargs.get("agent_starts", True)
        self.opponent_policy = env_kwargs.get("opponent_policy", "random")

        self._build_opponent()

        self.state_copy = copy.deepcopy(self.state)
        self.bets_copy = copy.deepcopy(self.bets)

    def _build_opponent(self):
        if self.opponent_policy == "mcts":
            from open_spiel.python.algorithms import mcts
            self.mcts_rng = np.random.RandomState(self.config.get("seed", 0))
            evaluator = mcts.RandomRolloutEvaluator(
                self.config.get("rollout_count", 10), self.mcts_rng
            )
            self.mcts_bot = mcts.MCTSBot(
                self.env,
                self.config.get("uct_c", 2.0),
                self.config.get("mcts_sim_num", 100),
                evaluator,
                solve=False,
                random_state=self.mcts_rng,
            )
            self.opponent_policy = "mcts"

        elif self.opponent_policy == "cfr":
            from open_spiel.python.algorithms import cfr
            import gzip
            import pickle

            self.cfr_solver = cfr.CFRSolver(self.env)
            cfr_checkpoint_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "cfr.pkl.gz"
            )
            if os.path.exists(cfr_checkpoint_path):
                print("loading cfr checkpoint!")
                with gzip.open(cfr_checkpoint_path, "rb") as f:
                    self.cfr_avg_policy = pickle.load(f)
            else:
                for _ in range(self.config.get("cfr_iterations", 1000)):
                    self.cfr_solver.evaluate_and_update_policy()
                self.cfr_avg_policy = self.cfr_solver.average_policy()

            self.opponent_policy = "cfr"

        elif self.opponent_policy == "random":
            self.opponent_policy = "random"

        elif self.opponent_policy == "conservative":
            # 保守型：拿到 J(0) 或 Q(1) 总是 Pass。只有拿到 K(2) 才 Bet。
            # 面对 Bet，只有 K(2) 才会 Call。
            self.opponent_policy = "conservative"

        elif self.opponent_policy == "aggressive":
            # 激进型：任何牌都有很高概率 Bet。
            # 面对对方的 Bet，几乎从不 Fold。
            self.opponent_policy = "aggressive"

        elif self.opponent_policy == "intermediate":
            # 中间稳健型：J 必 Pass，K 必 Bet，Q 随机。
            self.opponent_policy = "intermediate"

        elif self.opponent_policy == "model":
            self.opponent_policy = "model"
            from openai import OpenAI

            self.opponent_model = self.config.get("opponent_model")
            if not self.opponent_model:
                raise ValueError("Set env.kuhnpoker.opponent_model to use a model opponent.")
            self.client = OpenAI(
                base_url=self.config.get("opponent_base_url") or os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"),
                api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
            )

        else:
            raise ValueError(f"Unknown opponent: {self.opponent_policy}")

    def _get_rule_based_action(self):
        """
        根据策略类型和当前信息状态返回动作 (0: Pass, 1: Bet)
        """
        opp_id = 1 if self.agent_starts else 0
        info_state = self.state.information_state_string(opp_id)
        card = int(info_state[0])       # 私有牌 (0, 1, 2)
        history = info_state[1:]        # 动作历史 (p, b, pb)

        if self.opponent_policy == "conservative":
            if card == 2:               # 只有拿到 K 才敢玩
                return 1
            return 0                    # J 和 Q 面对任何情况都 Pass/Fold

        if self.opponent_policy == "aggressive":
            if "b" in history:          # 如果对方下注了
                if card == 0: return 0  # 只有拿最小的 J 才会考虑弃牌
                return 1                # Q 和 K 必定跟注 (Call)
            return 1                    # 轮到自己首开时，倾向于下注 (Bet)

        if self.opponent_policy == "intermediate":
            if card == 2: return 1      # K 必注
            if card == 0: return 0      # J 必过
            if card == 1:               # Q 看情况
                return 0 if "b" in history else 1 # 没注就下，有注就跑

        return 0

    def _get_model_action(self):
        """Request the model opponent’s next move."""
        opp_id = 1 - (0 if self.agent_starts else 1)
        info_state = self.state.information_state_string(opp_id)
        info_state = self.get_readable_obs(info_state)

        # 1. 构建 Prompt，明确要求使用 <action> 标签
        prompt = f"""
        You are an expert Kuhn Poker agent.

        # Game Rules
        - Kuhn Poker is a two-player card game. The deck includes only three
        cards: King (K) > Queen (Q) > Jack (J).
        - At the start of each game, both player_0 and player_1 place 1 chip
        into the pot as a blind ante.
        - Each player is dealt a private card, and the third card is set aside
        unseen.
        - The two players take turns acting, starting with player 0. A player
        can choose to:
            - PASS: place no additional chips into the pot.
            - BET: place 1 additional chip into the pot.
        - If a player chooses to <PASS> after the other player’s <BET>, the
        betting player wins the pot.If both players choose to <PASS> or both players choose to <BET>, the
        player with the higher card wins the pot.

        # Player Information
        - In each of your turns, the game state shows your private card and the betting history. You need to choose an action based on your card and the current
        game state.
        - You are playing as Player {opp_id}, opponent is Player {1-opp_id}.

        # Your Goal
        Your goal is to maximize your total chips over the long run by making strategic decisions based on your private card and the betting history.

        # Observation: {info_state}
        Now it's your turn to make a move.
        - Your should first reason step-by-step about the current situation.
        - Then choose ONE action: 0 (Pass/Fold) or 1 (Bet/Call). Respond with the action name inside <action> </action> tag like <action>0</action> or <action>1</action>.
        """

        try:
            response = self.client.chat.completions.create(
                model=self.opponent_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096,
                temperature=0.7,
            )

            full_content = response.choices[0].message.content.strip()
            tag_match = re.search(r'<action>\s*([01])\s*</action>', full_content, re.IGNORECASE | re.DOTALL)

            if tag_match:
                action = int(tag_match.group(1))
            else:
                # 方案 B: 兜底方案。如果标签被写错（比如没有闭合），直接在全文 full_content 中找最后一个 0 或 1
                # 这样即使模型在思考过程中反复横跳，通常结尾处给出的数字才是最终决定
                print(f"Warning: Tag not found. Full content was: {full_content[:100]}...")
                numbers = re.findall(r'[01]', full_content)
                action = int(numbers[-1]) if numbers else 0

        except Exception as e:
            print(f"API Error: {e}")
            action = 0

        # print(f"deepseek prompt: {prompt}, deepseek action: {action}, deepseek response: {full_content}")
        print(f"model action: {action}")
        return action

    def _opponent_random(self):
        legal = self.state.legal_actions()
        return random.choice(legal)

    def _opponent_mcts(self):
        return self.mcts_bot.step(self.state)

    def _opponent_cfr(self):
        opponent_id = 1 if self.agent_starts else 0  # 0 or 1

        action_probs = self.cfr_avg_policy.action_probabilities(
            self.state, opponent_id
        )
        # action_probs: Dict[action_id, prob]

        legal_actions = self.state.legal_actions()
        # 只在合法 action 中选
        best = max(legal_actions, key=lambda a: action_probs.get(a, 0.0))
        return best

    def _get_full_obs(self):
        card_map = {0: "Jack", 1: "Queen", 2: "King"}
        hist = self.state.history()
        cards = {
            "player 0 card": card_map[hist[0]] if len(hist) > 0 else None,
            "player 1 card": card_map[hist[1]] if len(hist) > 1 else None,
        }
        return cards

    def _rollout_chance(self):
        while self.state.is_chance_node():
            outcomes = self.state.chance_outcomes()
            actions, probs = zip(*outcomes)
            a = random.choices(actions, probs)[0]
            self.state.apply_action(a)

    def get_readable_obs(self, info_str):
        card_map = {"0": "Jack", "1": "Queen", "2": "King"}
        my_card_raw = info_str[0]
        my_card_name = card_map.get(my_card_raw, my_card_raw)
        actions_raw = info_str[1:]
        action_list = []

        for i, char in enumerate(actions_raw):
                player_id = i % 2  # 0, 1, 0, 1...
                action_name = "Pass" if char == 'p' else "Bet"
                action_list.append(f"Player {player_id}: {action_name}")

            # 3. 组装输出
        actions_display = " -> ".join(action_list) if action_list else "No actions yet"
        readable_obs = f"Your Card: {my_card_name} | Actions: {actions_display}"

        return readable_obs

    def is_winnable_oracle(self):
        # 1. 基础数据准备
        card_map = {"Jack": 0, "Queen": 1, "King": 2}
        full_obs = self._get_full_obs()
        # 假设你的 full_obs 格式如: {"player 0 card": "Jack", "player 1 card": "King"}
        p0_card = card_map[full_obs["player 0 card"]]
        p1_card = card_map[full_obs["player 1 card"]]

        agent_id = 0 if self.agent_starts else 1
        opp_id = 1 - agent_id
        agent_card = p0_card if agent_id == 0 else p1_card
        opp_card = p0_card if opp_id == 0 else p1_card

        # 2. 定义对手动作逻辑 (确定性 Max Probability)
        def get_opp_action(history_has_bet, current_opp_card):
            policy = self.opponent_policy

            if policy == "conservative":
                return 1 if current_opp_card == 2 else 0

            elif policy == "aggressive":
                if history_has_bet: return 0 if current_opp_card == 0 else 1
                return 1

            elif policy == "intermediate":
                if current_opp_card == 2: return 1
                if current_opp_card == 0: return 0
                return 0 if history_has_bet else 1 # Queen 面对 Bet 弃牌，否则 Bet

            elif policy == "cfr":
                if not history_has_bet:
                    return 1 if current_opp_card == 2 else 0 # K 开注，J/Q 过牌
                else:
                    return 1 if current_opp_card == 2 else 0 # K 跟注，J/Q 弃牌
            return 0

        if self.agent_starts:
            # 方案 A: Agent Check (0)
            opp_res_a = get_opp_action(False, opp_card)
            if opp_res_a == 0: # 对手也 Check -> 比大小
                if agent_card > opp_card: return True
            else: # 对手 Bet -> Agent 选择 Call (比大小) 或 Fold (输)
                if agent_card > opp_card: return True # Agent 可以选择 Call 并获胜

            # 方案 B: Agent Bet (1)
            opp_res_b = get_opp_action(True, opp_card)
            if opp_res_b == 0: # 对手 Fold
                return True # Agent 直接获胜
            else: # 对手 Call -> 比大小
                if agent_card > opp_card: return True

        # --- Agent 是后手 (P1) ---
        else:
            opp_first_act = get_opp_action(False, opp_card)
            if opp_first_act == 0: # 对手 Check
                # Agent 可以 Check 赢 (如果牌大) 或 Bet 赢 (如果能让对方 Fold 或 牌大)
                if agent_card > opp_card: return True # 直接 Check 赢
                opp_res_to_bluff = get_opp_action(True, opp_card)
                if opp_res_to_bluff == 0: return True # Agent 诈唬成功
            else: # 对手首开 Bet
                # Agent 只有 Call 且牌大才能赢 (Fold 必输)
                if agent_card > opp_card: return True

        return False

    def reset(self, seed_for_reset: Optional[int] = None):
        if seed_for_reset is not None:
            np.random.seed(seed_for_reset)
            random.seed(seed_for_reset)
            if self.opponent_policy == "mcts" and self.config.get("seed_mcts", False):
                self.mcts_rng.seed(seed_for_reset)

        self.state = self.env.new_initial_state()
        self._rollout_chance()
        self.bets = [1, 1]

        # If agent starts = False => opponent plays first as player0
        if not self.agent_starts:
            self._opponent_play()
        self.state_copy = copy.deepcopy(self.state)
        self.bets_copy = copy.deepcopy(self.bets)
        obs = self.state.information_state_string(1 if not self.agent_starts else 0)
        obs = self.get_readable_obs(obs)

        return obs, {
            "opponent": self.opponent_policy,
            "agent_starts": self.agent_starts,
            "won": False,
            "draw": False,
            "score": self.state.returns()[0 if self.agent_starts else 1],
            "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}",
            "is_winnable": self.is_winnable_oracle()
        }

    def restart(self):
        self.state = copy.deepcopy(self.state_copy)
        self.bets = copy.deepcopy(self.bets_copy)
        obs = self.state.information_state_string(1 if not self.agent_starts else 0)
        obs = self.get_readable_obs(obs)
        return obs, {
            "opponent": self.opponent_policy,
            "agent_starts": self.agent_starts,
            "won": False,
            "score": self.state.returns()[0 if self.agent_starts else 1],
            "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}"
        }

    def _opponent_play(self):
        """
        Opponent plays first as player0.
        """
        if self.opponent_policy == "random":
            a = self._opponent_random()
        elif self.opponent_policy == "mcts":
            a = self._opponent_mcts()
        elif self.opponent_policy == "cfr":
            a = self._opponent_cfr()
        elif self.opponent_policy in ["conservative", "aggressive", "intermediate"]:
            a = self._get_rule_based_action()
        elif self.opponent_policy == "model":
            a = self._get_model_action()
        else:
            raise ValueError("Unknown opponent policy")

        self.state.apply_action(a)

    def step(self, action: int):
        """
        Agent acts (player1 if agent_starts=False else player0).
        Then opponent plays.
        """
        # 1) 如果已经终局，直接返回当前状态
        if self.state.is_terminal():
            agent_player_id = 0 if self.agent_starts else 1
            obs = self.state.information_state_string(agent_player_id)
            obs = self.get_readable_obs(obs)
            score = self.state.returns()[0 if self.agent_starts else 1]
            print("terminal score:", score, "terminal reward:", score*5)
            return obs, 5*score, True, {
                "opponent": self.opponent_policy,
                "won": score == 2,
                "draw": False,
                "score": score,
                "is_action_valid": True,
                "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}"
            }

        agent_player_id = 0 if self.agent_starts else 1
        opponent_player_id = 1 - agent_player_id

        # 2) 检查 action 是否合法
        legal_actions = self.state.legal_actions()
        if action not in legal_actions:
            obs = self.state.information_state_string(agent_player_id)
            obs = self.get_readable_obs(obs)
            return obs, 0.0, False, {
                "opponent": self.opponent_policy,
                "won": False,
                "draw": False,
                "score": self.state.returns()[0 if self.agent_starts else 1],
                "is_action_valid": False,
                "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}"
            }

        # 3) agent 执行动作
        self.state.apply_action(action)

        # 4) 如果 agent 执行动作后终局
        if self.state.is_terminal():
            payoff = self.state.returns()[agent_player_id]
            reward = 5 * payoff
            # reward = 10 if payoff > 0 else (-10 if payoff < 0 else 0)
            obs = self.state.information_state_string(agent_player_id)
            obs = self.get_readable_obs(obs)
            return obs, reward, True, {
                "opponent": self.opponent_policy,
                "won": payoff > 0,
                "score": payoff,
                "draw": payoff == 0 or abs(payoff) < 1e-6,
                "is_action_valid": True,
                "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}"
            }

        # 5) opponent 行动
        self._opponent_play()

        # 6) opponent 行动后终局
        if self.state.is_terminal():
            payoff = self.state.returns()[agent_player_id]
            reward = 5 * payoff
            # reward = 10 if payoff > 0 else (-10 if payoff < 0 else 0)
            obs = self.state.information_state_string(agent_player_id)
            obs = self.get_readable_obs(obs)
            return obs, reward, True, {
                "opponent": self.opponent_policy,
                "won": payoff > 0,
                "draw": payoff == 0 or abs(payoff) < 1e-6,
                "score": payoff,
                "is_action_valid": True,
                "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}"
            }

        # 7) game continues
        obs = self.state.information_state_string(agent_player_id)
        obs = self.get_readable_obs(obs)
        print("continue score", self.state.returns()[agent_player_id])
        return obs, 0.0, False, {
            "opponent": self.opponent_policy,
            "won": False,
            "draw": False,
            "score": self.state.returns()[agent_player_id],
            "is_action_valid": True,
            "full_obs": f"Your observation: {obs}, cards info: {self._get_full_obs()}"
        }

    def render(self, mode='text'):
        if mode != 'text':
            raise ValueError("Only 'text' render supported")
        return str(self.state)


class KuhnPokerMultiProcessEnv(gym.Env):
    """
    Ray wrapper for Kuhn Poker with opponent.
    """

    def __init__(
        self,
        seed: int = 0,
        env_num: int = 1,
        group_n: int = 1,
        is_train: bool = True,
        env_kwargs: Dict[str, Any] = None
    ):
        super().__init__()
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        self.env_num = env_num
        self.group_n = group_n
        self.num_processes = env_num * group_n
        self.is_train = is_train
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.side_rng = random.Random(seed)

        if env_kwargs is None:
            env_kwargs = {}

        # opponent list support
        self.opponent_list = self.generate_opponent_list(
            opponent_policy=env_kwargs.get("opponent_policy", None),
            opponent_policy_pool=env_kwargs.get("opponent_policy_pool", None)
        )
        if env_kwargs.get("mixed_group", False):
            self.side_rng.shuffle(self.opponent_list)
        print(f"opponent list: {self.opponent_list}")
        # agent_starts list support
        self.agent_starts_list = self._build_agent_starts_list(env_kwargs)
        print(f"agent_starts: {self.agent_starts_list}")

        self.workers = []
        for i in range(self.num_processes):
            kw = dict(env_kwargs)
            kw['seed'] = self.seed
            kw["opponent_policy"] = self.opponent_list[i]
            kw["agent_starts"] = self.agent_starts_list[i]
            self.workers.append(KuhnPokerWorker.remote(kw))

    def _build_agent_starts_list(self, cfg):
        play_mode = cfg.get("play_mode", "first")
        ratio = cfg.get("second_player_ratio", 0.5)

        n = self.num_processes

        if play_mode == "first":
            return [True] * n

        if play_mode == "second":
            return [False] * n

        if play_mode == "mixed":
            num_second = int(round(n * ratio))
            agent_starts = [False] * num_second + [True] * (n - num_second)
            self.side_rng.shuffle(agent_starts)
            return agent_starts

        raise ValueError(f"Unknown play_mode: {play_mode}")

    def generate_opponent_list(self, opponent_policy, opponent_policy_pool):
        """
        Generate the list of opponent policies based on the given pool and ratios.

        Args:
            opponent_policy: str or list/tuple, default None. The policy to be used when opponent_policy_pool is not provided.
            opponent_policy_pool: List of dicts with keys {"policy": str, "ratio": float}, specifying the policies and their ratios.

        Returns:
            opponent_list: List of policies with length equal to num_processes.
        """
        n = self.num_processes
        group_n = self.group_n
        env_num = self.env_num
        if opponent_policy is not None:
            # If opponent_policy is provided, use it directly
            opponent_list = [opponent_policy] * n
        elif opponent_policy_pool is not None:
            # opponent_policy_pool: list of dicts {"policy": str, "ratio": float}
            total = self.num_processes
            policy_counts = []

            for i, item in enumerate(opponent_policy_pool):
                policy = item["policy"]
                ratio = float(item.get("ratio", 0.0))
                env_count = int(round(ratio * env_num))
                policy_counts.append((policy, env_count * group_n))

            # Generate opponent_list
            opponent_list = []
            for policy, count in policy_counts:
                opponent_list += [policy] * count

            # If the rounding error causes too few/many, fix it
            if len(opponent_list) < total:
                opponent_list += ["intermediate"] * (total - len(opponent_list))
            elif len(opponent_list) > total:
                opponent_list = opponent_list[:total]
        else:
            # If neither opponent_policy nor opponent_policy_pool is provided, default to "random"
            opponent_list = ["intermediate"] * self.num_processes

        return opponent_list

    def reset(self):
        if self.is_train:
            seeds = self.rng.randint(0, 2**16-1, size=self.env_num)
        else:
            seeds = self.rng.randint(2**16, 2**32-1, size=self.env_num)
        seeds = np.repeat(seeds, self.group_n).tolist()

        futures = [w.reset.remote(s) for w, s in zip(self.workers, seeds)]
        results = ray.get(futures)
        obs_list, info_list = zip(*results)
        # print("is winnable:", list(info_list))
        winnable = 0
        for w in list(info_list):
            if w['is_winnable']:
                winnable += 1
        # print(f"winnable envs: {winnable}, total envs: {len(list(info_list))}, upper bound: {winnable/len(list(info_list))}")
        return list(obs_list), list(info_list)

    def restart(self):
        futures = [w.restart.remote() for w in self.workers]
        results = ray.get(futures)
        obs_list, info_list = zip(*results)
        return list(obs_list), list(info_list)

    def step(self, actions: List[int]):
        futures = [w.step.remote(a) for w, a in zip(self.workers, actions)]
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = zip(*results)
        return list(obs_list), np.array(reward_list), np.array(done_list), list(info_list)

    def render(self, env_idx: Optional[int] = None, mode='text'):
        if env_idx is not None:
            return ray.get(self.workers[env_idx].render.remote(mode))
        futures = [w.render.remote(mode) for w in self.workers]
        return ray.get(futures)

    def close(self):
        for w in self.workers:
            try:
                ray.kill(w)
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_kuhnpoker_fixed_opponent_envs(seed=0, env_num=1, group_n=1, is_train=True, env_kwargs=None):
    return KuhnPokerMultiProcessEnv(seed, env_num, group_n, is_train, env_kwargs)
