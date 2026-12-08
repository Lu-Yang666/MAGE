# tictactoe_fixed_opponent.py
import ray
import gym
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import copy
import random
import pyspiel
from open_spiel.python.algorithms.mcts import MCTSBot, RandomRolloutEvaluator

# -------------------------
# 1) 单局 TicTacToe 游戏逻辑（agent = player 1）
# -------------------------
class TicTacToe:
    """
    Tic-Tac-Toe core game.
    - board_size: board_size x board_size
    - players: 1 (agent, X) and 2 (opponent, O)
    - actions passed to step() are 0-based (row, col)
    """
    def __init__(self, board_size: int = 3):
        self.board_size = int(board_size)
        self.reset()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            np.random.seed(int(seed) % (2**31))
            random.seed(int(seed) % (2**31))
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)  # 0 empty, 1 X, 2 O
        self.current_player = 1  # agent always starts as player 1 in this design
        self.done = False
        self.winner: Optional[int] = None
        self.action_seq = []
        return self.render_board(), {"won": False}

    def copy(self):
        new = TicTacToe(self.board_size)
        new.board = self.board.copy()
        new.current_player = self.current_player
        new.done = self.done
        new.winner = self.winner
        new.action_seq = list(self.action_seq)
        return new

    def legal_actions(self) -> List[Tuple[int,int]]:
        coords = list(zip(*np.where(self.board == 0)))
        return [(int(r), int(c)) for (r,c) in coords]

    def check_win(self, player: int) -> bool:
        b = self.board
        n = self.board_size
        # rows / cols
        for i in range(n):
            if np.all(b[i, :] == player) or np.all(b[:, i] == player):
                return True
        # diagonals
        if np.all(np.diag(b) == player) or np.all(np.diag(np.fliplr(b)) == player):
            return True
        return False

    def render_board(self) -> str:
        symbols = {0: ".", 1: "X", 2: "O"}
        lines = []
        for i in range(self.board_size):
            lines.append(" ".join(symbols[int(self.board[i, j])] for j in range(self.board_size)))
        return "\n".join(lines)

# -------------------------
# 2) 固定策略 (opponent) 实现：rule / random
# -------------------------
def opponent_policy_random(board: np.ndarray) -> Tuple[int,int]:
    empties = list(zip(*np.where(board == 0)))
    return tuple(map(int, random.choice(empties)))

def opponent_policy_rule(board: np.ndarray) -> Tuple[int,int]:
    """
    Simple heuristic opponent:
    1. If can win in one move -> play that.
    2. If opponent (X) can win next -> block it.
    3. Else if center available -> take center.
    4. Else take a corner if available.
    5. Else random.
    """
    n = board.shape[0]
    # helper
    def win_move_for(player):
        for r in range(n):
            for c in range(n):
                if board[r,c] == 0:
                    b2 = board.copy()
                    b2[r,c] = player
                    # check win
                    if (np.all(b2[r,:] == player) or np.all(b2[:,c] == player) or
                        np.all(np.diag(b2) == player) or np.all(np.diag(np.fliplr(b2)) == player)):
                        return (r, c)
        return None

    # 1) can O win?
    mv = win_move_for(2)
    if mv is not None:
        return mv
    # 2) block X
    mv = win_move_for(1)
    if mv is not None:
        return mv
    # 3) take center
    center = (n//2, n//2)
    if board[center] == 0:
        return center
    # 4) corner
    corners = [(0,0), (0,n-1), (n-1,0), (n-1,n-1)]
    avail_corners = [c for c in corners if board[c] == 0]
    if avail_corners:
        return random.choice(avail_corners)
    # 5) fallback random
    empties = list(zip(*np.where(board == 0)))
    return tuple(map(int, random.choice(empties)))

# mapping name -> func
OPPONENT_POLICIES = {
    "random": opponent_policy_random,
    "rule": opponent_policy_rule,
}

# -------------------------
# 3) Worker: 单个环境的 Ray actor
# -------------------------
@ray.remote(num_cpus=0.1)
class TicTacToeWorker:
    """
    Ray actor that holds one TicTacToe instance and a fixed opponent policy.
    The opponent policy is chosen via env_kwargs['opponent_policy'] as string name or callable.
    """
    def __init__(self, env_kwargs: Dict[str, Any] = None):
        if env_kwargs is None:
            env_kwargs = {}
        board_size = env_kwargs.get("board_size", 3)
        self.env = TicTacToe(board_size=board_size)
        self.agent_starts = env_kwargs.get("agent_starts", True)
        if not self.agent_starts:
            print("agent second")
            self._opponent_play_first()
        # choose opponent policy
        opp = env_kwargs.get("opponent_policy", "rule")
        if opp == "mcts":
            print(f"MCTS simulations: {env_kwargs.get('mcts_sim_num', 100)}")
            # load OpenSpiel tic-tac-toe game
            self.osl_game = pyspiel.load_game("tic_tac_toe")
            evaluator = RandomRolloutEvaluator(1, np.random.RandomState())

            self.mcts_bot = MCTSBot(
                self.osl_game,
                uct_c=1.4,
                max_simulations=env_kwargs.get("mcts_sim_num", 100),
                evaluator=evaluator,
                random_state=np.random.RandomState(),
                solve=True,
                verbose=False
            )
            self.opponent_policy = "mcts"
        else:
            # 继续支持 rule / random / 其他 callable
            if callable(opp):
                self.opponent_policy = opp
            else:
                self.opponent_policy = OPPONENT_POLICIES.get(opp, opponent_policy_rule)
        # store copy for restart
        self.env_copy = self.env.copy()

    def _opponent_play_first(self):
        """Make the starting (opponent) play one move -- called when agent is configured as second."""
        n = self.env.board_size
        # if using MCTS, build state and call mcts; else use policy callable
        if self.opponent_policy == "mcts":
            state = self.osl_game.new_initial_state()
            # nothing in action_seq yet, so no apply_action
            osl_action = self.mcts_bot.step(state)
            opp_r = osl_action // n
            opp_c = osl_action % n
        else:
            opp_r, opp_c = self.opponent_policy(self.env.board.copy())
        # safety: fallback if invalid
        if not (0 <= opp_r < n and 0 <= opp_c < n) or self.env.board[opp_r, opp_c] != 0:
            empties = list(zip(*np.where(self.env.board == 0)))
            opp_r, opp_c = tuple(map(int, random.choice(empties)))
        # Place opponent (player 2) mark
        self.env.board[opp_r, opp_c] = 2
        self.env.action_seq.append((opp_r, opp_c))

    def step(self, action: Tuple[int,int]):
        """
        Execute agent (player 1) action, then if not terminal simulate opponent move.
        action: (row, col) 0-based indices.
        Returns: obs_str, reward_for_agent (float), done (bool), info (dict)
        info contains zero_sum mapping: info['zero_sum'] = {'agent': r_a, 'opponent': r_b}
        """
        # If game already done, return terminal observation (no further rewards)
        if self.env.done:
            if self.env.check_win(1):
                # Player (X) wins
                info = {"won": True, "draw": False, "is_action_valid": True}
            elif self.env.check_win(2):
                # Opponent (O) wins
                info = {"won": False, "draw": False, "is_action_valid": True}
            else:
                # Draw
                info = {"won": False, "draw": True, "is_action_valid": True}
            return self.env.render_board(), 0.0, True, info

        # Validate action is in-bounds and empty
        r, c = action
        r, c = r-1, c-1  # convert to 0-based
        n = self.env.board_size
        info = {"won": False, "draw": False, "is_action_valid": True}

        if not (0 <= r < n and 0 <= c < n):
            # illegal action
            info["is_action_valid"] = False
            info["zero_sum"] = {"agent": -1.0, "opponent": 1.0}
            return self.env.render_board(), -1.0, False, info
        if self.env.board[r, c] != 0:
            info["is_action_valid"] = False
            info["zero_sum"] = {"agent": -1.0, "opponent": 1.0}
            return self.env.render_board(), -1.0, False, info

        # Apply agent move (player 1 -> mark 1)
        self.env.board[r, c] = 1
        self.env.action_seq.append((r,c))

        # Check if player (X) wins after their move
        if self.env.check_win(1):
            self.env.done = True
            self.env.winner = 1
            info["won"] = True
            info["zero_sum"] = {"agent": 10.0, "opponent": -10.0}
            return self.env.render_board(), 10.0, True, info

        # Check if the game ends in a draw after the player's move
        if np.all(self.env.board != 0):  # all cells filled
            self.env.done = True
            self.env.winner = 0  # draw
            info["draw"] = True
            info["zero_sum"] = {"agent": 0.0, "opponent": 0.0}
            return self.env.render_board(), 0.0, True, info

        # Not terminal: opponent plays one move (fixed policy)
        if self.opponent_policy == "mcts":
            # Construct an OpenSpiel state to match current board
            state = self.osl_game.new_initial_state()

            # Apply moves from the current board into state
            for (r,c) in self.env.action_seq:
                action = r * self.env.board_size + c
                state.apply_action(action)

            # Now ask MCTS bot to pick a move for the opponent
            osl_action = self.mcts_bot.step(state)
            opp_r = osl_action // self.env.board_size
            opp_c = osl_action % self.env.board_size

        else:
            # previous policies: random / rule / custom callable
            opp_r, opp_c = self.opponent_policy(self.env.board.copy())

        # safety: policy should return valid empty, but check
        if not (0 <= opp_r < n and 0 <= opp_c < n) or self.env.board[opp_r, opp_c] != 0:
            print("Warning! random action!")
            empties = list(zip(*np.where(self.env.board == 0)))
            opp_r, opp_c = tuple(map(int, random.choice(empties)))

        self.env.board[opp_r, opp_c] = 2  # opponent marks O
        self.env.action_seq.append((opp_r, opp_c))

        # Check if the opponent (O) wins after their move
        if self.env.check_win(2):
            self.env.done = True
            self.env.winner = 2
            info["won"] = False
            info["draw"] = False
            info["zero_sum"] = {"agent": -10.0, "opponent": 10.0}
            return self.env.render_board(), -10.0, True, info

        # Check if the game ends in a draw after the opponent's move
        if np.all(self.env.board != 0):  # all cells filled
            self.env.done = True
            self.env.winner = 0  # draw
            info["draw"] = True
            info["zero_sum"] = {"agent": 0.0, "opponent": 0.0}
            return self.env.render_board(), 0.0, True, info

        # Otherwise game continues: no reward yet
        self.env.current_player = 1  # back to agent
        info["zero_sum"] = {"agent": 0.0, "opponent": 0.0}
        return self.env.render_board(), 0.0, False, info

    def reset(self, seed_for_reset: Optional[int] = None):
        obs, info = self.env.reset(seed_for_reset)
        self.env_copy = self.env.copy()
        return obs, info

    def restart(self):
        self.env = self.env_copy.copy()
        obs = self.env.render_board()
        info = {"won": False, "zero_sum": {"agent": 0.0, "opponent": 0.0}}
        return obs, info

    def render(self, mode_for_render='board'):
        if mode_for_render == 'board':
            return self.env.render_board()
        else:
            raise ValueError("Unsupported render mode")

# -------------------------
# 4) Multi-process wrapper (same interface as MineSweeperMultiProcessEnv)
# -------------------------
class TicTacToeMultiProcessEnv(gym.Env):
    """
    Ray-based wrapper for TicTacToe with fixed opponent.
    Each Ray actor holds an independent TicTacToe game with its own fixed opponent policy.
    """

    def __init__(self,
                 seed: int = 0,
                 env_num: int = 1,
                 group_n: int = 1,
                 is_train: bool = True,
                 env_kwargs: Dict[str, Any] = None):
        super().__init__()
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        self.is_train = is_train
        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        np.random.seed(seed)

        if env_kwargs is None:
            env_kwargs = {}

        # Create one worker per process
        agent_starts_list = self._build_agent_starts_list(env_kwargs)
        self.workers = []
        for i in range(self.num_processes):
            kw = dict(env_kwargs)
            kw["agent_starts"] = agent_starts_list[i]
            self.workers.append(TicTacToeWorker.remote(kw))

    def _build_agent_starts_list(self, cfg):
        play_mode = cfg.get("play_mode", "first")
        ratio = cfg.get("second_player_ratio", 0.5)

        n = self.num_processes

        if play_mode == "first":
            print("===agent first!")
            return [True] * n

        if play_mode == "second":
            print("===agent second!")
            return [False] * n

        if play_mode == "mixed":
            print("===mixed!")
            num_second = int(round(n * ratio))
            agent_starts = [False] * num_second + [True] * (n - num_second)
            random.shuffle(agent_starts)
            return agent_starts

        raise ValueError(f"Unknown play_mode: {play_mode}")

    def step(self, actions: List[Tuple[int,int]]):
        """
        actions: list of length num_processes, each is agent's action tuple (r,c) 0-based
        returns: obs_list, reward_array, done_array, info_list
        reward_array: numpy array of shape (num_processes,) giving reward for agent for that step (zero-sum info in info_list)
        """
        assert len(actions) == self.num_processes
        futures = [w.step.remote(a) for w, a in zip(self.workers, actions)]
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = zip(*results)
        return list(obs_list), np.array(reward_list), np.array(done_list), list(info_list)

    def reset(self):
        # seeds per env_num repeated by group_n
        if self.is_train:
            seeds = np.random.randint(0, 2**16-1, size=self.env_num)
        else:
            seeds = np.random.randint(2**16, 2**32-1, size=self.env_num)
        seeds = np.repeat(seeds, self.group_n).tolist()

        futures = [w.reset.remote(s) for w, s in zip(self.workers, seeds)]
        results = ray.get(futures)
        obs_list, info_list = zip(*results)
        return list(obs_list), list(info_list)

    def restart(self):
        futures = [w.restart.remote() for w in self.workers]
        results = ray.get(futures)
        obs_list, info_list = zip(*results)
        return list(obs_list), list(info_list)

    def render(self, mode='board', env_idx: Optional[int] = None):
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

# -------------------------
# 5) Builder convenience
# -------------------------
def build_tictactoe_fixed_opponent_envs(seed=0, env_num=1, group_n=1, is_train=True, env_kwargs=None):
    """
    env_kwargs supports:
      - board_size: int
      - opponent_policy: "rule" or "random" or a callable(board)->(r,c)
    """
    return TicTacToeMultiProcessEnv(seed=seed, env_num=env_num, group_n=group_n, is_train=is_train, env_kwargs=env_kwargs)
