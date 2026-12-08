# tictactoe_fixed_opponent.py
import ray
import gym
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import copy
import random

# -------------------------
# Modified TicTacToe for Self-Play
# -------------------------
class TicTacToe:
    """
    Multi-Agent Tic-Tac-Toe core game for self-play.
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
        self.current_player = 1  # Start with Player 1 (agent)
        self.done = False
        self.winner: Optional[int] = None
        return self.render_board(), {"won": False, "player_id": self.current_player}

    def copy(self):
        new = TicTacToe(self.board_size)
        new.board = self.board.copy()
        new.current_player = self.current_player
        new.done = self.done
        new.winner = self.winner
        return new

    def legal_actions(self) -> List[Tuple[int, int]]:
        coords = list(zip(*np.where(self.board == 0)))
        return [(int(r), int(c)) for (r, c) in coords]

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
# Modified TicTacToeWorker for Self-Play
# -------------------------

@ray.remote(num_cpus=0.1)
class TicTacToeWorker:
    """
    Ray actor that holds one TicTacToe instance and handles self-play.
    The opponent is now the same as the agent (self-play).
    """
    def __init__(self, env_kwargs: Dict[str, Any] = None):
        if env_kwargs is None:
            env_kwargs = {}
        board_size = env_kwargs.get("board_size", 3)
        self.env = TicTacToe(board_size=board_size)
        # store copy for restart
        self.env_copy = self.env.copy()

    def step(self, action: Tuple[int, int]):
        """
        Execute player (agent or opponent) action, then if not terminal simulate the other player's move.
        action: (row, col) 0-based indices.
        Returns: obs_str, reward_for_agent (float), done (bool), info (dict)
        info contains zero_sum mapping: info['zero_sum'] = {'agent': r_a, 'opponent': r_b}
        """
        # If game already done, return terminal observation (no further rewards)
        if self.env.done:
            # Check the winner based on player_id
            if self.env.check_win(self.env.current_player):
                info = {"won": True, "draw": False, "is_action_valid": False, "player_id": self.env.current_player}
                reward = 10.0
            elif np.all(self.env.board != 0):  # all cells filled
                # It's a draw
                info = {"won": False, "draw": True, "is_action_valid": False, "player_id": self.env.current_player}
                reward = 0.0  # No reward for draw
            else:
                info = {"won": False, "draw": False, "is_action_valid": False, "player_id": self.env.current_player}
                reward = -10.0
            self.env.current_player = 2 if self.env.current_player == 1 else 1
            # print(f"env already done, board: \n{self.env.render_board()}, current player: {self.env.current_player}, info: {info}")
            return self.env.render_board(), reward, True, info

        # Validate action is in-bounds and empty
        r, c = action
        r, c = r-1, c-1  # convert to 0-based
        n = self.env.board_size
        info = {"won": False, "draw": False, "is_action_valid": True, "player_id": self.env.current_player}

        if not (0 <= r < n and 0 <= c < n):
            # illegal action
            info["is_action_valid"] = False
            reward = 0.0  # Invalid move
            self.env.current_player = 2 if self.env.current_player == 1 else 1
            return self.env.render_board(), reward, False, info

        if self.env.board[r, c] != 0:
            info["is_action_valid"] = False
            reward = 0.0  # Invalid move
            self.env.current_player = 2 if self.env.current_player == 1 else 1
            return self.env.render_board(), reward, False, info

        # Apply current player's move
        self.env.board[r, c] = self.env.current_player

        # Check if the current player wins after their move
        if self.env.check_win(self.env.current_player):
            self.env.done = True
            self.env.winner = self.env.current_player
            info["won"] = True
            reward = 10.0
            # print(f"current player: {self.env.current_player}, board: \n{self.env.render_board()}, info: {info}")
            self.env.current_player = 2 if self.env.current_player == 1 else 1
            return self.env.render_board(), reward, True, info

        # Check if the game ends in a draw after the player's move
        if np.all(self.env.board != 0):  # all cells filled
            self.env.done = True
            self.env.winner = 0  # draw
            info["draw"] = True
            reward = 0.0  # Draw, no reward
            # print(f"current player: {self.env.current_player}, board: \n{self.env.render_board()}, info: {info}")
            self.env.current_player = 2 if self.env.current_player == 1 else 1
            return self.env.render_board(), reward, True, info

        # print(f"current player: {self.env.current_player}, board: \n{self.env.render_board()}, info: {info}")
        # Switch to the next player (self-play, so alternate between 1 and 2)
        self.env.current_player = 2 if self.env.current_player == 1 else 1
        reward = 0.0  # No reward yet for current player, just continue
        # print(f"switch to next player, next player: {self.env.current_player}, board: \n{self.env.render_board()}, info: {info}")

        return self.env.render_board(), reward, False, info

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
        self.workers = [TicTacToeWorker.remote(env_kwargs) for _ in range(self.num_processes)]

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
def build_tictactoe_envs(seed=0, env_num=1, group_n=1, is_train=True, env_kwargs=None):
    """
    env_kwargs supports:
      - board_size: int
      - opponent_policy: "rule" or "random" or a callable(board)->(r,c)
    """
    return TicTacToeMultiProcessEnv(seed=seed, env_num=env_num, group_n=group_n, is_train=is_train, env_kwargs=env_kwargs)
