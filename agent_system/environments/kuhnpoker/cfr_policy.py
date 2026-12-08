import numpy as np
import pyspiel
from open_spiel.python.algorithms import cfr

class KuhnOpponent:
    def __init__(self, policy_type, game):
        self.policy_type = policy_type
        self.game = game
        if policy_type == "cfr":
            solver = cfr.CFRSolver(game)
            for _ in range(1000):
                solver.evaluate_and_update_policy()
            self.cfr_policy = solver.average_policy()

    def get_action(self, state, card):
        if self.policy_type == "cfr":
            state_policy = self.cfr_policy.action_probabilities(state)
            # 返回概率最大的动作 (0: Pass, 1: Bet)
            return max(state_policy, key=state_policy.get)
        # ... 其他逻辑保持不变 ...
        return 0

def collect_cfr_strategies():
    game = pyspiel.load_game("kuhn_poker")
    opponent = KuhnOpponent("cfr", game)
    card_names = {0: "Jack", 1: "Queen", 2: "King"}
    action_names = {0: "Pass", 1: "Bet"}

    strategies = []

    # 遍历 3 张可能的私有牌
    for card in [0, 1, 2]:
        # 情况 1: CFR 是先手 (P0)
        state = game.new_initial_state()
        state.apply_action(card) # 给 P0 发牌
        state.apply_action((card + 1) % 3) # 给 P1 随便发张不同的牌

        act = opponent.get_action(state, card)
        strategies.append(f"CFR as P0 | Card: {card_names[card]:<5} | Action: {action_names[act]}")

        # 情况 2: CFR 是后手 (P1)
        # 对手 (P0) 有两种可能的动作：Pass (0) 或 Bet (1)
        for p0_act in [0, 1]:
            state = game.new_initial_state()
            state.apply_action((card + 1) % 3) # 给 P0 发牌
            state.apply_action(card)           # 给 P1 (CFR) 发牌
            state.apply_action(p0_act)         # P0 行动

            if not state.is_terminal():
                act = opponent.get_action(state, card)
                history = f"P0 {action_names[p0_act]}"
                strategies.append(f"CFR as P1 | Card: {card_names[card]:<5} | After: {history:<7} | Action: {action_names[act]}")

    return strategies

if __name__ == "__main__":
    # 1. 打印 CFR 的具体策略逻辑
    print("="*60)
    print("CFR DETERMINISTIC STRATEGY (Max Probability)")
    print("="*60)
    cfr_logic = collect_cfr_strategies()
    for line in cfr_logic:
        print(line)
