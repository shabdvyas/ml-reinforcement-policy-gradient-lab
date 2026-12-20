"""
REINFORCE Policy Gradient Lab.

Implements the REINFORCE (Monte Carlo policy gradient) algorithm from
scratch with a softmax policy over a small chain environment. A learned
per-state value baseline reduces gradient variance: each action is
reinforced in proportion to (return - baseline) instead of raw return.
Stdlib only; the demo trains the agent and reports return improvement.
"""

import math
import random
from typing import Dict, List, Tuple

LEFT, RIGHT = 0, 1
ACTION_NAMES = ["LEFT", "RIGHT"]


class ChainEnv:
    """Chain of states 0..n-1. Start at 0, reach the last state to win.

    Moving right advances one step, moving left retreats (clamped at
    the start). Reaching the goal pays +1 and ends the episode; every
    step costs a small penalty so shorter paths return more.
    """

    def __init__(self, n_states: int = 6, step_penalty: float = 0.02,
                 goal_reward: float = 1.0, max_steps: int = 30) -> None:
        self.n_states = n_states
        self.step_penalty = step_penalty
        self.goal_reward = goal_reward
        self.max_steps = max_steps
        self.state = 0
        self.steps = 0

    def reset(self) -> int:
        self.state = 0
        self.steps = 0
        return self.state

    def step(self, action: int) -> Tuple[int, float, bool]:
        """Apply an action; return (next_state, reward, done)."""
        self.steps += 1
        if action == RIGHT:
            self.state = min(self.state + 1, self.n_states - 1)
        else:
            self.state = max(self.state - 1, 0)
        reward = -self.step_penalty
        done = False
        if self.state == self.n_states - 1:
            reward += self.goal_reward
            done = True
        elif self.steps >= self.max_steps:
            done = True
        return self.state, reward, done


def softmax(logits: List[float]) -> List[float]:
    """Numerically stable softmax over a short list of logits."""
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


class SoftmaxPolicy:
    """Tabular softmax policy: one logit per (state, action) pair.

    This is a linear policy on one-hot state features, so the gradient
    of log pi(a|s) is (1 - pi(a|s)) for the taken action and -pi(a'|s)
    for every other action.
    """

    def __init__(self, n_states: int, n_actions: int = 2) -> None:
        self.logits = [[0.0] * n_actions for _ in range(n_states)]
        self.n_actions = n_actions

    def probabilities(self, state: int) -> List[float]:
        return softmax(self.logits[state])

    def sample(self, state: int, rng: random.Random) -> int:
        probs = self.probabilities(state)
        draw = rng.random()
        cumulative = 0.0
        for action, prob in enumerate(probs):
            cumulative += prob
            if draw < cumulative:
                return action
        return self.n_actions - 1

    def greedy(self, state: int) -> int:
        probs = self.probabilities(state)
        return max(range(self.n_actions), key=lambda a: probs[a])

    def reinforce(self, state: int, action: int, advantage: float,
                  lr: float) -> None:
        """Gradient-ascent step: theta += lr * advantage * grad log pi."""
        probs = self.probabilities(state)
        for a in range(self.n_actions):
            grad = (1.0 - probs[a]) if a == action else -probs[a]
            self.logits[state][a] += lr * advantage * grad


class ValueBaseline:
    """Per-state running estimate of expected return, used as baseline."""

    def __init__(self, n_states: int) -> None:
        self.values = [0.0] * n_states
        self.counts = [0] * n_states

    def update(self, state: int, target: float, lr: float) -> float:
        """Move V(state) toward the observed return; return old value."""
        old = self.values[state]
        self.counts[state] += 1
        self.values[state] += lr * (target - old)
        return old


def discounted_returns(rewards: List[float], gamma: float) -> List[float]:
    """Compute G_t = r_t + gamma * G_{t+1} for every timestep."""
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def run_episode(env: ChainEnv, policy: SoftmaxPolicy,
                rng: random.Random) -> Tuple[List[int], List[int],
                                               List[float]]:
    """Roll out one episode under the current stochastic policy."""
    states, actions, rewards = [], [], []
    state = env.reset()
    done = False
    while not done:
        action = policy.sample(state, rng)
        next_state, reward, done = env.step(action)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        state = next_state
    return states, actions, rewards


def evaluate_greedy(env: ChainEnv, policy: SoftmaxPolicy) -> Tuple[float, int]:
    """Follow the greedy action from the start; return (return, steps)."""
    state = env.reset()
    total, done = 0.0, False
    while not done:
        state, reward, done = env.step(policy.greedy(state))
        total += reward
    return total, env.steps


def train(episodes: int = 3000, gamma: float = 0.99, policy_lr: float = 0.08,
          baseline_lr: float = 0.05, seed: int = 42) -> Dict[str, object]:
    """Train with REINFORCE + baseline and collect learning statistics."""
    rng = random.Random(seed)
    env = ChainEnv()
    policy = SoftmaxPolicy(env.n_states)
    baseline = ValueBaseline(env.n_states)
    episode_returns: List[float] = []
    successes = 0
    for _ in range(episodes):
        states, actions, rewards = run_episode(env, policy, rng)
        returns = discounted_returns(rewards, gamma)
        for state, action, g_t in zip(states, actions, returns):
            old_value = baseline.update(state, g_t, baseline_lr)
            advantage = g_t - old_value
            policy.reinforce(state, action, advantage, policy_lr)
        episode_returns.append(sum(rewards))
        successes += int(rewards[-1] > 0.5)
    return {"env": env, "policy": policy, "baseline": baseline,
            "returns": episode_returns, "successes": successes}


def window_mean(values: List[float], start: int, stop: int) -> float:
    window = values[start:stop]
    return sum(window) / max(len(window), 1)


def main() -> None:
    """Demo: train REINFORCE on the chain and show the improvement."""
    episodes = 3000
    result = train(episodes=episodes)
    env: ChainEnv = result["env"]  # type: ignore[assignment]
    policy: SoftmaxPolicy = result["policy"]  # type: ignore[assignment]
    baseline: ValueBaseline = result["baseline"]  # type: ignore[assignment]
    returns: List[float] = result["returns"]  # type: ignore[assignment]

    print("REINFORCE Policy Gradient Lab")
    print(f"Chain states: {env.n_states} (start 0, goal {env.n_states - 1})"
          f" | episodes: {episodes} | gamma: 0.99")
    print()
    print("Average episode return by training window:")
    for start in range(0, episodes, 500):
        stop = min(start + 500, episodes)
        print(f"  episodes {start + 1:>4}-{stop:<4}: "
              f"{window_mean(returns, start, stop):+.3f}")
    print(f"Goal reached in {result['successes']}/{episodes} episodes "
          f"({result['successes'] / episodes:.1%}) overall")
    print(f"First-200 avg return: {window_mean(returns, 0, 200):+.3f} | "
          f"last-200 avg return: {window_mean(returns, -200, episodes):+.3f}")
    print()
    print("Learned policy P(RIGHT | state) and value baseline V(state):")
    for state in range(env.n_states - 1):
        probs = policy.probabilities(state)
        print(f"  state {state}: P(LEFT)={probs[LEFT]:.3f} "
              f"P(RIGHT)={probs[RIGHT]:.3f}  V={baseline.values[state]:+.3f}"
              f"  greedy={ACTION_NAMES[policy.greedy(state)]}")
    greedy_return, greedy_steps = evaluate_greedy(env, policy)
    print()
    print(f"Greedy rollout from start: return {greedy_return:+.3f} "
          f"in {greedy_steps} steps (optimal: +0.900 in 5 steps)")
    print("Takeaway: actions whose return beat the state baseline get "
          "their probability raised, so the agent discovers that always "
          "moving RIGHT is optimal without any value-function planning.")


if __name__ == "__main__":
    main()
