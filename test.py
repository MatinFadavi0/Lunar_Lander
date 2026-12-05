"""Run the trained agent with rendering."""

import argparse

import numpy as np

from agent import DQNAgent
from game import LunarLanderEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights.pth")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    env = LunarLanderEnv(render_mode=None if args.no_render else "human")
    agent = DQNAgent()
    agent.load(args.weights)

    returns = []
    for episode in range(1, args.episodes + 1):
        state = env.reset(seed=args.seed if episode == 1 else None)
        total, done, steps = 0.0, False, 0
        while not done:
            action = agent.act(state, greedy=True)
            state, reward, done = env.step(action)
            total += reward
            steps += 1
        returns.append(total)
        outcome = "landed" if reward > 50 else "crashed" if reward < -50 else "time limit"
        print(f"Episode {episode:3d}: reward {total:8.2f}  ({outcome}, {steps} steps)")

    env.close()
    print(f"Average reward over {args.episodes} episodes: {np.mean(returns):.2f} +- {np.std(returns):.2f}")


if __name__ == "__main__":
    main()
