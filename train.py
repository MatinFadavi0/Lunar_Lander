"""Train the DQN agent and save the best weights to weights.pth."""

import csv
import time

import numpy as np

from agent import DQNAgent
from game import LunarLanderEnv

# hyperparameters
SEED = 42
NUM_EPISODES = 1500
MAX_STEPS_PER_EPISODE = 1000
LEARNING_RATE = 5e-4
GAMMA = 0.99
BUFFER_SIZE = 100_000
BATCH_SIZE = 64
HIDDEN_SIZES = (128, 128)
EPSILON_START, EPSILON_MIN, EPSILON_DECAY = 1.0, 0.01, 0.995
LEARN_EVERY = 4
WARMUP_STEPS = 1_000
TARGET_UPDATE_EVERY = 1_000
EVAL_EVERY = 25
EVAL_EPISODES = 20
MOVING_AVG_WINDOW = 100

WEIGHTS_PATH = "weights.pth"
LOG_PATH = "training_log.csv"
PLOT_PATH = "assets/training_curve.png"


def evaluate(agent, env, episodes, seed):
    """Mean return of the greedy policy."""
    returns = []
    for k in range(episodes):
        state = env.reset(seed=seed + k)
        total, done = 0.0, False
        while not done:
            state, reward, done = env.step(agent.act(state, greedy=True))
            total += reward
        returns.append(total)
    return float(np.mean(returns))


def moving_average(values, window):
    return np.array([np.mean(values[max(0, i - window + 1):i + 1]) for i in range(len(values))])


def plot_training(rewards, eval_points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = np.arange(1, len(rewards) + 1)
    fig, (ax_raw, ax_avg) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax_raw.plot(episodes, rewards, color="#6b8fc7", linewidth=0.8)
    ax_raw.set_ylabel("Total reward")
    ax_raw.set_title("Reward per training episode")

    ax_avg.plot(episodes, moving_average(rewards, MOVING_AVG_WINDOW), color="#1f4e9c", linewidth=2,
                label=f"Moving average ({MOVING_AVG_WINDOW} episodes)")
    if eval_points:
        ex, ey = zip(*eval_points)
        ax_avg.plot(ex, ey, "o-", color="#d9822b", markersize=3, linewidth=1,
                    label=f"Greedy evaluation ({EVAL_EPISODES} episodes)")
    ax_avg.set_xlabel("Episode")
    ax_avg.set_ylabel("Average reward")
    ax_avg.set_title("Moving average and greedy evaluation")
    ax_avg.legend(loc="lower right")

    for ax in (ax_raw, ax_avg):
        ax.axhline(200, color="gray", linestyle="--", linewidth=1)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train():
    np.random.seed(SEED)
    env = LunarLanderEnv()
    eval_env = LunarLanderEnv()
    agent = DQNAgent(hidden_sizes=HIDDEN_SIZES, lr=LEARNING_RATE, gamma=GAMMA,
                     buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
                     epsilon_start=EPSILON_START, epsilon_min=EPSILON_MIN,
                     epsilon_decay=EPSILON_DECAY, seed=SEED)

    rewards, eval_points, log_rows = [], [], []
    best_eval = -np.inf
    total_steps = 0
    start = time.time()

    for episode in range(1, NUM_EPISODES + 1):
        state = env.reset(seed=SEED if episode == 1 else None)
        episode_reward, losses = 0.0, []

        for _ in range(MAX_STEPS_PER_EPISODE):
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            total_steps += 1

            if total_steps > WARMUP_STEPS and total_steps % LEARN_EVERY == 0:
                losses.append(agent.learn())
            if total_steps % TARGET_UPDATE_EVERY == 0:
                agent.update_target()  # copy policy -> target
            if done:
                break

        agent.decay_epsilon()
        rewards.append(episode_reward)
        avg = float(np.mean(rewards[-MOVING_AVG_WINDOW:]))
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        log_rows.append([episode, episode_reward, avg, agent.epsilon, mean_loss, total_steps])

        if episode % EVAL_EVERY == 0:
            score = evaluate(agent, eval_env, EVAL_EPISODES, seed=10_000)
            eval_points.append((episode, score))
            if score > best_eval:
                best_eval = score
                agent.save(WEIGHTS_PATH)
            print(f"Episode {episode:5d} | reward {episode_reward:8.1f} | avg{MOVING_AVG_WINDOW} {avg:7.1f} "
                  f"| eval {score:7.1f} (best {best_eval:6.1f}) | eps {agent.epsilon:.3f} "
                  f"| loss {mean_loss:.3f} | steps {total_steps} | {time.time() - start:.0f}s", flush=True)

    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", f"moving_avg_{MOVING_AVG_WINDOW}", "epsilon", "loss", "total_steps"])
        writer.writerows(log_rows)
    with open("eval_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "greedy_eval_reward"])
        writer.writerows(eval_points)
    plot_training(rewards, eval_points, PLOT_PATH)
    print(f"Done. Best greedy evaluation {best_eval:.1f}; weights saved to {WEIGHTS_PATH}")


if __name__ == "__main__":
    train()
