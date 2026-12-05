"""DQN agent: replay buffer, epsilon-greedy policy and backpropagation."""

import numpy as np

from model import PolicyNet, TargetNet


class ReplayBuffer:
    """Circular experience replay buffer."""

    def __init__(self, capacity, state_size, seed=None):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.index = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def push(self, state, action, reward, next_state, done):
        i = self.index
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i] = next_state, done
        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.dones[idx])

    def __len__(self):
        return self.size


class AdamOptimizer:
    """Adam optimizer."""

    def __init__(self, params, lr=5e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class DQNAgent:
    def __init__(self, state_size=8, action_size=4, hidden_sizes=(128, 128),
                 lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
                 epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.995,
                 huber_delta=1.0, grad_clip=10.0, double_dqn=True, seed=None):
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.huber_delta = huber_delta
        self.grad_clip = grad_clip
        self.double_dqn = double_dqn
        self.rng = np.random.default_rng(seed)

        self.policy_net = PolicyNet(state_size, action_size, hidden_sizes, seed=seed)
        self.target_net = TargetNet(state_size, action_size, hidden_sizes)
        self.target_net.sync_with(self.policy_net)
        self.optimizer = AdamOptimizer(self.policy_net.params, lr=lr)
        self.memory = ReplayBuffer(buffer_size, state_size, seed=seed)

    def act(self, state, greedy=False):
        """Epsilon-greedy action."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_size))
        return int(np.argmax(self.policy_net(state)[0]))

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def update_target(self):
        self.target_net.sync_with(self.policy_net)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        next_q_target = self.target_net(next_states)
        # Double DQN: policy net picks a', target net evaluates it
        if self.double_dqn:
            best_next = np.argmax(self.policy_net(next_states), axis=1)
        else:
            best_next = np.argmax(next_q_target, axis=1)
        next_q = next_q_target[np.arange(self.batch_size), best_next]
        targets = rewards + self.gamma * next_q * (1.0 - dones)

        return self.backpropagate(states, actions, targets)

    def backpropagate(self, states, actions, targets):
        """Huber loss + manual backprop + Adam step."""
        net = self.policy_net
        q_values, cache = net.forward(states, keep_cache=True)
        batch = np.arange(len(actions))
        td_error = q_values[batch, actions] - targets

        abs_err = np.abs(td_error)
        quadratic = np.minimum(abs_err, self.huber_delta)
        loss = np.mean(0.5 * quadratic ** 2 + self.huber_delta * (abs_err - quadratic))

        # gradient only flows through the taken action
        grad_q = np.zeros_like(q_values)
        grad_q[batch, actions] = np.clip(td_error, -self.huber_delta, self.huber_delta) / len(actions)

        grads = {}
        delta = grad_q
        # backprop through dense + ReLU layers
        for i in reversed(range(net.num_layers)):
            a_prev = cache[f"a{i}"]
            grads[f"W{i}"] = a_prev.T @ delta
            grads[f"b{i}"] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ net.params[f"W{i}"].T) * (cache[f"z{i - 1}"] > 0)

        norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        if norm > self.grad_clip:
            grads = {k: g * (self.grad_clip / norm) for k, g in grads.items()}

        self.optimizer.step(net.params, grads)
        return float(loss)

    def save(self, path):
        self.policy_net.save(path)

    def load(self, path):
        self.policy_net.load(path)
        self.target_net.sync_with(self.policy_net)
