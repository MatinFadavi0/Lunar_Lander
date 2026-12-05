"""Q-network (MLP) in NumPy."""

import numpy as np


class QNetwork:
    """MLP: state -> Q-value per action."""

    def __init__(self, state_size=8, action_size=4, hidden_sizes=(128, 128), seed=None):
        rng = np.random.default_rng(seed)
        self.layer_sizes = [state_size, *hidden_sizes, action_size]
        self.params = {}
        for i, (fan_in, fan_out) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:])):
            # He init
            self.params[f"W{i}"] = rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
            self.params[f"b{i}"] = np.zeros(fan_out)

    @property
    def num_layers(self):
        return len(self.layer_sizes) - 1

    def forward(self, x, keep_cache=False):
        x = np.atleast_2d(x)
        cache = {"a0": x}
        for i in range(self.num_layers):
            z = x @ self.params[f"W{i}"] + self.params[f"b{i}"]
            cache[f"z{i}"] = z
            if i < self.num_layers - 1:
                x = np.maximum(z, 0.0)  # ReLU
                cache[f"a{i + 1}"] = x
            else:
                x = z
        return (x, cache) if keep_cache else x

    __call__ = forward

    def get_weights(self):
        return {name: value.copy() for name, value in self.params.items()}

    def set_weights(self, weights):
        for name in self.params:
            self.params[name] = np.array(weights[name], dtype=np.float64)

    def save(self, path):
        # file handle stops numpy adding .npz
        with open(path, "wb") as f:
            np.savez(f, **self.params)

    def load(self, path):
        with open(path, "rb") as f:
            self.set_weights(np.load(f))


class PolicyNet(QNetwork):
    """Trained network."""


class TargetNet(QNetwork):
    """Frozen copy used for TD targets."""

    def sync_with(self, policy_net):
        self.set_weights(policy_net.get_weights())
