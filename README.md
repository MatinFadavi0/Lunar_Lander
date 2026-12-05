# Lunar Lander — DQN from scratch

A Deep Q-Network agent for Gymnasium's `LunarLander-v2`, implemented with **NumPy only**: no PyTorch, TensorFlow or RL libraries. The network, backpropagation, Adam optimizer, replay buffer, ε-greedy exploration and target network are all hand-written.

![Training curve](assets/training_curve.png)

The trained agent averages **~277** reward and landed in 100 of 100 test episodes; a random agent averages about −186.

## Files

| File | Description |
| --- | --- |
| `game.py` | Wrapper around Gymnasium `LunarLander-v2` |
| `model.py` | Q-network (`PolicyNet`, `TargetNet`) |
| `agent.py` | Replay buffer, Adam optimizer, DQN agent |
| `train.py` | Training loop; saves `weights.pth` |
| `test.py` | Loads `weights.pth` and renders the agent |
| `weights.pth` | Pretrained weights |

## Usage

```bash
pip install -r requirements.txt
python test.py                              # watch the pretrained agent
python test.py --episodes 100 --no-render   # evaluate without rendering
python train.py                             # retrain (~5 min on CPU)
```
