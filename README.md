# Flappy Bird AI — Deep Q-Network (DQN)

An implementation of a **Deep Q-Network (DQN)** agent that learns to play Flappy Bird using Reinforcement Learning and PyTorch.

The agent learns through trial and error using an **epsilon-greedy exploration strategy**, **experience replay**, and a separate **target network**.

## Demo

The goal of the project is to train an AI agent that learns when to flap and when not to flap in order to avoid the pipes and achieve a high reward.

The environment is provided by `flappy_bird_gymnasium` through the Gymnasium interface.

## How It Works

The project uses Deep Q-Learning.

At each step, the agent:

1. Observes the current game state.
2. Chooses an action:

   * `0` — Do not flap
   * `1` — Flap
3. Receives a reward from the environment.
4. Stores the experience in replay memory.
5. Samples previous experiences to train the neural network.
6. Periodically synchronizes the target network with the policy network.

The agent uses an epsilon-greedy strategy during training. Initially it explores the environment randomly, and gradually becomes more dependent on the neural network's predictions.

## Neural Network

The DQN is a fully connected neural network implemented in PyTorch.

Architecture:

```text
Input: Environment state
        │
        ▼
Linear(num_states → 128)
        │
      ReLU
        │
        ▼
Linear(128 → 128)
        │
      ReLU
        │
        ▼
Linear(128 → num_actions)
```

The network contains two hidden layers with 128 neurons each. The final layer produces a Q-value for each possible action.

## Experience Replay

The agent uses a replay buffer implemented with Python's `deque`.

Experiences are stored as:

```text
(state, action, next_state, reward, done)
```

During training, random mini-batches are sampled from the replay memory. This helps reduce the correlation between consecutive experiences and makes DQN training more stable.

## Target Network

The project maintains two DQN networks:

* **Policy network** — updated during training
* **Target network** — used to calculate target Q-values

The target network is periodically synchronized with the policy network. In the current configuration, synchronization occurs every 1500 steps.

## Hyperparameters

The training parameters are stored separately in `parameters.yaml`, making it easy to experiment with different configurations.

Current configuration:

| Parameter                 |           Value |
| ------------------------- | --------------: |
| Environment               | `FlappyBird-v0` |
| Initial epsilon           |           `1.0` |
| Minimum epsilon           |          `0.05` |
| Epsilon decay             |          `0.99` |
| Replay memory size        |       `100,000` |
| Mini-batch size           |            `32` |
| Learning rate (`alpha`)   |        `0.0003` |
| Discount factor (`gamma`) |          `0.99` |
| Target network sync rate  |          `1500` |
| Reward threshold          |          `1000` |

These values are defined in `parameters.yaml`.

## Project Structure

```text
.
├── agent.py
├── dqn.py
├── experience_replay.py
├── flappy_bird.py
├── parameters.yaml
├── runs/
└── README.md
```

### `agent.py`

Contains the main RL agent and training/testing loop.

The agent loads hyperparameters from `parameters.yaml`, creates the environment and DQN networks, performs training, logs the best reward, and saves the best model.

### `dqn.py`

Defines the neural network used by the agent.

### `experience_replay.py`

Implements the replay memory used to store and randomly sample past experiences.

### `flappy_bird.py`

Contains a simple manually controlled Flappy Bird environment. Press **Space** to flap.

### `parameters.yaml`

Contains the hyperparameters used by the training configuration.

### `runs/`

Training creates model checkpoints and log files in this directory.

The best model is saved as a PyTorch `.pt` file, while the best reward is written to a log file.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/flappy-bird-dqn.git
cd flappy-bird-dqn
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

Install the required Python packages:

```bash
pip install torch gymnasium pygame pyyaml flappy-bird-gymnasium
```

> The exact package versions should ideally be pinned in a `requirements.txt` file.

## Training

Training is controlled through the command line.

For the configuration in `parameters.yaml`, run:

```bash
python agent.py flappybirdv0 --train
```

The agent will continuously train and print information such as:

```text
episode => ..., reward => ..., epsilon=...
```

When a new best reward is achieved, the model is saved to the `runs/` directory.

## Playing With the Trained Model

After training has produced a saved model, run:

```bash
python agent.py flappybirdv0
```

The saved policy network is loaded and the environment is rendered so that the trained agent can play the game.

## Training Algorithm

The DQN target is calculated using:

```text
target Q =
reward + (1 - done) × gamma × max Q_target(next_state)
```

The policy network's Q-value for the selected action is then compared against this target using Mean Squared Error loss.

The optimizer used in the project is Adam.

## Hardware

The code automatically uses CUDA when a compatible GPU is available:

```text
CUDA GPU → GPU training
Otherwise → CPU training
```

This is handled automatically through PyTorch's device selection.

## Results

Training performance can vary depending on the environment, hardware, random seed, and hyperparameters.

Recommended metrics to record when publishing results:

* Best reward
* Average reward
* Number of training episodes
* Training time
* Final epsilon
* Number of successful pipe passages

If you have a training reward graph, add it here:

```text
[Insert training reward graph]
```


