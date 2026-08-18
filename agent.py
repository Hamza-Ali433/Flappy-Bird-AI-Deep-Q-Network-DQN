import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools  # Restored for infinite episodes
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import random

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Agent:

    def __init__(self, param_set):
        self.param_set = param_set

        # Read parameters from file first before using them
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def run(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)
        num_state = env.observation_space.shape[0]
        num_action = env.action_space.n
        
        policy_dqn = DQN(num_state, num_action).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            target_dqn = DQN(num_state, num_action).to(device)

            # copy the wt & bias vals from policy => target
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            best_reward = float("-inf")
        else:
            # best policy load
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()

        # RESTORED: Bounded loop replaced back with the infinite episode counter
        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)
            episode_rewards = 0
            done = False
            
            # Safe inner loop condition using unified 'done' flag
            while not done and episode_rewards < self.reward_threshold:

                if is_training and random.random() < epsilon:
                    action_val = env.action_space.sample()
                else:
                    with torch.no_grad():
                        action_val = policy_dqn(state.unsqueeze(dim=0)).argmax(dim=1).item()
                
                action = torch.tensor(action_val, dtype=torch.long, device=device)

                # Capture both flags to prevent an infinite loop inside a single broken episode
                next_state, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                episode_rewards += reward

                # create tensors
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)

                if is_training:
                    memory.append((state, action, next_state, reward, done))
                    steps += 1

                    # Optimize model if enough memory experiences
                    if len(memory) > self.mini_batch_size:
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)

                        # sync the network
                        if steps >= self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            steps = 0

                state = next_state

            # Post-episode metrics and logging
            print(f"episode => {episode}, reward => {episode_rewards:.2f} & epsilon={epsilon if is_training else 0:.4f}")

            if is_training:
                # epsilon decay per episode
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                
                if episode_rewards > best_reward:
                    log_msg = f"best reward = {episode_rewards:.2f} for episode={episode}"
                    print(log_msg)
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_rewards

        env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calculate target Q-values - if terminations=True => zero
        with torch.no_grad():
            target_q = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        # calculate y_pred i.e. Q-value from current policy
        current_q = policy_dqn(states).gather(
            dim=1,
            index=actions.unsqueeze(dim=1)
        ).squeeze()

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='Name of hyperparameter set in yaml file')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)