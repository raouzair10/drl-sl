import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
from collections import deque
import random


class PolicyNetwork(nn.Module):
    
    def __init__(self, input_shape, num_actions):
        super(PolicyNetwork, self).__init__()
        
        if len(input_shape) == 4 and input_shape[3] == 1:
            self.input_frames = input_shape[0]
            self.input_channels = input_shape[0]
            self.input_height = input_shape[1]
            self.input_width = input_shape[2]
        else:
            raise ValueError(f"Expected frame-stacked input shape (F, H, W, 1), got {input_shape}")
        
        self.conv1 = nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        def conv2d_size_out(size, kernel_size, stride):
            return (size - (kernel_size - 1) - 1) // stride + 1
        
        convw = conv2d_size_out(conv2d_size_out(conv2d_size_out(self.input_width, 8, 4), 4, 2), 3, 1)
        convh = conv2d_size_out(conv2d_size_out(conv2d_size_out(self.input_height, 8, 4), 4, 2), 3, 1)
        linear_input_size = convw * convh * 64
        
        self.fc1 = nn.Linear(linear_input_size, 512)
        self.dropout = nn.Dropout(0.2)
        self.policy_head = nn.Linear(512, num_actions)
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            torch.nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        
    def forward(self, x):
        if x.dim() == 5 and x.shape[4] == 1:
            x = x.squeeze(-1)
        
        # forward pass
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        logits = self.policy_head(x)
        
        return F.softmax(logits, dim=-1)


class PolicyGradientAgent:
    
    def __init__(self, state_shape, num_actions, learning_rate=3e-4, gamma=0.99, 
                 entropy_coef=0.1, device='auto', max_grad_norm=0.5):
        self.state_shape = state_shape
        self.num_actions = num_actions
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        print(f"Using device: {self.device}")
        
        self.policy = PolicyNetwork(state_shape, num_actions).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate, eps=1e-5)
        
        self.episode_rewards = []
        self.episode_log_probs = []
        self.episode_entropies = []
        
        self.frame_buffer = deque(maxlen=state_shape[0])
        
        self.training_step = 0
        
    def reset_frame_buffer(self):
        self.frame_buffer.clear()
    
    # duplicate frames if stacked buffer isn't full
    def add_frame_to_buffer(self, frame):
        self.frame_buffer.append(frame)
        
        while len(self.frame_buffer) < self.frame_buffer.maxlen:
            self.frame_buffer.appendleft(frame)
        
        stacked_frames = np.array(list(self.frame_buffer))
        return stacked_frames
    
    def select_action(self, state, deterministic=False, epsilon=0.2):
        stacked_state = self.add_frame_to_buffer(state)
        state_tensor = torch.FloatTensor(stacked_state).unsqueeze(0).to(self.device)
        
        # forward through policy network
        action_probs = self.policy(state_tensor)
        dist = Categorical(action_probs)
        
        if deterministic:
            action = torch.argmax(action_probs, dim=-1)
        else:
            # epsilon-greedy exploration
            if random.random() < epsilon:
                action = torch.randint(0, self.num_actions, (1,))
            else:
                action = dist.sample()
        
        return action.item(), dist.log_prob(action), dist.entropy()
    
    def store_transition(self, log_prob, entropy, reward):
        self.episode_log_probs.append(log_prob)
        self.episode_entropies.append(entropy)
        self.episode_rewards.append(reward)
    
    def update_policy(self):
        if len(self.episode_rewards) == 0:
            return None
        
        log_probs = torch.stack(self.episode_log_probs).to(self.device)
        entropies = torch.stack(self.episode_entropies).to(self.device)
        rewards = torch.FloatTensor(self.episode_rewards).to(self.device)
        
        returns = self._compute_returns(rewards)
        
        # normalization
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        policy_loss = -(log_probs * returns).mean()
        entropy_loss = -entropies.mean()
        
        total_loss = policy_loss + self.entropy_coef * entropy_loss
        
        # backpropagation
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        
        self.optimizer.step()
        self.training_step += 1
        
        # clearing buffers
        self.episode_rewards = []
        self.episode_log_probs = []
        self.episode_entropies = []
        
        return {
            'total_loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'training_step': self.training_step
        }
    
    def _compute_returns(self, rewards):
        returns = []
        R = 0
        
        for reward in reversed(rewards):
            R = reward + self.gamma * R
            returns.insert(0, R)
        
        return torch.FloatTensor(returns).to(self.device)
    
    def save(self, path):
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'state_shape': self.state_shape,
            'num_actions': self.num_actions,
            'gamma': self.gamma,
            'entropy_coef': self.entropy_coef,
            'training_step': self.training_step
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
    
        if 'policy_state_dict' in checkpoint:
            self.policy.load_state_dict(checkpoint['policy_state_dict'])
        else:
            self.policy.load_state_dict(checkpoint)
        
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'training_step' in checkpoint:
            self.training_step = checkpoint['training_step']
        
        print(f"Model loaded from {path}")
        print(f"Training step: {self.training_step}")
