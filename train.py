import gymnasium as gym
import numpy as np
import ale_py
import torch
from policy_grad import PolicyGradientAgent
import cv2
import time
import random
from collections import deque

gym.register_envs(ale_py)


def create_pacman_env():
    env = gym.make("ALE/Pacman-v5", frameskip=4, repeat_action_probability=0.0)
    return env


def preprocess_observation(obs):
    if len(obs.shape) == 3 and obs.shape[2] == 3:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    else:
        gray = obs
    
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    
    gray = gray.astype(np.float32) / 255.0
    
    gray = np.expand_dims(gray, axis=-1)
    
    return gray


def reward_shaping(reward, lives, prev_lives):
    shaped_reward = reward
    
    # penalty
    if lives < prev_lives:
        shaped_reward -= 50
    
    shaped_reward -= 0.1
    
    # bonus
    if reward > 0:
        shaped_reward *= 2
    
    return shaped_reward


def train(num_episodes=2000):    
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("No GPU detected, using CPU")
    
    env = create_pacman_env()
    
    sample_obs, _ = env.reset()
    preprocessed_obs = preprocess_observation(sample_obs)
    
    num_frames = 4
    state_shape = (num_frames, preprocessed_obs.shape[0], preprocessed_obs.shape[1], 1)
    num_actions = env.action_space.n
    
    agent = PolicyGradientAgent(
        state_shape=state_shape,
        num_actions=num_actions,
        learning_rate=3e-4,
        gamma=0.99,
        entropy_coef=0.1,
        device='auto'
    )
    
    episode_rewards = deque(maxlen=100)
    episode_lengths = deque(maxlen=100)
    training_losses = deque(maxlen=100)
    
    initial_lr = 3e-4
    min_lr = 1e-5
    
    start_time = time.time()
    
    try:
        for episode in range(num_episodes):
            obs, info = env.reset()
            obs = preprocess_observation(obs)
            initial_lives = info.get('lives', 3)
            prev_lives = initial_lives
            
            agent.reset_frame_buffer()
            
            episode_reward = 0
            episode_length = 0
            episode_losses = []
            
            exploration_steps = max(0, 50 - episode // 20)
            
            while True:
                if episode_length < exploration_steps and random.random() < 0.3:
                    action = env.action_space.sample()
                    _, log_prob, entropy = agent.select_action(obs)
                else:
                    action, log_prob, entropy = agent.select_action(obs)
                
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_obs = preprocess_observation(next_obs)
                
                current_lives = info.get('lives', prev_lives)
                shaped_reward = reward_shaping(reward, current_lives, prev_lives)
                prev_lives = current_lives
                
                agent.store_transition(log_prob, entropy, shaped_reward)
                
                episode_reward += reward
                episode_length += 1
                obs = next_obs
                
                if terminated or truncated:
                    break
            
            loss_info = agent.update_policy()
            if loss_info:
                episode_losses.append(loss_info['total_loss'])
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            if episode_losses:
                training_losses.append(np.mean(episode_losses))
            
            if episode > 500:
                decay_factor = max(0.1, 1.0 - (episode - 500) / (num_episodes - 500))
                new_lr = initial_lr * decay_factor
                new_lr = max(new_lr, min_lr)
                for param_group in agent.optimizer.param_groups:
                    param_group['lr'] = new_lr
            
            avg_loss = np.mean(training_losses) if training_losses else 0
            current_lr = agent.optimizer.param_groups[0]['lr']
            
            print(f"Episode {episode + 1:5d} | "
                  f"Reward: {episode_reward:6.2f} | "
                  f"Length: {episode_length:5d} | "
                  f"Loss: {avg_loss:6.4f} | "
                  f"LR: {current_lr:.2e}")
            
            if (episode + 1) % 100 == 0:
                eval_reward = evaluate_agent(agent, env, num_episodes=20)
                print(f"Evaluation at episode {episode + 1}: Avg Reward = {eval_reward:.2f}")
        
        agent.save("pacman_agent.pth")
        print(f"\nFinal model saved as 'pacman_agent.pth'")
        
        total_time = time.time() - start_time
        print(f"\nTraining completed successfully!")
        print(f"Total episodes: {num_episodes}")
        print(f"Total time: {total_time/3600:.2f} hours")
        print(f"Final average reward: {np.mean(episode_rewards):.2f}")
        print(f"Best episode reward: {max(episode_rewards):.2f}")
        
        return agent
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    finally:
        env.close()
    
    return None


def evaluate_agent(agent, env, num_episodes=10):
    eval_rewards = []
    
    for _ in range(num_episodes):
        obs, _ = env.reset()
        obs = preprocess_observation(obs)
        agent.reset_frame_buffer()
        
        episode_reward = 0
        
        while True:
            action, _, _ = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            obs = preprocess_observation(obs)
            
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        eval_rewards.append(episode_reward)
    
    return np.mean(eval_rewards)


if __name__ == "__main__":
    agent = train(num_episodes=2000)
