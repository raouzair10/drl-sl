import gymnasium as gym
import numpy as np
import os
import ale_py
import torch
from policy_grad import PolicyGradientAgent
import cv2

gym.register_envs(ale_py)


def create_pacman_env(render_mode=None):
    env = gym.make("ALE/Pacman-v5", frameskip=4, repeat_action_probability=0.0, render_mode=render_mode)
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


def evaluate_model(model_path="pacman_agent.pth", episodes=100):
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found!")
        return None
    
    env = create_pacman_env()
    
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_shape = checkpoint['state_shape']
    num_actions = checkpoint['num_actions']
    
    agent = PolicyGradientAgent(
        state_shape=state_shape,
        num_actions=num_actions,
        learning_rate=3e-4,
        gamma=0.99,
        entropy_coef=0.1
    )
    agent.load(model_path)
    print(f"Model loaded from '{model_path}'")
    
    episode_rewards = []
    episode_lengths = []
    
    print(f"Evaluating over {episodes} episodes...")
    
    for episode in range(episodes):
        obs, _ = env.reset()
        obs = preprocess_observation(obs)
        agent.reset_frame_buffer()
        episode_reward = 0
        episode_length = 0
        
        while True:
            action, _, _ = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            obs = preprocess_observation(obs)
            
            episode_reward += reward
            episode_length += 1
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards)
            print(f"Episode {episode + 1}/{episodes}: Avg Reward = {avg_reward:.2f}")
    
    env.close()
    
    print(f"\nEvaluation Results:")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean Episode Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Best Episode: {max(episode_rewards):.2f}")
    print(f"Worst Episode: {min(episode_rewards):.2f}")
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards)
    }


if __name__ == "__main__":
    MODEL_PATH = "pacman_agent.pth"
    EPISODES = 100
    
    print("Policy Gradient Agent Evaluation")
    print("=" * 50)
    print(f"Model path: {MODEL_PATH}")
    print(f"Evaluation episodes: {EPISODES}")
    print("=" * 50)
    
    results = evaluate_model(model_path=MODEL_PATH, episodes=EPISODES)
    
    if results:
        print("\nDetailed Results:")
        print(f"  Mean Reward: {results['mean_reward']:.2f}")
        print(f"  Best Episode: {max(results['rewards']):.2f}")
        print(f"  Worst Episode: {min(results['rewards']):.2f}")
        print(f"  Mean Episode Length: {np.mean(results['lengths']):.1f}")
