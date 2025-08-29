import gymnasium as gym
import numpy as np
import ale_py
import torch
from policy_grad import PolicyGradientAgent
import cv2
import time
import os

gym.register_envs(ale_py)


def create_pacman_env(render_mode="human"):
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


def simulate_agent(model_path="pacman_agent.pth", num_episodes=5, render_mode="human", delay=0.1):
   
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found!")
        return
    
    env = create_pacman_env(render_mode=render_mode)
    
    sample_obs, _ = env.reset()
    preprocessed_obs = preprocess_observation(sample_obs)
    
    num_frames = 4
    state_shape = (num_frames, preprocessed_obs.shape[0], preprocessed_obs.shape[1], 1)
    num_actions = env.action_space.n
    
    agent = PolicyGradientAgent(
        state_shape=state_shape,
        num_actions=num_actions,
        learning_rate=1e-4,
        gamma=0.99,
        entropy_coef=0.05,
        device='auto'
    )
    
    agent.load(model_path)
    
    total_rewards = []
    total_lengths = []
    
    print(f"\nStarting simulation for {num_episodes} episodes...")
    print("=" * 60)
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        print("-" * 40)
        
        obs, _ = env.reset()
        obs = preprocess_observation(obs)
        
        agent.reset_frame_buffer()
        
        episode_reward = 0
        episode_length = 0
        step_count = 0
        
        while True:
            # Select action deterministically (no exploration during simulation)
            action, log_prob, entropy = agent.select_action(obs, deterministic=True)
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_obs = preprocess_observation(next_obs)
            
            episode_reward += reward
            episode_length += 1
            step_count += 1
            
            # Add delay for human rendering
            if render_mode == "human" and delay > 0:
                time.sleep(delay)
            
            obs = next_obs
            
            if terminated or truncated:
                break
        
        total_rewards.append(episode_reward)
        total_lengths.append(episode_length)
        
        print(f"Episode {episode + 1} completed!")
        print(f"Total reward: {episode_reward:.2f}")
        print(f"Episode length: {episode_length} steps")
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETED!")
    print("=" * 60)
    print(f"Total episodes: {num_episodes}")
    print(f"Average reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Best episode reward: {max(total_rewards):.2f}")
    print(f"Worst episode reward: {min(total_rewards):.2f}")
    print(f"Average episode length: {np.mean(total_lengths):.1f} steps")
    
    env.close()


if __name__ == "__main__":
    MODEL_PATH = "pacman_agent.pth"
    NUM_EPISODES = 5
    RENDER_MODE = "human"
    DELAY = 0.01
    
    simulate_agent(
        model_path=MODEL_PATH,
        num_episodes=NUM_EPISODES,
        render_mode=RENDER_MODE,
        delay=DELAY
    )
