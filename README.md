# Pacman Deep Reinforcement Learning with Supervised Learning

This repository implements a Deep Reinforcement Learning (DRL) agent for playing Pacman using Policy Gradient methods, with an additional feature for human-in-the-loop training through advice giving.

## Project Overview

The project implements a Policy Gradient agent that learns to play Pacman using:
- **Deep Convolutional Neural Networks** for processing game frames
- **Policy Gradient (REINFORCE)** algorithm for learning optimal actions
- **Frame stacking** for temporal information
- **Human advice integration** for better learning during training

## Architecture

### Policy Network
- **Input**: 4 stacked grayscale frames (84x84x1 each)
- **Convolutional Layers**: 3 conv layers with ReLU activation
- **Fully Connected**: 512 units with dropout
- **Output**: Action probabilities for 6 possible actions

### Key Features
- **Frame Preprocessing**: RGB to grayscale conversion, resizing, normalization
- **Reward Shaping**: Penalties for losing lives, bonuses for positive rewards
- **Learning Rate Decay**: Adaptive learning rate scheduling
- **GPU Support**: Automatic CUDA detection and utilization
- **Human Advice Interface**: Interactive training with human guidance

## Repository Structure

```
pacmanDRL-SL/
├── train.py                 # Main training script
├── train_with_advice.py     # Training with human advice
├── policy_grad.py           # Policy Gradient agent implementation
├── simulate.py              # Agent simulation/visualization
├── evaluate_agent.py        # Agent evaluation script
├── requirements.txt         # Python dependencies
├── gpu_policy_grad/         # GPU-optimized version
│   ├── train.py
│   ├── policy_grad.py
│   └── requirements.txt
└── pacman_env/              # Virtual environment
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (optional, for faster training)

### Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd pacmanDRL-SL
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv pacman_env
   source pacman_env/bin/activate  # On Windows: pacman_env\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   python -m pip install -r requirements.txt
   ```

## Usage

### 1. Standard Training

Run the main training script to train a Pacman agent:

```bash
python train.py
```

**Training Parameters**:
- **Episodes**: 10000 (configurable)
- **Learning Rate**: 3e-4 (with decay)
- **Discount Factor**: 0.99
- **Entropy Coefficient**: 0.1
- **Frame Skip**: 4
- **State Shape**: (4, 84, 84, 1) - 4 stacked frames

**Training Features**:
- Automatic GPU detection
- Learning rate decay after 500 episodes
- Periodic evaluation every 100 episodes

### 2. Training with Human Advice

For interactive training with human guidance:

```bash
python train_with_advice.py
```

**Advice Interface Features**:
- **Advice Frequency**: Every 1000 steps (configurable)
- **Rendering**: Visual interface for human input
- **Action Mapping**:
  - Arrow Keys: Movement (UP, RIGHT, DOWN, LEFT)
  - Spacebar: NOOP
- **Advice Integration**: Human actions override agent decisions during advice periods (SL to be included)

**How to Give Advice**:
1. When the interface prompts for advice, a window will open
2. Use arrow keys to guide Pacman's movement
3. The agent will follow your input for the specified duration
4. Training continues with the agent learning from your guidance
