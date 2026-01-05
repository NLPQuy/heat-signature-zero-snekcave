# Heat Signature Zero - Imitation Learning Baseline

Imitation Learning approach for the Heat Signature Zero competition. This solution uses an iterative refinement strategy where a policy network learns to predict optimal moves from an expert oracle.

## 🎯 Approach

This implementation uses **Imitation Learning (Behavior Cloning)** combined with **Iterative Refinement**:

1. **Expert Oracle**: Computes optimal actions (directions) from current guess to true source locations
2. **Trajectory Generation**: Creates training data by simulating refinement trajectories  
3. **Policy Network**: Neural network that learns to predict optimal moves from residual maps
4. **Iterative Refinement**: Uses trained policy to refine initial guesses step-by-step during inference

### Key Features

- ✅ **Simulation-in-the-Loop**: Uses the heat simulator during inference for state computation
- ✅ **Adaptive Refinement**: Iteratively improves predictions based on feedback
- ✅ **No Brute Force**: Smart gradient-based approach guided by learned policy
- ✅ **Scalable**: Can generate unlimited training data from oracle

## 📁 Project Structure

```
.
├── demo_imitation_learning.ipynb          # Main demo notebook
├── imitation_learning_baseline.py         # Core implementation
├── simulator.py                           # Heat2D simulator
├── utils.py                              # Helper functions
├── heat-signature-zero-test-data.pkl     # Test dataset (80 samples)
├── heat-signature-zero-submission-sample.npz  # Submission format reference
└── requirements.txt                       # Python dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

Open `demo_imitation_learning.ipynb` and run cells sequentially:

- **Cell 1-5**: Setup and load training data
- **Cell 9**: Train policy network (adjust `num_samples`, `n_trajectories_per_sample`, `n_steps_per_trajectory` for more training data)
- **Cell 20-25**: Generate submission for test set

### 3. Generate Submission

After training, run the submission cells to create `submission_imitation_learning.npz` ready for upload.

## 🧠 Method Details

### State Representation
- **Residual Map**: Difference between observed readings and simulated readings from current guess
- Shape: `(timesteps × sensors)` flattened

### Action Space
- For each source: `(Δx, Δy, Δq)` normalized to `[-1, 1]`
- Represents direction to move in parameter space

### Training Process

1. **Generate Trajectories**: For each training sample, create multiple refinement trajectories starting from random initial guesses
2. **Expert Supervision**: Oracle provides optimal action at each step (direction toward true source)
3. **Behavior Cloning**: Train policy network to predict oracle actions from states (MSE loss)

### Inference Process

1. Start with random initial guesses
2. For each guess:
   - Compute residual map (state)
   - Predict action from policy network
   - Update guess parameters
   - Repeat until convergence or max steps
3. Return refined candidates

## 📊 Key Hyperparameters

```python
# Training data generation
n_trajectories_per_sample = 3    # Trajectories per training sample
n_steps_per_trajectory = 5       # Steps per trajectory

# Network architecture  
hidden_dims = [128, 128, 64]    # Policy network layers

# Training
batch_size = 16
num_epochs = 30
learning_rate = 1e-3

# Inference
n_initial_guesses = 3           # Multiple starting points
max_refinement_steps = 20       # Max iterations per guess
```

## 🔧 Improvements to Try

### 1. More Training Data
- Increase `num_samples` (3 → 100+)
- Increase `n_trajectories_per_sample` (3 → 20)
- Increase `n_steps_per_trajectory` (5 → 15)

### 2. Better Architecture
- Use CNN for spatial structure in residual maps
- Add attention mechanism for sensor importance
- Try Transformer architecture

### 3. Advanced RL
- Replace Behavior Cloning with PPO/SAC
- Use forward loss (RMSE) as reward signal
- Enable exploration for better solutions

### 4. Curriculum Learning
- Train on 1-source samples first
- Fine-tune on multi-source samples

### 5. Ensemble
- Train multiple policies with different seeds
- Combine predictions for robustness

## 📈 Performance

This is a **baseline implementation** demonstrating the concept. With improvements (more training data, better architecture), this approach can achieve competitive results.

### Advantages
- Self-supervised learning (no manual labels needed)
- Actively uses simulator during inference
- Iterative refinement can recover from poor initial guesses
- Scalable training data generation

### Limitations
- Requires compute for trajectory generation
- Performance depends on training data diversity
- State dimension mismatch between train/test needs handling

## 🤝 Competition Alignment

This approach aligns with competition requirements:

- ✅ **Simulation-in-the-Loop**: Actively uses heat simulator during inference
- ✅ **Adaptive Strategy**: Iterative refinement based on simulation feedback  
- ✅ **Not Brute Force**: Learned policy guides search efficiently
- ✅ **Generalizable**: Can adapt to different parameter configurations

## 📝 License

This is a competition baseline implementation. Feel free to extend and improve!

## 🙏 Acknowledgments

Developed for the Heat Signature Zero challenge - pioneering simulation-driven parameter optimization methods.
