"""
Imitation Learning Baseline for Heat Signature Zero Challenge
==============================================================

This module implements an Imitation Learning/Offline RL approach using:
1. Artificial Oracle: Computes optimal actions from current guess to true source
2. Trajectory Generator: Creates training data (State, Action) pairs
3. Policy Network: Neural Network that learns to predict optimal moves
4. Iterative Refinement: Uses the trained policy to refine guesses step by step

Key Insight:
Instead of solving the inverse problem end-to-end (sensor readings → source location),
we break it into an iterative process:
- State: Residual map (difference between observed and simulated sensor readings)
- Action: Direction to move (Δx, Δy, Δq) towards the true source
- Policy: Neural network that predicts actions from states
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import copy
from simulator import Heat2D
from utils import simulate_measurements


# ============================================================================
# 1. EXPERT ORACLE - Computes optimal actions
# ============================================================================

class ExpertOracle:
    """
    The Artificial Expert that knows the true source locations.
    Given current guess, computes the optimal direction to move.
    """
    
    def __init__(self, step_size: float = 0.1, q_step_size: float = 0.1):
        """
        Args:
            step_size: How much to move in x,y direction (relative to domain size)
            q_step_size: How much to adjust intensity q (relative to q_range)
        """
        self.step_size = step_size
        self.q_step_size = q_step_size
    
    def compute_action(
        self,
        current_guess: List[Tuple[float, float, float]],
        true_source: List[Dict],
        Lx: float,
        Ly: float,
        q_max: float
    ) -> np.ndarray:
        """
        Compute optimal action: direction from current guess to true source.
        
        Args:
            current_guess: List of (x, y, q) tuples for current guess
            true_source: List of source dicts with 'x', 'y', 'Q' or 'q' keys
            Lx, Ly: Domain size
            q_max: Maximum intensity value
            
        Returns:
            action: numpy array of shape (n_sources, 3) with (Δx, Δy, Δq) normalized to [-1, 1]
        """
        n_sources = len(current_guess)
        action = np.zeros((n_sources, 3))
        
        for i in range(n_sources):
            x_guess, y_guess, q_guess = current_guess[i]
            
            # Get true source parameters
            true_x = true_source[i]['x']
            true_y = true_source[i]['y']
            true_q = true_source[i].get('Q', true_source[i].get('q', 1.0))
            
            # Compute differences
            dx = true_x - x_guess
            dy = true_y - y_guess
            dq = true_q - q_guess
            
            # Normalize to [-1, 1] range
            # Clip to step_size to avoid too large jumps
            action[i, 0] = np.clip(dx / (Lx * self.step_size), -1, 1)
            action[i, 1] = np.clip(dy / (Ly * self.step_size), -1, 1)
            action[i, 2] = np.clip(dq / (q_max * self.q_step_size), -1, 1)
        
        return action


# ============================================================================
# 2. STATE REPRESENTATION - Residual Map
# ============================================================================

class StateEncoder:
    """
    Encodes the current state as a residual map.
    State = Observed sensor readings - Simulated sensor readings from current guess
    """
    
    def __init__(self, solver_kwargs: Dict):
        """
        Args:
            solver_kwargs: Dict with 'Lx', 'Ly', 'nx', 'ny', 'kappa' (optional), 'bc' (optional)
        """
        self.solver_kwargs = solver_kwargs
        
    def compute_state(
        self,
        observed_readings: np.ndarray,  # Shape: (n_timesteps, n_sensors)
        current_guess: List[Tuple[float, float, float]],
        sensors_xy: np.ndarray,
        dt: float,
        nt: int,
        kappa: float = 0.1,
        bc: str = "dirichlet",
        T0: Optional[float] = None
    ) -> np.ndarray:
        """
        Compute residual map: difference between observed and simulated sensor readings.
        
        Returns:
            residual: numpy array of shape (n_timesteps, n_sensors)
        """
        # Create Heat2D solver
        solver = Heat2D(
            Lx=self.solver_kwargs['Lx'],
            Ly=self.solver_kwargs['Ly'],
            nx=self.solver_kwargs['nx'],
            ny=self.solver_kwargs['ny'],
            kappa=kappa,
            bc=bc
        )
        
        # Convert guess to source format
        sources = []
        for x, y, q in current_guess:
            sources.append({'x': x, 'y': y, 'Q': q, 'on': None})
        
        # Simulate with current guess
        _, _, Y_simulated, _ = simulate_measurements(
            solver=solver,
            dt=dt,
            nt=nt,
            sensors_xy=sensors_xy,
            sources=sources,
            T0=T0,
            noise_std=0.0,
            store_every=1
        )
        
        # Compute residual
        residual = observed_readings - Y_simulated
        
        return residual


# ============================================================================
# 3. TRAJECTORY DATASET - Generate training data
# ============================================================================

class TrajectoryDataset(Dataset):
    """
    PyTorch Dataset for Imitation Learning.
    Each sample is (state, action) pair where:
    - state: residual map (flattened)
    - action: optimal direction to move (from ExpertOracle)
    """
    
    def __init__(self, states: List[np.ndarray], actions: List[np.ndarray]):
        """
        Args:
            states: List of residual maps, each of shape (n_timesteps, n_sensors)
            actions: List of optimal actions, each of shape (n_sources, 3)
        """
        self.states = states
        self.actions = actions
        
        # Calculate max dimensions for padding
        self.max_state_dim = max(s.flatten().shape[0] for s in states)
        self.max_action_dim = max(a.flatten().shape[0] for a in actions)
        
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        state = self.states[idx].flatten()
        action = self.actions[idx].flatten()
        
        # Pad state to max dimension
        state_padded = np.zeros(self.max_state_dim)
        state_padded[:len(state)] = state
        
        # Pad action to max dimension
        action_padded = np.zeros(self.max_action_dim)
        action_padded[:len(action)] = action
        
        return torch.FloatTensor(state_padded), torch.FloatTensor(action_padded), len(state), len(action)


def generate_training_data(
    dataset: Dict,
    n_trajectories_per_sample: int,
    n_steps_per_trajectory: int,
    oracle: ExpertOracle,
    state_encoder: StateEncoder,
    Lx: float,
    Ly: float,
    q_range: Tuple[float, float],
    seed: Optional[int] = None
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Generate training data for Imitation Learning.
    
    For each sample in dataset:
    1. Start from random initial guess
    2. Compute state (residual map)
    3. Compute optimal action (from oracle)
    4. Take a step towards true source
    5. Repeat for n_steps
    
    Args:
        dataset: Training dataset with true sources
        n_trajectories_per_sample: How many random starting points per sample
        n_steps_per_trajectory: How many refinement steps per trajectory
        oracle: ExpertOracle instance
        state_encoder: StateEncoder instance
        Lx, Ly: Domain size
        q_range: (min, max) for source intensity
        seed: Random seed
        
    Returns:
        states: List of residual maps
        actions: List of optimal actions
    """
    rng = np.random.default_rng(seed)
    
    states = []
    actions = []
    
    for sample in dataset['samples']:
        sample_id = sample['sample_id']
        print(f"Generating trajectories for {sample_id}...")
        
        true_sources = sample['true_sources']
        observed_readings = sample['Y_noisy']
        sensors_xy = sample['sensors_xy']
        n_sources = sample['n_sources']
        
        # Get sample metadata
        meta = sample['sample_metadata']
        dt = dataset['meta']['dt']
        nt = meta['nt']
        kappa = meta['kappa']
        bc = meta['bc']
        T0 = meta['T0']
        
        # Generate trajectories
        for traj in range(n_trajectories_per_sample):
            # Random initial guess
            current_guess = [
                (
                    rng.uniform(0.1 * Lx, 0.9 * Lx),
                    rng.uniform(0.1 * Ly, 0.9 * Ly),
                    rng.uniform(q_range[0], q_range[1])
                )
                for _ in range(n_sources)
            ]
            
            # Iterate refinement steps
            for step in range(n_steps_per_trajectory):
                # Compute state (residual map)
                state = state_encoder.compute_state(
                    observed_readings=observed_readings,
                    current_guess=current_guess,
                    sensors_xy=sensors_xy,
                    dt=dt,
                    nt=nt,
                    kappa=kappa,
                    bc=bc,
                    T0=T0
                )
                
                # Compute optimal action from oracle
                action = oracle.compute_action(
                    current_guess=current_guess,
                    true_source=true_sources,
                    Lx=Lx,
                    Ly=Ly,
                    q_max=q_range[1]
                )
                
                # Store (state, action) pair
                states.append(state)
                actions.append(action)
                
                # Take a step towards true source
                # Denormalize action and update guess
                new_guess = []
                for i in range(n_sources):
                    x, y, q = current_guess[i]
                    dx = action[i, 0] * Lx * oracle.step_size
                    dy = action[i, 1] * Ly * oracle.step_size
                    dq = action[i, 2] * q_range[1] * oracle.q_step_size
                    
                    new_x = np.clip(x + dx, 0, Lx)
                    new_y = np.clip(y + dy, 0, Ly)
                    new_q = np.clip(q + dq, q_range[0], q_range[1])
                    
                    new_guess.append((new_x, new_y, new_q))
                
                current_guess = new_guess
    
    print(f"Generated {len(states)} (state, action) pairs")
    return states, actions


# ============================================================================
# 4. POLICY NETWORK - Neural Network for Behavior Cloning
# ============================================================================

class PolicyNetwork(nn.Module):
    """
    Neural Network that learns to predict optimal actions from states.
    Input: Flattened residual map (n_timesteps * n_sensors)
    Output: Flattened action (n_sources * 3) - normalized to [-1, 1]
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int] = [256, 256, 128]
    ):
        super(PolicyNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Tanh())  # Output in [-1, 1]
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state):
        return self.network(state)


# ============================================================================
# 5. TRAINING - Behavior Cloning
# ============================================================================

def train_policy(
    policy: PolicyNetwork,
    train_dataset: TrajectoryDataset,
    batch_size: int = 32,
    num_epochs: int = 50,
    learning_rate: float = 1e-3,
    device: str = 'cpu'
) -> List[float]:
    """
    Train the policy network using Behavior Cloning (supervised learning).
    
    Returns:
        losses: List of average loss per epoch
    """
    policy = policy.to(device)
    policy.train()
    
    dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(policy.parameters(), lr=learning_rate)
    criterion = nn.MSELoss(reduction='none')  # Use 'none' to compute per-element loss
    
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_data in dataloader:
            states, actions, state_lens, action_lens = batch_data
            states = states.to(device)
            actions = actions.to(device)
            state_lens = state_lens.to(device)
            action_lens = action_lens.to(device)
            
            # Forward pass
            predicted_actions = policy(states)
            
            # Compute loss only on non-padded elements
            loss_per_element = criterion(predicted_actions, actions)
            
            # Create mask for valid (non-padded) elements
            batch_size_val = actions.size(0)
            max_action_dim = actions.size(1)
            mask = torch.arange(max_action_dim, device=device).unsqueeze(0) < action_lens.unsqueeze(1)
            mask = mask.float()
            
            # Apply mask and compute mean loss
            masked_loss = loss_per_element * mask
            loss = masked_loss.sum() / mask.sum()
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
    
    return losses


# ============================================================================
# 6. INFERENCE - Iterative Refinement
# ============================================================================

class IterativeRefiner:
    """
    Uses the trained policy to iteratively refine source guesses.
    """
    
    def __init__(
        self,
        policy: PolicyNetwork,
        state_encoder: StateEncoder,
        oracle: ExpertOracle,
        Lx: float,
        Ly: float,
        q_range: Tuple[float, float],
        max_state_dim: int,
        max_action_dim: int,
        device: str = 'cpu'
    ):
        self.policy = policy.to(device)
        self.policy.eval()
        self.state_encoder = state_encoder
        self.oracle = oracle
        self.Lx = Lx
        self.Ly = Ly
        self.q_range = q_range
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.device = device
    
    def refine(
        self,
        initial_guess: List[Tuple[float, float, float]],
        observed_readings: np.ndarray,
        sensors_xy: np.ndarray,
        dt: float,
        nt: int,
        kappa: float,
        bc: str,
        T0: Optional[float],
        max_steps: int = 20,
        convergence_threshold: float = 1e-4
    ) -> List[Tuple[float, float, float]]:
        """
        Iteratively refine the source guess using the trained policy.
        
        Returns:
            refined_guess: List of (x, y, q) tuples
        """
        current_guess = initial_guess
        
        for step in range(max_steps):
            # Compute state
            state = self.state_encoder.compute_state(
                observed_readings=observed_readings,
                current_guess=current_guess,
                sensors_xy=sensors_xy,
                dt=dt,
                nt=nt,
                kappa=kappa,
                bc=bc,
                T0=T0
            )
            
            # Predict action from policy
            state_flat = state.flatten()
            
            # Handle state dimension mismatch
            if len(state_flat) > self.max_state_dim:
                # State is larger than training - truncate or use interpolation
                # Simple truncation for now
                state_flat = state_flat[:self.max_state_dim]
            
            # Pad state to max dimension
            state_padded = np.zeros(self.max_state_dim)
            state_padded[:len(state_flat)] = state_flat
            
            state_tensor = torch.FloatTensor(state_padded).unsqueeze(0).to(self.device)
            with torch.no_grad():
                action_tensor_padded = self.policy(state_tensor)
            
            # Extract only the valid part of action (remove padding)
            n_sources = len(current_guess)
            action_dim_needed = n_sources * 3
            action = action_tensor_padded.cpu().numpy().flatten()[:action_dim_needed].reshape(n_sources, 3)
            
            # Check convergence (small action means close to optimal)
            if np.max(np.abs(action)) < convergence_threshold:
                print(f"Converged at step {step}")
                break
            
            # Update guess
            new_guess = []
            n_sources = len(current_guess)
            for i in range(n_sources):
                x, y, q = current_guess[i]
                dx = action[i, 0] * self.Lx * self.oracle.step_size
                dy = action[i, 1] * self.Ly * self.oracle.step_size
                dq = action[i, 2] * self.q_range[1] * self.oracle.q_step_size
                
                new_x = np.clip(x + dx, 0, self.Lx)
                new_y = np.clip(y + dy, 0, self.Ly)
                new_q = np.clip(q + dq, self.q_range[0], self.q_range[1])
                
                new_guess.append((new_x, new_y, new_q))
            
            current_guess = new_guess
        
        return current_guess


# ============================================================================
# 7. MAIN WORKFLOW FUNCTIONS
# ============================================================================

def create_baseline_estimator(
    train_dataset: Dict,
    Lx: float,
    Ly: float,
    q_range: Tuple[float, float],
    solver_kwargs: Dict,
    n_trajectories_per_sample: int = 5,
    n_steps_per_trajectory: int = 10,
    hidden_dims: List[int] = [256, 256, 128],
    batch_size: int = 32,
    num_epochs: int = 50,
    device: str = 'cpu',
    seed: Optional[int] = None
) -> Tuple[PolicyNetwork, IterativeRefiner]:
    """
    Complete workflow to create and train the Imitation Learning baseline.
    
    Returns:
        policy: Trained policy network
        refiner: IterativeRefiner for inference
    """
    print("="*60)
    print("IMITATION LEARNING BASELINE - Training")
    print("="*60)
    
    # 1. Create components
    oracle = ExpertOracle(step_size=0.1, q_step_size=0.1)
    state_encoder = StateEncoder(solver_kwargs=solver_kwargs)
    
    # 2. Generate training data
    print("\n[1/3] Generating training trajectories...")
    states, actions = generate_training_data(
        dataset=train_dataset,
        n_trajectories_per_sample=n_trajectories_per_sample,
        n_steps_per_trajectory=n_steps_per_trajectory,
        oracle=oracle,
        state_encoder=state_encoder,
        Lx=Lx,
        Ly=Ly,
        q_range=q_range,
        seed=seed
    )
    
    # 3. Create dataset and policy
    print("\n[2/3] Creating policy network...")
    train_ds = TrajectoryDataset(states, actions)
    
    # Use max dimensions from dataset (after padding)
    input_dim = train_ds.max_state_dim
    output_dim = train_ds.max_action_dim
    
    policy = PolicyNetwork(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=hidden_dims
    )
    
    print(f"Policy Network: Input dim={input_dim}, Output dim={output_dim}")
    
    # 4. Train policy
    print("\n[3/3] Training policy with Behavior Cloning...")
    losses = train_policy(
        policy=policy,
        train_dataset=train_ds,
        batch_size=batch_size,
        num_epochs=num_epochs,
        learning_rate=1e-3,
        device=device
    )
    
    # 5. Create refiner
    refiner = IterativeRefiner(
        policy=policy,
        state_encoder=state_encoder,
        oracle=oracle,
        Lx=Lx,
        Ly=Ly,
        q_range=q_range,
        max_state_dim=train_ds.max_state_dim,
        max_action_dim=train_ds.max_action_dim,
        device=device
    )
    
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)
    
    return policy, refiner


def evaluate_on_sample(
    sample: Dict,
    refiner: IterativeRefiner,
    Lx: float,
    Ly: float,
    q_range: Tuple[float, float],
    n_initial_guesses: int = 5,
    seed: Optional[int] = None
) -> List[List[Tuple[float, float, float]]]:
    """
    Evaluate the trained policy on a single sample with multiple initial guesses.
    
    Returns:
        candidates: List of refined source guesses
    """
    rng = np.random.default_rng(seed)
    
    observed_readings = sample['Y_noisy']
    sensors_xy = sample['sensors_xy']
    n_sources = sample['n_sources']
    
    meta = sample['sample_metadata']
    dt = sample.get('dt', 0.004)  # Get from sample or use default
    nt = meta['nt']
    kappa = meta['kappa']
    bc = meta['bc']
    T0 = meta['T0']
    
    candidates = []
    
    for i in range(n_initial_guesses):
        # Random initial guess
        initial_guess = [
            (
                rng.uniform(0.1 * Lx, 0.9 * Lx),
                rng.uniform(0.1 * Ly, 0.9 * Ly),
                rng.uniform(q_range[0], q_range[1])
            )
            for _ in range(n_sources)
        ]
        
        # Refine using policy
        refined_guess = refiner.refine(
            initial_guess=initial_guess,
            observed_readings=observed_readings,
            sensors_xy=sensors_xy,
            dt=dt,
            nt=nt,
            kappa=kappa,
            bc=bc,
            T0=T0,
            max_steps=20
        )
        
        candidates.append(refined_guess)
    
    return candidates
