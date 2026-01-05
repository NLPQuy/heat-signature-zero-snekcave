# So Sánh Các Phương Pháp Giải Heat Signature Zero Challenge

## 📊 Bảng So Sánh Tổng Quan

| Phương Pháp | Độ Khó Implement | Training Time | Inference Time | Expected Score | Sử Dụng Simulator | Innovation |
|-------------|------------------|---------------|----------------|----------------|-------------------|------------|
| **Random Baseline** | ⭐ Rất dễ | Không cần | Rất nhanh | ⭐ 0.1-0.2 | ✅ Có | ❌ Không |
| **Grid Search** | ⭐⭐ Dễ | Không cần | ❌ Rất chậm | ⭐⭐ 0.3-0.4 | ✅ Có | ❌ Không |
| **Bayesian Optimization** | ⭐⭐⭐ Trung bình | Không cần | ⚠️ Chậm | ⭐⭐⭐ 0.5-0.7 | ✅ Có | ⚠️ Trung bình |
| **End-to-End ML** | ⭐⭐⭐⭐ Khó | ⚠️ Lâu | ✅ Nhanh | ⭐⭐ 0.3-0.5 | ❌ Không | ❌ Không |
| **Imitation Learning** | ⭐⭐⭐ Trung bình | ⚠️ Trung bình | ✅ Nhanh | ⭐⭐⭐⭐ 0.6-0.8 | ✅ Có | ✅ Cao |
| **IL + RL (Advanced)** | ⭐⭐⭐⭐⭐ Rất khó | ❌ Rất lâu | ✅ Nhanh | ⭐⭐⭐⭐⭐ 0.8-0.9+ | ✅ Có | ✅ Rất cao |

---

## 1️⃣ Random Baseline

### Mô tả:
Sinh ngẫu nhiên các source locations và intensities.

### Ưu điểm:
- ✅ Cực kỳ đơn giản
- ✅ Nhanh
- ✅ Baseline tốt để so sánh

### Nhược điểm:
- ❌ Score rất thấp
- ❌ Không học được gì
- ❌ Lãng phí simulator evaluations

### Code:
```python
def random_estimator(sample, N_max):
    candidates = []
    for _ in range(N_max):
        candidate = [(random(), random(), random()) 
                     for _ in range(n_sources)]
        candidates.append(candidate)
    return candidates
```

### Khi nào dùng:
- Chỉ làm baseline
- Hoặc để test scoring function

---

## 2️⃣ Grid Search

### Mô tả:
Chia domain thành grid, thử tất cả combinations.

### Ưu điểm:
- ✅ Đơn giản, dễ implement
- ✅ Deterministic
- ✅ Guarantee tìm được nếu grid đủ mịn

### Nhược điểm:
- ❌ Exponential complexity: O(grid_size^(3*n_sources))
- ❌ Rất chậm với multi-source
- ❌ **Bị disqualified** trong competition (brute-force không được phép)

### Code:
```python
def grid_search(sample, grid_resolution):
    x_grid = np.linspace(0, Lx, grid_resolution)
    y_grid = np.linspace(0, Ly, grid_resolution)
    q_grid = np.linspace(q_min, q_max, grid_resolution)
    
    best_loss = float('inf')
    best_candidate = None
    
    for x in x_grid:
        for y in y_grid:
            for q in q_grid:
                loss = evaluate_candidate([(x, y, q)], sample)
                if loss < best_loss:
                    best_loss = loss
                    best_candidate = [(x, y, q)]
    
    return [best_candidate]
```

### Khi nào dùng:
- ❌ **KHÔNG NÊN DÙNG** - Vi phạm quy tắc competition

---

## 3️⃣ Bayesian Optimization

### Mô tả:
Sử dụng Gaussian Processes để model objective function, chọn điểm tiếp theo thông minh (acquisition function).

### Ưu điểm:
- ✅ Sample-efficient
- ✅ Không cần training data
- ✅ Work well với black-box functions
- ✅ Đáp ứng yêu cầu competition (active inference)

### Nhược điểm:
- ⚠️ Vẫn cần nhiều simulator evaluations
- ⚠️ Chậm với high-dimensional problems
- ⚠️ Khó scale với multi-source (3*n_sources dimensions)

### Libraries:
- `scikit-optimize`
- `BayesOpt`
- `BoTorch` (PyTorch-based)

### Code (ví dụ):
```python
from skopt import gp_minimize

def objective(params):
    """Forward loss từ simulator"""
    x, y, q = params
    candidate = [(x, y, q)]
    return evaluate_forward_loss(candidate, sample)

# Optimize
result = gp_minimize(
    func=objective,
    dimensions=[(0, Lx), (0, Ly), (q_min, q_max)],
    n_calls=100,  # Số evaluations
    random_state=42
)

best_candidate = [tuple(result.x)]
```

### Khi nào dùng:
- Khi không có training data
- Khi muốn phương pháp proven, stable
- Khi có đủ compute budget cho nhiều evaluations

---

## 4️⃣ End-to-End Deep Learning

### Mô tả:
Train Neural Network: Sensor Readings → Source Locations

### Ưu điểm:
- ✅ Một lần forward pass → instant prediction
- ✅ Rất nhanh khi inference
- ✅ Không cần simulator lúc inference

### Nhược điểm:
- ❌ **Không đáp ứng yêu cầu competition** (phải dùng simulator)
- ❌ Bài toán inverse cực khó
- ❌ Cần rất nhiều training data
- ❌ Dễ overfit
- ❌ Ill-posed problem (nhiều nguồn khác nhau → nhiệt độ giống nhau)

### Code:
```python
class E2ENetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_timesteps * n_sensors, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(256, n_sources * 3)
        )
    
    def forward(self, sensor_readings):
        x = sensor_readings.flatten()
        x = self.encoder(x)
        x = self.decoder(x)
        return x.reshape(n_sources, 3)  # (x, y, q)

# Training
for epoch in range(epochs):
    for sample in dataset:
        sensor_readings = sample['Y_noisy']
        true_sources = extract_coords(sample['true_sources'])
        
        pred = model(sensor_readings)
        loss = mse_loss(pred, true_sources)
        loss.backward()
        optimizer.step()
```

### Khi nào dùng:
- ❌ **KHÔNG NÊN DÙNG** cho competition này
- Có thể dùng như một component (predict initial guess) rồi refine bằng phương pháp khác

---

## 5️⃣ Imitation Learning (Behavior Cloning)

### Mô tả:
- Train Neural Network: Residual Map → Optimal Action
- Inference: Iterative refinement với trained policy

### Ưu điểm:
- ✅ Học bài toán dễ hơn (gradient estimation thay vì inverse problem)
- ✅ Tự sinh training data từ simulator
- ✅ Iterative refinement → tự sửa sai
- ✅ Sử dụng simulator → đáp ứng yêu cầu competition
- ✅ Scalable (dễ sinh thêm data)
- ✅ Innovation cao

### Nhược điểm:
- ⚠️ Cần training phase (khác BayesOpt)
- ⚠️ Cần compute để sinh data
- ⚠️ Có thể bị distribution shift (training vs test)

### Workflow:
```
Training:
1. For each sample (có ground truth):
   2. For random initial guesses:
      3. For refinement steps:
         - State = Residual(observed - simulated)
         - Action = Direction(current → true)
         - Save (State, Action)
         - Update guess

4. Train Policy: State → Action (Supervised Learning)

Inference:
1. Random initial guess
2. Loop until converge:
   - State = Residual(observed - simulated)  [Use simulator]
   - Action = Policy(State)
   - Update guess
```

### Khi nào dùng:
- ✅ **RECOMMENDED** cho competition này
- Khi có training data với ground truth
- Khi có simulator để sinh data
- Khi muốn balance giữa performance và innovation

---

## 6️⃣ Imitation Learning + Reinforcement Learning (Advanced)

### Mô tả:
- Start với Behavior Cloning (như #5)
- Improve với DAgger hoặc full RL (PPO/SAC)

### Ưu điểm:
- ✅ Tất cả ưu điểm của IL
- ✅ Có thể vượt qua oracle (khám phá strategies mới)
- ✅ Robust hơn với distribution shift
- ✅ Innovation rất cao

### Nhược điểm:
- ❌ Rất khó implement
- ❌ Training rất lâu
- ❌ Hyperparameter tuning phức tạp
- ❌ Có thể unstable

### Methods:

#### A. DAgger (Dataset Aggregation)
```python
policy = train_BC(initial_data)

for iteration in range(10):
    # Collect trajectories with current policy
    trajectories = []
    for sample in dataset:
        traj = rollout(policy, sample)
        trajectories.append(traj)
    
    # Ask oracle to label
    expert_labels = oracle.label(trajectories)
    
    # Add to dataset
    data.add(expert_labels)
    
    # Retrain
    policy = train_BC(data)
```

#### B. Full RL (PPO)
```python
class HeatSourceEnv:
    def step(self, action):
        # Update guess based on action
        self.guess = self.update(self.guess, action)
        
        # Compute reward
        forward_loss = self.compute_forward_loss()
        reward = -forward_loss
        
        # Check done
        done = (forward_loss < threshold) or (steps > max_steps)
        
        # Next state
        state = self.compute_residual()
        
        return state, reward, done

# Train với PPO
agent = PPO(policy, env)
agent.train(num_episodes=10000)
```

### Khi nào dùng:
- Khi đã có IL baseline working
- Khi muốn squeeze performance
- Khi có GPU và thời gian để experiment
- Khi muốn top leaderboard

---

## 📈 Performance Comparison (Dự đoán)

```
Score Scale: 0.0 (worst) ───────────────────────► 1.0 (perfect)

Random:           ▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.1-0.2
Grid Search:      ▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.3-0.4 (DISQUALIFIED)
E2E ML:           ▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.3-0.5 (DISQUALIFIED)
BayesOpt:         ▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░ 0.5-0.7
IL (Basic):       ▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░ 0.6-0.8
IL (Improved):    ▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░ 0.7-0.85
IL + RL:          ▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░ 0.8-0.9+
```

---

## ⏱️ Time Comparison

### Training Time (100 samples):
```
Random:           0 minutes      (no training)
Grid Search:      0 minutes      (no training)
BayesOpt:         0 minutes      (no training)
E2E ML:           30-60 minutes  (GPU)
IL (Basic):       10-20 minutes  (GPU)
IL (Improved):    30-60 minutes  (GPU)
IL + RL:          2-5 hours      (GPU)
```

### Inference Time (per sample):
```
Random:           < 0.01 sec
Grid Search:      10-100 sec     (depends on grid resolution)
BayesOpt:         5-20 sec       (depends on n_calls)
E2E ML:           < 0.01 sec     (1 forward pass)
IL (Basic):       0.5-1 sec      (iterative refinement)
IL (Improved):    0.3-0.5 sec
IL + RL:          0.3-0.5 sec
```

---

## 🎯 Recommendations

### Cho Beginners:
1. ✅ Start với **Random Baseline** để hiểu scoring
2. ✅ Thử **Bayesian Optimization** với library (skopt)
3. ✅ Học **Imitation Learning Basic** từ demo này

### Cho Intermediate:
1. ✅ Implement **IL Basic** và tune hyperparameters
2. ✅ Thử improvements: better architecture, curriculum learning
3. ✅ Ensemble multiple models

### Cho Advanced:
1. ✅ Implement **DAgger** hoặc full **RL**
2. ✅ Meta-learning cho generalization
3. ✅ Hybrid approach: IL + BayesOpt

### Cho Competition (Top Ranking):
1. ✅ **IL + RL** với tất cả improvements
2. ✅ Ensemble nhiều models
3. ✅ Extensive hyperparameter tuning
4. ✅ Domain-specific optimizations

---

## 🏆 Final Verdict

**Recommended Approach**: **Imitation Learning (IL)**

**Lý do**:
1. ✅ Đáp ứng đầy đủ yêu cầu competition (active inference)
2. ✅ Balance tốt giữa performance và implementation complexity
3. ✅ Innovation cao (đủ để thắng 20% Innovation points)
4. ✅ Scalable (dễ improve)
5. ✅ Đã có baseline code sẵn trong repo này

**Path to Top 3**:
```
Week 1: Implement IL Basic           → Score ~0.6
Week 2: Improve data & architecture  → Score ~0.7
Week 3: Add curriculum learning      → Score ~0.75
Week 4: Implement DAgger/RL          → Score ~0.8+
```

---

**Good luck with the competition! 🚀**
