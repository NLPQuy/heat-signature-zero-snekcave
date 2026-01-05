# Imitation Learning Baseline - Quick Start Guide

## 🎯 Tóm tắt

Baseline sử dụng **Imitation Learning** với **Iterative Refinement** để giải Heat Signature Zero Challenge.

**Ý tưởng chính**: Thay vì học inverse problem trực tiếp, ta train một Neural Network để học "hướng đi tối ưu" từ residual map (sai số giữa observed và simulated readings).

## 📁 Files

- **`imitation_learning_baseline.py`**: Module chính với tất cả components
- **`demo_imitation_learning.ipynb`**: Notebook demo đầy đủ với visualization
- **`EVALUATION_IMITATION_LEARNING.md`**: Phân tích chi tiết về phương pháp

## 🚀 Quick Start

### 1. Cài đặt dependencies

```bash
pip install numpy scipy matplotlib torch
```

Hoặc nếu có CUDA:
```bash
pip install numpy scipy matplotlib torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Chạy Demo Notebook

Mở file `demo_imitation_learning.ipynb` trong Jupyter hoặc VS Code và chạy từng cell.

Notebook sẽ:
1. Tạo training dataset nhỏ (3 samples)
2. Sinh trajectory data (state-action pairs)
3. Train Policy Network với Behavior Cloning
4. Test inference với iterative refinement
5. Visualize results
6. Tính score

**Thời gian chạy**: ~5-10 phút (CPU)

### 3. Hoặc dùng Python script

```python
from imitation_learning_baseline import create_baseline_estimator, evaluate_on_sample
from utils import make_training_dataset, score_submission

# 1. Tạo dataset
train_dataset = make_training_dataset(...)

# 2. Train baseline
policy, refiner = create_baseline_estimator(
    train_dataset=train_dataset,
    Lx=2.0,
    Ly=1.0,
    q_range=(0.5, 2.0),
    solver_kwargs={'Lx': 2.0, 'Ly': 1.0, 'nx': 100, 'ny': 50},
    n_trajectories_per_sample=5,
    n_steps_per_trajectory=10,
    num_epochs=30,
    device='cuda'  # or 'cpu'
)

# 3. Inference
candidates = evaluate_on_sample(
    sample=test_sample,
    refiner=refiner,
    Lx=2.0,
    Ly=1.0,
    q_range=(0.5, 2.0),
    n_initial_guesses=5
)
```

## 🏗️ Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                    TRAINING PHASE                         │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  1. Oracle tạo optimal actions từ true sources           │
│  2. Sinh trajectories: (State, Action) pairs             │
│  3. Train Policy Network với Behavior Cloning            │
│                                                           │
│     State (Residual Map)  ──→  Neural Net  ──→  Action   │
│                                                           │
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│                   INFERENCE PHASE                         │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  Start: Random guess                                      │
│     ↓                                                     │
│  ┌─────────────────── Loop ────────────────────┐        │
│  │                                              │        │
│  │  1. Compute residual map                    │        │
│  │  2. Policy predicts action                  │        │
│  │  3. Update guess                            │        │
│  │  4. Check convergence                       │        │
│  │                                              │        │
│  └──────────────────────────────────────────────┘        │
│     ↓                                                     │
│  Output: Refined source location                         │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

## ⚙️ Key Hyperparameters

### Data Generation:
- `n_trajectories_per_sample`: Số trajectories mỗi sample (default: 5)
  - Tăng → Nhiều data hơn, train tốt hơn
  - Trade-off: Tốn thời gian sinh data
  
- `n_steps_per_trajectory`: Số bước refinement mỗi trajectory (default: 10)
  - Tăng → Học được long-term refinement
  - Trade-off: Tốn thời gian

### Neural Network:
- `hidden_dims`: Architecture (default: [256, 256, 128])
  - Lớn hơn → Capacity cao hơn
  - Trade-off: Dễ overfit, train lâu hơn
  
- `batch_size`: (default: 32)
- `num_epochs`: (default: 50)
- `learning_rate`: (default: 1e-3)

### Oracle:
- `step_size`: Scale của mỗi bước di chuyển x, y (default: 0.1)
  - Nhỏ hơn → Refinement chậm, cẩn thận hơn
  - Lớn hơn → Refinement nhanh, có thể overshoot
  
- `q_step_size`: Scale của intensity adjustment (default: 0.1)

### Inference:
- `n_initial_guesses`: Số candidates sinh ra (default: 5)
  - Tăng → Nhiều cơ hội tìm được tốt hơn
  - Trade-off: Tốn thời gian inference
  
- `max_steps`: Max số bước refinement (default: 20)
- `convergence_threshold`: Ngưỡng dừng (default: 1e-4)

## 📊 Expected Performance

### Baseline (như demo):
```
Training: 3 samples → ~45 trajectories → ~5 phút (CPU)
Inference: ~1-2 giây/sample
Score: Tốt hơn random ~2-3x
```

### Scaled Up:
```
Training: 100 samples × 20 traj × 15 steps = 30k pairs → ~30 phút (GPU)
Inference: ~0.5-1 giây/sample  
Score: Cạnh tranh với Bayesian Optimization
```

### Optimized:
```
+ Better architecture (Attention/CNN)
+ Curriculum learning
+ Ensemble
→ Có thể đạt top leaderboard
```

## 🔧 Troubleshooting

### GPU out of memory?
```python
# Giảm batch_size
batch_size = 16  # thay vì 32

# Hoặc giảm model size
hidden_dims = [128, 128, 64]  # thay vì [256, 256, 128]
```

### Training quá lâu?
```python
# Giảm data generation
n_trajectories_per_sample = 3  # thay vì 5
n_steps_per_trajectory = 5     # thay vì 10

# Giảm epochs
num_epochs = 20  # thay vì 50
```

### Policy không converge?
```python
# Tăng learning rate
learning_rate = 1e-2  # thay vì 1e-3

# Hoặc tăng data
n_trajectories_per_sample = 10
n_steps_per_trajectory = 15
```

### Inference bị stuck?
```python
# Tăng exploration
n_initial_guesses = 10  # thử nhiều starting points hơn

# Adjust step size
oracle = ExpertOracle(step_size=0.15)  # lớn hơn để thoát local optima
```

## 🚀 Next Steps

1. **Run demo**: Chạy `demo_imitation_learning.ipynb` để hiểu workflow
2. **Scale up**: Tăng `n_trajectories_per_sample` và `num_samples`
3. **Tune hyperparams**: Thử các giá trị khác nhau
4. **Try improvements**: Xem `EVALUATION_IMITATION_LEARNING.md` section "Hướng Cải Thiện"
5. **Submit**: Tạo submission cho competition

## 📚 Documentation

- **Full evaluation**: `EVALUATION_IMITATION_LEARNING.md`
- **Code documentation**: Docstrings trong `imitation_learning_baseline.py`
- **Demo notebook**: `demo_imitation_learning.ipynb`

## ❓ Questions?

Đọc kỹ `EVALUATION_IMITATION_LEARNING.md` để hiểu:
- Tại sao phương pháp này hoạt động
- So sánh với các phương pháp khác
- Hướng cải thiện chi tiết
- Expected performance

## 🎓 Key Concepts

- **Imitation Learning**: Học từ expert demonstrations
- **Behavior Cloning**: Supervised learning trên (state, action) pairs
- **Iterative Refinement**: Sửa sai dần dần qua nhiều bước
- **Residual Map**: State representation (observed - simulated)
- **Oracle**: "Chuyên gia" tính optimal actions từ ground truth

---

**Good luck! 🚀**
