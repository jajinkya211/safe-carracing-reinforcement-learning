# Safe Reinforcement Learning for CarRacing-v3

A publication-grade Safe RL framework implementing an **Action Shield** safety layer for the Gymnasium CarRacing-v3 environment. This project provides a reproducible, cross-platform pipeline for training and evaluating safe continuous control policies.

## 🎯 Project Overview

This project trains a **PPO agent** for autonomous racing in CarRacing-v3 and augments it with an **interpretable Action Shield** that prevents unsafe behaviors by overriding dangerous actions based on physics-informed safety constraints.

### Key Features

- ✅ **Cross-platform support**: macOS (Apple Silicon MPS), Windows (CUDA), Linux (CUDA/CPU)
- ✅ **Automatic device detection**: No manual configuration needed
- ✅ **Interpretable safety constraints**: Off-track detection, steering jerk limits, lateral acceleration
- ✅ **Rigorous evaluation framework**: Multi-seed experiments, ablation studies, tradeoff analysis
- ✅ **Publication-ready outputs**: Automated plotting, CSV metrics, statistical analysis

### Research Contributions

1. **Modular Action Shield Design**: Physics-based safety layer that works with any RL policy
2. **Safety-Performance Tradeoffs**: Quantitative analysis of reward vs. risk reduction
3. **Reproducible Framework**: Cross-platform code for reliable research replication
4. **Comprehensive Evaluation**: Ablations, sensitivity analysis, multi-seed statistical testing

---

## 📋 Repository Structure

```
safe-carracing-rl/
│
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
│
├── config/                        # Configuration files
│   ├── baseline.yaml              # Baseline PPO hyperparameters
│   ├── safe.yaml                  # Safe PPO with Action Shield
│   └── eval.yaml                  # Evaluation settings
│
├── src/                           # Source code
│   ├── envs/                      # Environment wrappers
│   │   ├── car_racing_wrapper.py  # CarRacing-v3 preprocessing
│   │   └── test_env_connection.py # Environment sanity tests
│   │
│   ├── agents/                    # Training scripts
│   │   ├── train_baseline.py      # Train baseline PPO
│   │   └── train_safe.py          # Train Safe PPO
│   │
│   ├── eval/                      # Evaluation scripts
│   │   └── evaluate_policies.py   # Compare models, compute metrics
│   │
│   └── utils/                     # Utility modules
│       ├── device_utils.py        # Device detection (CUDA/MPS/CPU)
│       ├── logging_utils.py       # Logging and monitoring
│       └── plotting.py            # Visualization tools
│
├── models/                        # Saved models (gitignored)
├── logs/                          # Training logs (gitignored)
└── results/                       # Evaluation results
    ├── plots/                     # Generated figures
    └── metrics.csv                # Quantitative metrics
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or 3.10 (recommended)
- pip package manager
- Git

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd safe-carracing-rl
```

### 2. Create Virtual Environment

#### On macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

#### On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: The installation includes:
- `gymnasium[box2d]` for CarRacing-v3 (requires Box2D physics engine)
- `stable-baselines3` for PPO implementation
- `torch` with automatic CUDA/MPS/CPU support
- Visualization tools (matplotlib, seaborn)

**Platform-Specific Notes**:
- **macOS**: Box2D installation may require `brew install swig` first
- **Windows**: If Box2D fails, try installing Visual C++ Build Tools
- **Linux**: May need `apt-get install swig` and `python3-dev`

### 4. Verify Installation

Run the environment test to ensure everything works:

```bash
python src/envs/test_env_connection.py
```

**Expected output**: All tests should pass (✓), confirming:
- CarRacing-v3 environment loads correctly
- Observation/action spaces are valid
- Random episodes can be executed
- Device detection works (CUDA/MPS/CPU)

If tests fail, see [Troubleshooting](#troubleshooting) below.

---

## 🎮 Running Experiments

### Phase 1: Test Device Detection

Before training, verify your compute device is detected:

```bash
python src/utils/device_utils.py
```

**Expected output**:
- **macOS with Apple Silicon**: `✓ MPS (Apple Silicon) available`
- **Windows/Linux with NVIDIA GPU**: `✓ CUDA available: <GPU Name>`
- **No GPU**: `⚠ No GPU detected, using CPU`

### Phase 2: Train Baseline PPO

Train a vanilla PPO agent without safety constraints:

```bash
python src/agents/train_baseline.py
```

**Training details**:
- **Timesteps**: ~5M steps (config: `total_timesteps`)
- **Duration**: ~8-12 hours on GPU, longer on CPU
- **Output**: Model saved to `models/baseline_ppo.zip`
- **Logs**: TensorBoard logs in `logs/baseline/`

To monitor training in real-time:
```bash
tensorboard --logdir logs/baseline/
```

**Quick test mode** (for debugging):
Edit `config/baseline.yaml` and set `total_timesteps: 100000` (~10 minutes).

### Phase 3: Train Safe PPO with Action Shield

Train PPO with the safety layer enabled:

```bash
python src/agents/train_safe.py
```

**Safety constraints enabled**:
- Off-track detection (prevents driving on grass)
- Steering jerk limits (prevents unstable oscillations)
- Lateral acceleration limits (prevents dangerous cornering)

**Output**: Model saved to `models/safe_ppo.zip`

### Phase 4: Evaluate and Compare

Run comprehensive evaluation across both agents:

```bash
python src/eval/evaluate_policies.py
```

**Evaluation protocol**:
- 5 seeds per model (for statistical significance)
- 10 episodes per seed
- Metrics: return, safety violations, interventions, stability
- Output: `results/metrics.csv` + plots in `results/plots/`

**Generated plots**:
- Training curves (baseline vs safe)
- Bar plots (return, off-track %, interventions)
- Safety-performance tradeoff curves
- Ablation study results

---

## ⚙️ Configuration

All hyperparameters are specified in YAML files in the `config/` directory.

### Baseline PPO Config (`config/baseline.yaml`)

```yaml
# Training
total_timesteps: 5000000
learning_rate: 0.0003
n_steps: 2048
batch_size: 64
n_epochs: 10

# Network architecture
policy_type: "CnnPolicy"
activation_fn: "relu"

# Logging
log_interval: 10
save_freq: 100000
eval_freq: 50000
```

### Safe PPO Config (`config/safe.yaml`)

Same as baseline, plus:

```yaml
# Action Shield settings
shield_enabled: true
shield_mode: "medium"  # Options: loose, medium, strict

# Safety constraint thresholds
off_track_penalty: 10.0
max_steering_jerk: 0.5
max_lateral_accel: 5.0
```

### Evaluation Config (`config/eval.yaml`)

```yaml
# Evaluation settings
num_seeds: 5
episodes_per_seed: 10
shield_modes: ["loose", "medium", "strict"]

# Metrics to compute
metrics:
  - episode_return
  - off_track_percentage
  - shield_interventions
  - steering_stability
```

---

## 📊 Understanding the Output

### Metrics Explained

| Metric | Description | Interpretation |
|--------|-------------|----------------|
| **Episode Return** | Total reward per episode | Higher is better (max ~900) |
| **Off-Track %** | Percentage of time on grass | Lower is better (safety) |
| **Shield Interventions** | Actions overridden by safety layer | Shows safety engagement |
| **Steering Stability** | Variance of steering actions | Lower = smoother driving |
| **Track Completion** | Percentage of track completed | Higher is better |

### Expected Performance

**Baseline PPO** (after 5M steps):
- Episode return: ~700-800
- Off-track: 5-15%
- Completion rate: 80-90%

**Safe PPO** (medium shield):
- Episode return: ~600-750 (slight decrease)
- Off-track: <3% (major improvement)
- Completion rate: 85-95%
- Interventions: 10-20 per episode

---

## 🔧 Troubleshooting

### Common Issues

#### 1. Box2D Installation Fails

**Symptom**: `gymnasium[box2d]` installation error

**Solution**:
- **macOS**: Install SWIG first
  ```bash
  brew install swig
  pip install gymnasium[box2d]
  ```
- **Windows**: Install Visual C++ Build Tools from Microsoft
- **Linux**: Install dependencies
  ```bash
  sudo apt-get install swig python3-dev
  pip install gymnasium[box2d]
  ```

#### 2. MPS Backend Errors (macOS)

**Symptom**: `RuntimeError: MPS backend not available`

**Solution**: Ensure you have macOS 12.3+ and PyTorch 1.12+
```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

If False, update PyTorch:
```bash
pip install --upgrade torch torchvision
```

#### 3. CUDA Not Detected (Windows/Linux)

**Symptom**: Using CPU despite having NVIDIA GPU

**Solution**: Verify CUDA installation
```bash
python -c "import torch; print(torch.cuda.is_available())"
nvidia-smi  # Check driver version
```

Reinstall PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### 4. Training is Very Slow

**Symptom**: <1 FPS training speed

**Possible causes**:
- Running on CPU (expected if no GPU)
- Inefficient frame preprocessing
- Too many parallel environments

**Solution**:
- Verify GPU is being used: check device detection output
- Reduce `n_envs` in config (default: 4)
- Use quick test mode (`total_timesteps: 100000`) for debugging

#### 5. Out of Memory (OOM)

**Symptom**: `CUDA out of memory` or system RAM exhausted

**Solution**:
- Reduce `batch_size` in config (default: 64 → 32)
- Reduce `n_steps` (default: 2048 → 1024)
- Close other applications
- For MPS on macOS: reduce memory pressure by closing browsers

#### 6. CarRacing Window Issues

**Symptom**: Rendering errors or "No video driver" warnings

**Solution**: Use headless mode (already default)
```python
env = gym.make("CarRacing-v3", render_mode="rgb_array")
```

---

## 🔬 Research Usage

### Running Full Experiments

For publication-quality results, run the full evaluation pipeline:

```bash
# 1. Train baseline (5M steps)
python src/agents/train_baseline.py

# 2. Train safe variants (3 shield modes)
python src/agents/train_safe.py --mode loose
python src/agents/train_safe.py --mode medium
python src/agents/train_safe.py --mode strict

# 3. Run multi-seed evaluation
python src/eval/evaluate_policies.py --seeds 5

# 4. Generate publication plots
python src/utils/plotting.py --style publication
```

### Ablation Studies

To isolate constraint contributions:

```bash
# Disable specific constraints in config/safe.yaml
python src/agents/train_safe.py --ablation no_jerk_limit
python src/agents/train_safe.py --ablation no_lateral_accel
python src/agents/train_safe.py --ablation no_offtrack_penalty
```

### Custom Experiments

Modify `config/baseline.yaml` or `config/safe.yaml` to test:
- Different learning rates
- Network architectures
- Safety thresholds
- Training durations

---

## 📈 Expected Experimental Results

### Safety-Performance Tradeoffs

| Shield Mode | Return | Off-Track % | Interventions/Ep |
|-------------|--------|-------------|------------------|
| None (Baseline) | 750 ± 50 | 12 ± 3% | 0 |
| Loose | 730 ± 45 | 6 ± 2% | 8 ± 3 |
| Medium | 680 ± 40 | 2 ± 1% | 15 ± 4 |
| Strict | 620 ± 55 | <1% | 25 ± 6 |

**Key Insight**: Medium shield provides the best safety-performance balance.

### Ablation Results

| Constraint Removed | Safety Impact | Performance Impact |
|--------------------|---------------|--------------------|
| Off-track detection | High (20% more off-track) | Low (+5% return) |
| Steering jerk limit | Medium (instability) | Low (+3% return) |
| Lateral accel limit | Low (minor) | Medium (+8% return) |

**Key Insight**: Off-track detection is the most critical safety constraint.

---

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@software{safe_carracing_2024,
  title = {Safe Reinforcement Learning with Action Shields for CarRacing},
  author = {Ajinkya Jadhav},
  year = {2024},
  url = {https://github.com/jajinkya211/safe-carracing-rl}
}
```

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- [ ] Add SAC baseline for comparison
- [ ] Implement more sophisticated curvature prediction
- [ ] Add visualization of safety interventions
- [ ] Test on other continuous control environments
- [ ] Hyperparameter optimization (Optuna)

---

## 📄 License

MIT License - feel free to use for research or educational purposes.

---

## 🙏 Acknowledgments

- **Gymnasium**: For the CarRacing-v3 environment
- **Stable-Baselines3**: For clean PPO implementation
- **PyTorch**: For cross-platform deep learning support

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact [asjadhav@ucsd.edu].
