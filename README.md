# Data Generation using Modelling and Simulation for Machine Learning

---

## What This Project Does

Instead of collecting expensive real-world mechanical measurements, this project uses a **physics-based simulator** to generate synthetic data and trains machine learning models on it. The simulator models a **forced spring-mass-damper system** — a second-order mechanical ODE used to study vibrations in bridges, vehicle suspensions, and buildings under dynamic loads.

1000 simulations are run with varied physical parameters using **Latin Hypercube Sampling**, and 10 regression models are benchmarked to predict the system's **peak displacement**.

---

## Simulation Tool

**SciPy `odeint`** — a numerical ODE solver from the [SciPy](https://scipy.org/) scientific computing library.

Listed under: [Wikipedia — List of Computer Simulation Software](https://en.wikipedia.org/wiki/List_of_computer_simulation_software)
Category: Scientific / Engineering Simulation. Pre-installed on Google Colab — no extra setup required.

---

## Physical Model — What Are We Simulating?

A **forced spring-mass-damper system**, governed by:

```
m·x''(t) + c·x'(t) + k·x(t) = F₀·sin(ω·t)
```

Converted into two coupled first-order ODEs for numerical solving:

```
dx/dt = v
dv/dt = [ F₀·sin(ω·t) − c·v − k·x ] / m
```

| Symbol | Meaning |
|---|---|
| `m` | Mass of the object (kg) |
| `c` | Viscous damping coefficient (N·s/m) |
| `k` | Spring stiffness (N/m) |
| `F₀` | External force amplitude (N) |
| `ω` | Forcing angular frequency (rad/s) |
| `x(t)` | Displacement over time (m) |

Real-world applications: car suspension systems, earthquake-resistant buildings, machine mounts, naval shock absorbers.

### Single Simulation Visualisation

Test run with m=5 kg, c=10 N·s/m, k=500 N/m, F₀=50 N, ω=5 rad/s:

![Single Simulation](spring%20mass%20damper.png)

The system oscillates at a stable amplitude — confirming the physics is correctly modelled. The velocity curve (right) is the time-derivative of displacement, as expected from Newton's second law.

---

## Step 3 — Simulation Parameters and Bounds

| Parameter | Lower Bound | Upper Bound | Unit | Physical Meaning |
|---|---|---|---|---|
| `mass` | 0.5 | 50.0 | kg | Mass of the vibrating object |
| `damping_coeff` | 0.5 | 80.0 | N·s/m | Viscous damping (resistance to motion) |
| `spring_stiffness` | 50.0 | 5000.0 | N/m | Spring constant (soft to very stiff) |
| `force_amplitude` | 1.0 | 200.0 | N | Amplitude of external sinusoidal force |
| `forcing_frequency` | 0.1 | 20.0 | rad/s | Angular frequency of applied force |
| `initial_displacement` | -0.5 | 0.5 | m | Starting position of the mass |
| `initial_velocity` | -2.0 | 2.0 | m/s | Starting velocity of the mass |
| `sim_duration` | 5.0 | 60.0 | s | Total simulation time |

---

## Step 4 & 5 — Data Generation (1000 Simulations)

**Sampling method:** Latin Hypercube Sampling (LHS) via `scipy.stats.qmc` — divides each parameter range into equal-probability intervals and samples once per interval, guaranteeing comprehensive coverage of the 8-dimensional parameter space.

Each simulation extracts 8 output features:

| Output Feature | Description |
|---|---|
| `peak_displacement` | Maximum absolute displacement (m) — **ML target** |
| `final_displacement` | Displacement at end of simulation |
| `max_velocity` | Maximum absolute velocity reached |
| `displacement_range` | Difference between max and min displacement |
| `mean_abs_disp` | Time-averaged absolute displacement |
| `natural_freq` | Undamped natural frequency = √(k/m) |
| `damping_ratio` | ζ = c / (2√(mk)) |
| `final_energy` | Total mechanical energy at final time step |

**Total dataset:** 1000 rows × 16 columns (8 inputs + 8 outputs) → saved as `smd_simulation_dataset.csv`

---

## Exploratory Data Analysis

### Distribution of Key Output Variables

![Distributions](Distribution%20of%20key%20output%20variables.png)

- **Peak Displacement** is right-skewed — most simulations produce 0.1–0.5 m, with rare resonance outliers reaching 4.0 m
- **Displacement Range** follows the same right-skewed pattern, peaking at 0.2–0.8 m
- **Damping Ratio (ζ)** is concentrated below 0.5 — the majority of systems are underdamped and oscillate
- **Final Mechanical Energy** is heavily concentrated near zero (>900 cases), with a few high-energy resonance events exceeding 1500 J

---

### Correlation Matrix

![Correlation Heatmap](correlation%20matrix.png)

Key correlations observed:

| Variable Pair | Correlation | Explanation |
|---|---|---|
| `peak_displacement` ↔ `displacement_range` | **+0.98** | Peak dominates the full displacement range |
| `mean_abs_disp` ↔ `displacement_range` | **+0.81** | Average tracks total range closely |
| `mean_abs_disp` ↔ `max_velocity` | **+0.75** | Larger oscillations = higher velocities |
| `natural_freq` ↔ `mass` | **-0.63** | ω₀ = √(k/m) — heavier mass → lower frequency |
| `damping_ratio` ↔ `mass` | **-0.41** | ζ = c/(2√(mk)) — heavier mass → lower ζ |
| All input pairs | **~0.00** | LHS ensures inputs are uncorrelated |

---

### Key Parameter Relationships

![Key Parameter Relationships](key%20parameter%20relationships.png)

- **peak_displacement vs spring_stiffness** — higher stiffness reduces displacement; outliers at low stiffness with high force show extreme resonance responses
- **natural_freq vs mass** — clear hyperbolic inverse curve, exactly matching ω₀ = √(k/m)
- **max_velocity vs force_amplitude** — positive trend with high scatter, showing force is important but not the sole driver
- **final_energy vs damping_ratio** — energy collapses sharply as ζ increases above 0.5; overdamped systems retain almost no energy

---

## Step 6 — ML Model Comparison

### Task

**Predict:** `peak_displacement` (maximum absolute displacement in metres) from the 8 input simulation parameters using an 80/20 train-test split.

### Models Evaluated

| # | Model | Type |
|---|---|---|
| 1 | Linear Regression | Linear |
| 2 | Ridge Regression | Linear (L2 regularised) |
| 3 | Lasso Regression | Linear (L1 regularised) |
| 4 | ElasticNet | Linear (L1 + L2) |
| 5 | K-Nearest Neighbors | Instance-based |
| 6 | Decision Tree | Tree-based |
| 7 | Random Forest | Ensemble (Bagging) |
| 8 | Gradient Boosting | Ensemble (Boosting) |
| 9 | AdaBoost | Ensemble (Boosting) |
| 10 | SVR (RBF Kernel) | Kernel-based |

### Evaluation Metrics

| Metric | What It Measures | Best Value |
|---|---|---|
| R² Score | Proportion of variance explained | 1.0 |
| MAE (m) | Average absolute prediction error in metres | 0 |
| RMSE (m) | Root mean squared error — penalises large errors | 0 |
| MAPE (%) | Scale-independent percentage error | 0% |
| CV R² mean | 5-fold cross-validation R² | 1.0 |
| Training Time | Time to fit the model | Lower = better |

---

## Results

### R² Score Comparison

![R2 Comparison](model%20comparison%20r2.png)

### Multi-Metric Comparison (R², RMSE, MAE, MAPE)

![Multi-Metric](r2%20score.png)

### Result Table

| Rank | Model | R² Score | RMSE (m) | MAE (m) | MAPE (%) |
|---|---|---|---|---|---|
| 🥇 1 | **SVR (RBF Kernel)** | **0.3797** | **~0.25** | ~0.10 | ~39% |
| 2 | Gradient Boosting | 0.3447 | ~0.26 | **~0.06** | **~17%** |
| 3 | Random Forest | 0.3019 | ~0.27 | ~0.06 | ~18% |
| 4 | Decision Tree | 0.2787 | ~0.27 | ~0.07 | ~21% |
| 5 | AdaBoost | 0.2544 | ~0.28 | ~0.10 | ~46% |
| 6 | K-Nearest Neighbors | 0.2362 | ~0.28 | ~0.11 | ~38% |
| 7 | Linear Regression | 0.0802 | ~0.31 | ~0.14 | ~57% |
| 8 | Ridge Regression | 0.0802 | ~0.31 | ~0.14 | ~57% |
| 9 | ElasticNet | 0.0782 | ~0.31 | ~0.14 | ~57% |
| 10 | Lasso Regression | 0.0781 | ~0.31 | ~0.14 | ~57% |

**🏆 Best Model: SVR (RBF Kernel) — R² = 0.3797, RMSE = 0.25 m**

---

### Actual vs Predicted — Best Model (SVR RBF Kernel)

![Actual vs Predicted](actual%20vs%20predicted.png)

- Points cluster well along the perfect prediction line for lower displacements (0–0.5 m) where most data lies
- At higher displacements (> 1.0 m), the model underpredicts — these rare resonance cases are hard to learn from limited data
- Residuals are mostly within ±0.5 m, with a few large outliers at extreme resonance cases

---

### 5-Fold Cross-Validation R² Distribution

![Cross Validation](cross%20validation.png)

- **Random Forest** and **Gradient Boosting** show the highest and most consistent CV R² (~0.5) — most reliable generalisers
- **SVR (RBF Kernel)** wins the test set but has high CV variance — one fold drops to R² ~ -0.5, showing sensitivity to the data split
- **Linear models** show stable but consistently low CV R² (~0.1) — they reliably underfit this nonlinear problem
- **Decision Tree** has extreme variance — overfits on some folds (R² ~ 0.6) but fails badly on others (R² ~ -2.8)

---

### Feature Importance (Random Forest)

![Feature Importance](feature%20importance.png)

| Rank | Feature | Importance | Physical Reason |
|---|---|---|---|
| 1 | `initial_displacement` | **~0.51** | Dominates early transient oscillation amplitude |
| 2 | `spring_stiffness` | **~0.24** | Controls natural frequency and steady-state response |
| 3 | `forcing_frequency` | **~0.08** | Drives resonance when close to natural frequency |
| 4 | `initial_velocity` | **~0.05** | Contributes to initial transient amplitude |
| 5 | `mass` | **~0.03** | Affects natural frequency indirectly |
| 6 | `force_amplitude` | **~0.03** | Scales steady-state forced response |
| 7 | `sim_duration` | **~0.03** | Determines how much transient has decayed |
| 8 | `damping_coeff` | **~0.02** | Least important — more effect on long-term decay |

**Key insight:** `initial_displacement` dominates (51%) because peak displacement is largely set by the starting condition before forced oscillation builds up. `spring_stiffness` is second (24%) as it sets the natural frequency and steady-state amplitude.

---

## Key Findings

1. **SVR (RBF Kernel) is the best model on the test set** (R²=0.38, RMSE=0.25 m) — the RBF kernel implicitly models nonlinear parameter relationships without explicit feature engineering.

2. **Gradient Boosting is the most practically useful** — while SVR wins on R², Gradient Boosting achieves the lowest MAE (0.06 m) and MAPE (17%), meaning its typical predictions are closest to ground truth.

3. **All R² values are modest (max 0.38)** — this reflects genuine physical difficulty. Peak displacement near resonance (when `forcing_frequency ≈ √(k/m)`) is extremely sensitive to small parameter changes, making it inherently hard to predict.

4. **Linear models fail entirely** (R²~0.08) — the resonance amplification is fundamentally nonlinear and cannot be captured by linear functions.

5. **`initial_displacement` is the dominant predictor** (51%) — the transient response from initial conditions often exceeds the steady-state forced response within the simulated time windows.

6. **Latin Hypercube Sampling** was essential — it ensured resonance conditions were adequately represented across the full parameter space.

---

## How to Run

1. Open `102317155_SMD_Simulation_ML.ipynb` in Google Colab
2. Click **Runtime → Run all**
3. All libraries are pre-installed — no setup needed
4. Dataset and all figures are saved automatically

---

**Roll No: 102317155**
