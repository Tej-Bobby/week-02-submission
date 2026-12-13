"""Week 02 independent mini-lab: study-time statistics and gradient descent."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(exist_ok=True)

# Eight self-created synthetic paired observations (hours, quiz marks).
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])
vector_a = np.array([1, 2, 3])
vector_b = np.array([4, 5, 6])

def describe(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std_dev": float(np.std(values, ddof=0)),
        "sample_std_dev": float(np.std(values, ddof=1)),
    }

def gradient_descent(x, y, learning_rate, iterations=500):
    # Standardize x to keep both tested learning rates stable.
    x_scaled = (x - x.mean()) / x.std()
    X = np.column_stack((np.ones(len(x_scaled)), x_scaled))
    weights = np.zeros(2)
    losses = []
    for _ in range(iterations):
        predictions = X @ weights
        error = predictions - y
        loss = np.mean(error ** 2) / 2
        losses.append(float(loss))
        gradient = (X.T @ error) / len(y)
        weights -= learning_rate * gradient
    return weights, losses

baseline = describe(study_hours)
outlier_hours = study_hours.copy()
outlier_hours[-1] = 25.0
outlier_stats = describe(outlier_hours)

dot = float(np.dot(vector_a, vector_b))
cov_pop = float(np.cov(study_hours, quiz_marks, ddof=0)[0, 1])
corr = float(np.corrcoef(study_hours, quiz_marks)[0, 1])

results = []
loss_curves = {}
for rate in (0.01, 0.1):
    weights, losses = gradient_descent(study_hours, quiz_marks, rate)
    loss_curves[rate] = losses
    results.append((rate, losses[0], losses[-1], weights.tolist()))

# Loss plot.
plt.figure(figsize=(8, 5))
for rate, losses in loss_curves.items():
    plt.plot(range(1, len(losses) + 1), losses, label=f"learning rate = {rate}")
plt.xlabel("Iteration")
plt.ylabel("Half mean squared error")
plt.title("Gradient Descent: Loss vs Iteration")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
plt.close()

lines = []
lines.append("WEEK 02 - INDEPENDENT PRACTICAL OUTPUT")
lines.append("=" * 45)
lines.append(f"Study hours: {study_hours.tolist()}")
lines.append(f"Quiz marks:  {quiz_marks.tolist()}")
lines.append("")
lines.append("Study-hours descriptive statistics:")
for key, value in baseline.items():
    lines.append(f"  {key}: {value:.6f}")
lines.append("")
lines.append(f"Dot product [1,2,3] · [4,5,6] = {dot:.6f}")
lines.append(f"Population covariance (hours, marks) = {cov_pop:.6f}")
lines.append(f"Pearson correlation = {corr:.6f}")
lines.append("")
lines.append("Gradient descent (500 iterations, standardized study hours):")
for rate, initial, final, weights in results:
    lines.append(f"  rate={rate}: initial loss={initial:.6f}, final loss={final:.6f}, weights={weights}")
lines.append("")
lines.append("Outlier test: replace 5.0 study hours with 25.0")
for key in baseline:
    lines.append(f"  {key}: {baseline[key]:.6f} -> {outlier_stats[key]:.6f}")
lines.append("")
constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
constant_std = float(constant.std())
lines.append(f"Constant-vector test: {constant.tolist()}")
lines.append(f"  standard deviation = {constant_std:.6f}")
if constant_std == 0:
    lines.append("  Correlation involving this constant vector is undefined (division by zero); return NaN rather than divide.")
lines.append("")
lines.append("Observation:")
lines.append("  The 0.1 learning rate reduces loss faster than 0.01 on this standardized input.")
lines.append("  The 25-hour outlier pulls the mean and variance upward, while the median changes much less.")
lines.append("  Correlation is positive here, but it describes association only and does not establish causation.")
(OUT / "actual_output.txt").write_text("\n".join(lines) + "\\n", encoding="utf-8")
print("\n".join(lines))
