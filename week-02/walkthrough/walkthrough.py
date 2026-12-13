"""Reproduction-style walkthrough using the sample values in the assignment prompt.
The original Sheet 3 file was not attached, so this uses the prompt's explicit example.
"""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("WALKTHROUGH: sample paired data")
print("Study hours:", study_hours.tolist())
print("Quiz marks:", quiz_marks.tolist())
print(f"Mean study hours: {study_hours.mean():.4f}")
print(f"Median study hours: {np.median(study_hours):.4f}")
print(f"Population variance: {study_hours.var(ddof=0):.4f}")
print(f"Sample variance: {study_hours.var(ddof=1):.4f}")
print(f"Population standard deviation: {study_hours.std(ddof=0):.4f}")
print(f"Dot product: {np.dot(study_hours, quiz_marks):.4f}")
print(f"Covariance (population): {np.cov(study_hours, quiz_marks, ddof=0)[0,1]:.4f}")
print(f"Pearson correlation: {np.corrcoef(study_hours, quiz_marks)[0,1]:.4f}")
