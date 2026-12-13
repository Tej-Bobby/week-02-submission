# Week 02 – Mathematics & Statistics for Machine Learning

## Contents
- `walkthrough/`: a separate walkthrough reproduction using the sample paired values explicitly included in the assignment prompt.
- `independent_task/`: the independent practical implementation.
- `outputs/actual_output.txt`: captured numerical output from running the independent task.
- `outputs/loss_vs_iteration.png`: loss against iteration for learning rates 0.01 and 0.1.

## Requirements
- Python 3.9+
- NumPy
- Matplotlib

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run
From this `week-02` directory:
```bash
python walkthrough/walkthrough.py
python independent_task/main.py
```
The independent script writes its actual output to `outputs/actual_output.txt` and generates `outputs/loss_vs_iteration.png`.

## Data provenance
Both lists are self-created synthetic data, using the eight-row example supplied in the assignment prompt; no external dataset or file is used. The walkthrough uses the prompt's sample values unchanged. The independent task starts with the same eight observations and performs the specified outlier replacement (5.0 → 25.0).

## Calculation notes
For study hours \(x\):
- Mean: \(\bar{x} = \sum x_i/n\)
- Median: middle value(s) after sorting
- Population variance: \(\sum (x_i-\bar{x})^2/n\) (`ddof=0`)
- Sample variance: \(\sum (x_i-\bar{x})^2/(n-1)\) (`ddof=1`)
- Standard deviation: square root of the corresponding variance
- Dot product: \(\sum a_i b_i\)
- Population covariance: \(\sum (x_i-\bar{x})(y_i-\bar{y})/n\)
- Pearson correlation: covariance divided by the product of population standard deviations.

The report states both population and sample variance/standard deviation explicitly. The gradient-descent model is a simple linear regression trained with half mean squared error. Study hours are standardized before optimization so both requested learning rates can be compared on a stable scale.

## Key observations
1. On standardized input, learning rate 0.1 converges faster than 0.01 over the same 500 iterations.
2. Replacing 5 study hours with 25 raises the mean and variance substantially; the median is less sensitive to this extreme value.
3. Study hours and marks have a positive sample association in this synthetic example. Correlation does not prove that additional study time caused higher marks.

## Constant-vector edge case
A constant vector has zero standard deviation. Pearson correlation with it is undefined because the denominator is zero. The correct handling is to report `NaN`/undefined, not divide by zero.

## Sheet 3 note
The actual Sheet 3 document/code was not attached or found among the available files in this chat. Therefore, `walkthrough/` reproduces the walkthrough-style calculations with the exact sample inputs stated in the assignment prompt; it should be checked against Sheet 3 if your instructor supplied additional code or different inputs.

## Reproducibility
The scripts use fixed input arrays and no randomness. Outputs are deterministic for the listed dependencies.
