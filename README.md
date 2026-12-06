# Electricity Grid Anomaly Detection with Hidden Markov Models

[![CI](https://github.com/DaiwikMarrott/Analyzing-Electricity-Grids-using-Markov-Models/actions/workflows/ci.yml/badge.svg)](https://github.com/DaiwikMarrott/Analyzing-Electricity-Grids-using-Markov-Models/actions/workflows/ci.yml)

Unsupervised intrusion detection for electricity time-series data. A Hidden Markov Model learns
what normal power consumption looks like, then flags data that the model finds unlikely.

**[Results dashboard →](https://daiwikmarrott.github.io/Analyzing-Electricity-Grids-using-Markov-Models/)**

This repository is a fork of the **CMPT 318 (Cybersecurity) term project, Fall 2024, Simon Fraser
University, Group 2**. The original R code is unchanged (see [Original project](#original-project-fall-2024-r)).
In December 2026 a Python version was added: `gridhmm`, a Gaussian HMM written from scratch in
NumPy, with a pandas data pipeline, an evaluation of four kinds of attack against three baselines,
and a Matplotlib/Seaborn dashboard.

## Results

Test set: 44 unseen Fridays (06:00–09:00) in 2009. In each trial, half the days get a synthetic
false-data attack. Numbers are means over 30 random trials. Thresholds were set on clean
training-period days only (target false-alarm rate 5%), and **the test days were never used to tune
anything**.

| Attack (size) | HMM | Seasonal z-score | z-score | Stuck-sensor rule | HMM + stuck sensor |
|---|---|---|---|---|---|
| Spike: 5 single minutes (3 sd) | **0.77** | 0.72 | 0.73 | 0.48 | **0.77** |
| Spike: 5 single minutes (4 sd) | **0.96** | 0.88 | 0.89 | 0.51 | **0.96** |
| Level shift, 30 min (3 sd) | 0.88 | 0.86 | **0.91** | 0.51 | 0.88 |
| Freeze, 30 min (stuck meter) | 0.47 | 0.48 | 0.49 | **1.00** | **1.00** |
| Replay, 30 min (looped data) | 0.54 | 0.49 | 0.49 | 0.49 | 0.54 |

*Day-level ROC-AUC (0.5 = chance). Full metrics (precision, recall, F1, false-positive rate,
minute-level localization) are in the dashboard and `results/metrics.json`.*

What the numbers say:

- **Spikes:** the HMM is the strongest detector. It scores each minute by how surprising it is
  given the rest of the morning, −log p(xₜ | x₁…xₜ₋₁), not by how far it is from a fixed mean.
- **Level shifts:** a plain z-score is slightly better. The HMM explains a sustained jump as the
  household moving into a high-consumption state (switching an appliance on), so it is less
  surprised. The dashboard shows a case where this happens.
- **Freeze:** frozen readings are individually normal, so no likelihood model can catch them.
  Active power is recorded to the watt and in the training windows never repeats for more than 9
  minutes in a row, so a run-length rule catches every 30-minute freeze with no false alarms on
  clean days.
- **Replay:** nothing beats chance. Looped data is real data. Catching it needs evidence from
  outside the readings themselves, such as signed timestamps, a second meter or network logs.
- **False alarms:** on clean 2009 days the combined detector alarms on 2.3% of days (target 5%).

## What changed from the 2024 version

| Problem in 2024 | Fix |
|---|---|
| Scaler and z-score filter fitted on all three years, test period included | Fitted on training rows only; outliers excluded from the statistics, never deleted |
| 10- and 12-state models collapsed onto repeated values (positive log-likelihoods) | Variance floor in Baum-Welch (an exact constrained M-step, so EM stays monotone) |
| One yes/no decision for the whole test set, from a single seed | Day- and minute-level scores, 30 trials per setting, AUC / precision / recall / F1 / FPR |
| Injection multiplied *standardized* values (no effect near the mean, wrong sign below it) | Additive attacks in training-sd units, plus freeze and replay attacks |
| State count chosen by BIC | BIC still prefers the most states (it rewards the point masses: 27.5% of reactive-power readings are exactly 0), so K is chosen by validation detection AUC (K=4); BIC's choice (K=12) is reported alongside |
| Threshold from a single deviation | 5-fold out-of-fold scores on all 110 training-period windows |

Re-running the 2024 injection (1/2/3% of points × U(2, 5)) through the calibrated detector flags
4.5% / 11% / 25% of test days, against 2.3% with no injection.

## How it is checked

- **Against R:** `r/crosscheck.R` loads the NumPy model's parameters into an identical depmixS4
  model. The log-likelihoods on the training windows agree to **1.6 × 10⁻¹¹**. CI runs this on
  every push.
- **Against the 2024 report:** the PCA reproduces Table 2 of the report (36.79% / 17.88% / 13.91%
  … of the variance, 68.57% for three components).
- **Against references:** the forward pass and Viterbi are checked against brute-force enumeration
  of every state path, scores against `hmmlearn` with identical parameters, and AUC and average
  precision against scikit-learn. Baum-Welch is tested for monotonicity and parameter recovery on
  simulated data.

## Speed

Each pair does the same work and the outputs are checked to be equal (M-series Mac, best of 3 runs).

| Step | Before | After | Speed-up |
|---|---|---|---|
| Load 1.56M rows | 1.78 s (parse CSV) | 20 ms (Parquet cache) | 91× |
| Cut 154 daily windows | 68 ms (per-day loop) | 24 ms (mask + reshape) | 2.9× |
| Score 154 windows | 199 ms (one at a time) | 8 ms (batched forward pass) | 24× |
| Fit a 6-state HMM on 90 windows | 6.87 s (depmixS4, 62 iterations) | 0.59 s (NumPy, 27 iterations) | 11.6× (5.0× per iteration) |

The full experiment (8 model sizes × 5 restarts, 24 attack settings × 30 trials) runs in about 80
seconds.

## Run it

```bash
make install          # venv + pip install -e ".[dev]"
make test             # unit tests on synthetic data
make run              # full experiment -> results/metrics.json, results/trials.csv
make bench            # results/benchmark.json
make dashboard        # docs/index.html
make crosscheck       # needs R with depmixS4
```

Or call `python -m gridhmm run | dashboard | export-r` directly. `python -m gridhmm run --quick`
runs a small version in a couple of seconds.

| Path | Contents |
|---|---|
| `src/gridhmm/data.py` | pandas/NumPy loading, Parquet cache, train-only scaling, daily windows |
| `src/gridhmm/features.py` | PCA (NumPy SVD) and feature ranking |
| `src/gridhmm/hmm.py` | Gaussian HMM: log-space forward-backward, Baum-Welch, Viterbi, BIC |
| `src/gridhmm/select.py` | State-count grid |
| `src/gridhmm/detect.py` | Attack injection, HMM / z-score / stuck-sensor detectors, calibration |
| `src/gridhmm/metrics.py` | ROC-AUC, average precision, P/R/F1, event recall and delay |
| `src/gridhmm/evaluate.py` | The experiment end to end |
| `src/gridhmm/dashboard.py` | Matplotlib/Seaborn figures and the HTML dashboard |
| `r/crosscheck.R` | depmixS4 cross-check |
| `scripts/benchmark.py` | Speed measurements |
| `tests/` | 31 tests; `-m slow` runs the ones that need the real data |

## Original project (Fall 2024, R)

**Team:** Sanchit Jain, Priyansh Sarvaiya, Daiwik Marrott and Luvveer Singh Lamba. The upstream
repository is [Priyanshsarvaiya/Analyzing-Electricity-Grids-using-Markov-Models](https://github.com/Priyanshsarvaiya/Analyzing-Electricity-Grids-using-Markov-Models).

The original pipeline is written entirely in **R**:

| Step | What it does |
|---|---|
| Data | Minute-by-minute household power readings, Dec 2006 – Dec 2009 (1,556,444 rows, 7 numeric features), in `TermProjectData.txt` |
| Cleaning | Linear interpolation of missing values, z-score outlier removal (\|z\| > 3), standardization |
| Features | PCA on the training data picks `Global_active_power`, `Global_reactive_power` and `Sub_metering_3` |
| Window | Friday 06:00–09:00. Train on Dec 2006 – Jan 2009 (110 Fridays), test on the 44 Fridays after |
| Model | Multivariate Gaussian HMMs fitted with [`depmixS4`](https://cran.r-project.org/package=depmixS4) for 4, 6, 8, 10 and 12 states; the 6-state model was chosen using log-likelihood and BIC |
| Detection | A log-likelihood threshold derived from 10 test subsets, then checked against synthetic spikes injected into 1%, 2% and 3% of the test points |
| Plots | `ggplot2` |

| File | Author | Contents |
|---|---|---|
| `Group2_TermProjectFinal.R` | Team | Final submitted pipeline |
| `priyansh_code.R`, `Daiwik_code.R`, `luvveer_code.R`, `Sanchit.R` | Each member | Individual working versions |
| `Daiwik_output.txt` | Daiwik | Console output of the run used for the report |
| `docs/CMPT318_Report.md` (+ `.pdf`, `.docx`, `.html`) | Team | Full written report |
| `Group2_CMPT 318 - Term Presentation.*` | Team | Slides |

### Known limitations of the 2024 version

These came out of re-reading the code in 2026. The report numbers are left as they were submitted.

1. **The 10- and 12-state models are degenerate.** They report *positive* log-likelihoods
   (+78,559 and +53,299 in `Daiwik_output.txt`). `Sub_metering_3` only takes 32 integer values, so a
   state can collapse onto a single value with near-zero variance and an unbounded density. Their
   BIC values therefore cannot be compared with the 4–8 state models.
2. **The test data leaks into preprocessing.** Scaling and z-score filtering were fitted on all three
   years, test period included. The filtering also removed 7.3% of test-period rows (32,519 minutes), and
   those extreme readings are exactly what a detector is supposed to catch.
3. **Detection is one yes/no decision per injection level** for the whole 44-week test set, from a
   single random seed. There is no false-positive rate, no way to tell *which* day or minute is
   anomalous, and no estimate of how sensitive the detector is.
4. **The injection multiplies standardized values** by 2–5×. A reading near the mean (z ≈ 0) barely
   changes, and a below-average reading (z < 0) gets pushed further *down* instead of up.
5. **The threshold mixes units.** It adds the maximum subset deviation to the training
   log-likelihood, then compares the result with an absolute *difference*.

## License and data

The data is a course-provided extract of the UCI *Individual Household Electric Power Consumption*
dataset. Coursework materials belong to their authors.
