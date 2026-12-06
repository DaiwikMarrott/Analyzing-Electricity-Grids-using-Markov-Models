# Electricity Grid Anomaly Detection with Hidden Markov Models

Unsupervised intrusion detection for electricity time-series data. A Hidden Markov Model learns
what normal power consumption looks like, then flags data that the model finds unlikely.

This repository is a fork of the **CMPT 318 (Cybersecurity) term project, Fall 2024, Simon Fraser
University, Group 2**.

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

### Files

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
