# Rossiter–McLaughlin effect in radial-velocity fits

When a planet transits its star, it blocks part of the rotating stellar disc and distorts the star's measured radial velocity (RV). This is the Rossiter–McLaughlin (RM) effect. This project simulates RV observations of a transiting hot Jupiter and uses MCMC to test what happens to the fitted orbit when the RM effect is, or is not, included in the data and in the model.

## Contents

| File | What it is |
|---|---|
| [`rm_bias_study.ipynb`](rm_bias_study.ipynb) | The main study: the four simulation + fit cases (see below), a noise-free check of case 2, and the results |
| [`rm_model.py`](rm_model.py) | Keplerian RV model, RM anomaly, likelihood / prior, and the fitting pipeline used by the notebook |
| [`radial_velocity_method.py`](radial_velocity_method.py) | Warm-up script: the RV curve of an eccentric binary orbit and how it changes with each orbital parameter |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## The study

| Case | Simulated data | Fitted model |
|---|---|---|
| 1 | Keplerian + RM | Keplerian + RM |
| 2 | Keplerian + RM | Keplerian only |
| 3 | Keplerian only | Keplerian + RM |
| 4 | Keplerian only | Keplerian only |

All four cases use the same random seed, so cases 1 and 2 fit the same data set, and so do cases 3 and 4. Each pair differs only in the fitted model.

**Simulated system.** P = 2.22 d, K = 200 m/s, e = 0.02, ϖ = 90°, T_p = 0; inclination 86.1°; a = 6.67, R_s = 0.73, R_p = 0.1105 (one common length unit). In the RM cases the true spin–orbit angle is λ = −1.4° and v sin i = 2700 m/s. 50 observation times are drawn at random over one orbit, with 0.01 m/s measurement errors plus 0.02 m/s white-noise jitter.

**Model.**
- Kepler's equation is solved by Newton–Raphson.
- The RM velocity anomaly uses the analytic formulae of Ohta, Taruya & Suto (2005) without limb darkening, covering both partial and full transit.
- The likelihood is Gaussian, with the jitter fitted as log f.

**Fit.**
- `scipy.optimize.differential_evolution` finds a maximum-likelihood starting point.
- `emcee` then samples the posterior under a flat prior box: 64 walkers, 5000 burn-in steps and 20000 sampling steps.
- Each case reports a table of medians with 95% ranges, a corner plot, and the median-parameter fit over the data.
- A final check refits the case 2 observation times by least squares, with and without noise, to tell a real bias from a chance effect of the noise.

## Results

**Leaving the RM effect out of the model biases the fitted orbit, and the fit hides it.**

| Case | Fitted jitter f | Outcome (95% ranges) |
|---|---|---|
| 1 | 0.014 m/s | Orbit recovered; λ = −1.42° ± 0.06° (true −1.4°), v sin i = 2699 ± 4 m/s (true 2700) |
| 2 | 4.2 m/s | Orbit shifted, but the ranges are 130–240 times wider than in case 1 and still include the true values |
| 3 | 0.014 m/s | Same orbit as case 4; v sin i = −0.2 ± 3.3 m/s; λ unconstrained |
| 4 | 0.014 m/s | Orbit recovered |

- **Ignoring the RM effect (case 2).** Three of the 50 observations fall inside the transit, where the RM anomaly is 11–22 m/s. The Keplerian-only model absorbs it into the jitter, which rises from 0.014 to 4.2 m/s. The best-fit orbit moves by many times the case 1 uncertainties (K by 0.15 m/s, against ±0.008 m/s in case 1), but the error bars grow even more, so the true values still fall inside them. A fit to the same observation times with no noise at all gives the same shifted orbit, so the shift comes from the RM signal, not from the noise. The only sign of trouble is the jitter: 4.2 m/s, against 0.02 m/s of simulated noise.
- **Fitting RM parameters when there is no RM signal (case 3)** does no harm: the orbit matches case 4.
- **The fitted jitter is below the simulated 0.02 m/s** in cases 1, 3 and 4 because the noise drawn with this seed happens to scatter about 22% less than intended. All four cases share that noise draw.

The notebook's Results section gives the full numbers.

## Running

```bash
pip install -r requirements.txt
jupyter notebook rm_bias_study.ipynb     # full run: roughly 15–20 min on one CPU core
python radial_velocity_method.py         # opens 8 figures
```

## Notes and limitations

- **No limb darkening** is included in the RM model.
- **The simulated noise is very small** (centimetres per second), far below the metres-per-second precision of real spectrographs. The comparison is therefore about model mismatch, not about whether the RM signal is detectable at realistic precision.
- **The search bounds and priors are narrow boxes** around the true values. This is a controlled test, not a blind fit. The one exception is the jitter in case 2: its upper limit is raised to about 20 m/s so that it can absorb the unmodelled RM signal.
- **In case 2 the ranges for e and ϖ are partly set by their prior boxes.** The posterior for e fills its whole box (0.014–0.026) and is cut off at both ends, and ϖ reaches its limits in the tails.
- **Each case uses a single noise realisation and a single set of observation times.** How far the case 2 orbit is pulled depends on which parts of the transit happen to be observed.

## References

- Rossiter, R. A. 1924, *ApJ*, 60, 15
- McLaughlin, D. B. 1924, *ApJ*, 60, 22
- Ohta, Y., Taruya, A., & Suto, Y. 2005, *ApJ*, 622, 1118
- Foreman-Mackey, D., Hogg, D. W., Lang, D., & Goodman, J. 2013, *PASP*, 125, 306 (`emcee`)
- Foreman-Mackey, D. 2016, *JOSS*, 1, 24 (`corner`)
