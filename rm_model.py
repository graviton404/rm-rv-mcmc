"""Keplerian radial-velocity model with the Rossiter-McLaughlin (RM) anomaly,
and the fitting pipeline used in rm_bias_study.ipynb.

The RM velocity anomaly follows Ohta, Taruya & Suto (2005, ApJ 622, 1118)
without limb darkening. Velocities are in m/s, times in days, angles in
radians; a, R_s and R_p only need to share one length unit.
"""
import numpy as np
import matplotlib.pyplot as plt
import emcee
import corner
from scipy.optimize import differential_evolution


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def newtonRaphson(M, e, error=1e-6, max_iter=100):
    """Solve Kepler's equation E - e sin(E) = M for the eccentric anomaly E."""
    E = M
    for _ in range(max_iter):
        delta = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= delta
        if abs(delta) <= error:
            break
    return E


def radial_velocity_model(t, P, K, e, warpi, Tp):
    """Keplerian radial velocity and true anomaly f at times t."""
    M = 2 * np.pi * (t - Tp) / P  # mean anomaly
    E = np.array([newtonRaphson(Mi, e) for Mi in M])
    f = 2 * np.arctan(np.sqrt((1 + e) / (1 - e)) * np.tan(E / 2))  # true anomaly
    vr = K * (np.sin(f + warpi) + e * np.sin(warpi))
    return vr, f


def compute_delta(f, a, lambda_rad, vsini, warpi, i, R_s, R_p):
    """RM velocity anomaly at true anomalies f (Ohta et al. 2005, no limb darkening).

    lambda_rad is the projected spin-orbit angle, vsini the projected stellar
    rotation speed, i the orbital inclination, R_s / R_p the stellar /
    planetary radius and a the orbital semi-major axis.
    """
    delta = []
    gamma = R_p / R_s
    for f_j in f:
        # planet position in the sky-projected frame of Ohta et al.
        x_p = a * ((-np.cos(lambda_rad) * np.sin(f_j + warpi))
                   - (np.sin(lambda_rad) * np.cos(i) * np.cos(f_j + warpi)))
        z_p = a * (np.sin(lambda_rad) * np.sin(f_j + warpi)
                   - (np.cos(lambda_rad) * np.cos(i) * np.cos(f_j + warpi)))
        y_p = a * (np.sin(i) * np.cos(f_j + warpi))
        r = np.sqrt(x_p**2 + z_p**2)
        n_p = (r / R_s) - 1

        if y_p > 0 and R_s - R_p < r < R_s + R_p:
            # partial transit (ingress / egress)
            x0 = 1 - ((gamma**2 - n_p**2) / (2 * (1 + n_p)))
            z0 = np.sqrt(1 - x0**2)
            zeta = 1 + n_p - x0
            arg_arccos = np.clip(zeta / gamma, -1.0, 1.0)  # keep arccos in its domain
            numerator = (-z0 * zeta) + (gamma**2 * np.arccos(arg_arccos))
            denominator = (np.pi - np.arcsin(z0) + ((1 + n_p) * z0)
                           - (gamma**2 * np.arccos(arg_arccos)))
            xtra = 0.0 if denominator == 0 else numerator / denominator
            delta_v = vsini * x_p * xtra / R_s
        elif y_p > 0 and r < R_s - R_p:
            # complete transit
            delta_v = vsini * x_p * (gamma**2) / (R_s * (1 - gamma**2))
        else:
            delta_v = 0
        delta.append(float(delta_v))
    return np.array(delta)


def model_rv(params, geometry):
    """Total RV for a parameter list: [P, K, e, warpi, Tp] (Keplerian only)
    or [P, K, e, warpi, Tp, lambda, vsini] (Keplerian + RM)."""
    def curve(t):
        vr, f = radial_velocity_model(t, *params[:5])
        if len(params) == 7:
            lambda_rad, vsini = params[5], params[6]
            vr = vr + compute_delta(f, geometry["a"], lambda_rad, vsini, params[3],
                                    geometry["i"], geometry["R_s"], geometry["R_p"])
        return vr
    return curve


# ---------------------------------------------------------------------------
# Likelihood, prior, posterior
# ---------------------------------------------------------------------------

def log_likelihood(theta, t, v_obs, v_err, geometry, fit_rm):
    """Gaussian likelihood with an extra white-noise jitter term f = exp(log_f)."""
    if fit_rm:
        P, K, e, warpi, Tp, lambda_rad, vsini, log_f = theta
    else:
        P, K, e, warpi, Tp, log_f = theta
    if not (0 <= e < 1):
        return -np.inf
    vr, f = radial_velocity_model(t, P, K, e, warpi, Tp)
    model = vr
    if fit_rm:
        model = vr + compute_delta(f, geometry["a"], lambda_rad, vsini, warpi,
                                   geometry["i"], geometry["R_s"], geometry["R_p"])
    f_jitter = np.exp(log_f)
    sigma2 = v_err**2 + f_jitter**2
    return -0.5 * np.sum((v_obs - model) ** 2 / sigma2 + np.log(2 * np.pi * sigma2))


def log_prior(theta, prior):
    """Flat prior inside the box `prior` = [(low, high), ...]."""
    for value, (low, high) in zip(theta, prior):
        if not (low < value < high):
            return -np.inf
    return 0.0


def log_posterior(theta, t, v_obs, v_err, geometry, fit_rm, prior):
    lp = log_prior(theta, prior)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, t, v_obs, v_err, geometry, fit_rm)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _fmt(value, decimals):
    """`value` with `decimals` decimal places, printing 0 rather than -0."""
    text = f"{value:.{decimals}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def _summary(x):
    """Median of samples `x` with its 95% interval, as strings that show the
    smaller error bar to two significant figures. Returns
    (median, plus, minus, decimals)."""
    lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
    err = min(med - lo, hi - med)
    decimals = 3 if not err > 0 else max(0, 1 - int(np.floor(np.log10(err))))
    return _fmt(med, decimals), f"{hi - med:.{decimals}f}", f"{med - lo:.{decimals}f}", decimals


# ---------------------------------------------------------------------------
# One simulation + fit
# ---------------------------------------------------------------------------

def run_case(true_params, fit_rm, bounds, prior, geometry, t_grid, seed,
             n_obs=50, v_err=0.01, f_true=0.02,
             nwalkers=64, n_burn=5000, n_steps=20000, discard=500,
             de_maxiter=1000):
    """Simulate one RV data set, fit it, and show the results.

    true_params : [P, K, e, warpi, Tp] (simulate without RM) or
                  [P, K, e, warpi, Tp, lambda, vsini] (simulate with RM).
    fit_rm      : whether the fitted model includes the RM anomaly.
    bounds      : search box for the differential-evolution starting point.
    prior       : flat prior box for the MCMC.
    """
    from IPython.display import display, Markdown

    # --- simulated observations --------------------------------------------
    data_rng = np.random.default_rng(seed)
    t_obs = np.sort(data_rng.choice(t_grid, size=n_obs, replace=False))
    v_true = model_rv(true_params, geometry)(t_obs)
    v_err = np.full(len(t_obs), v_err)
    v_noise = data_rng.normal(0, np.sqrt(v_err**2 + f_true**2))
    v_obs = v_true + v_noise

    # --- starting point: maximum likelihood by differential evolution -------
    args = (t_obs, v_obs, v_err, geometry, fit_rm)
    result = differential_evolution(
        func=lambda theta: -log_likelihood(theta, *args),
        bounds=bounds,
        strategy="best1bin",
        popsize=30,
        tol=1e-8,
        polish=True,
        maxiter=de_maxiter,
        rng=np.random.default_rng(seed + 1),
    )

    names = ["P", "K", "e", "warpi", "Tp"]
    symbols = [r"$P$", r"$K$", r"$e$", r"$\varpi$", r"$T_p$"]
    units = ["d", "m/s", "", "rad", "d"]
    if fit_rm:
        names += ["lambda", "vsini"]
        symbols += [r"$\lambda$", r"$v \sin i$"]
        units += ["rad", "m/s"]
    names += ["log f"]
    symbols += [r"$\log f$"]
    units += [""]
    labels = [f"{s} ({u})" if u else s for s, u in zip(symbols, units)]

    if not result.success:
        print("Optimization failed:", result.message)
    else:
        print("Starting point (maximum likelihood from differential evolution):")
        for name, value in zip(names, result.x):
            print(f"  {name:<7}{value:.6g}")

    # --- MCMC ----------------------------------------------------------------
    ndim = len(names)
    fit_rng = np.random.default_rng(seed + 2)
    pos = result.x + 1e-4 * fit_rng.standard_normal((nwalkers, ndim))
    # The starting point can sit on the edge of the prior box (e.g. lambda in case 3);
    # reflect any walker that lands outside back inside, so every walker starts with
    # a finite log-probability.
    low, high = np.array(prior, dtype=float).T
    pos = np.where(pos <= low, 2 * low - pos, pos)
    pos = np.where(pos >= high, 2 * high - pos, pos)
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_posterior,
                                    args=(*args, prior))
    sampler.random_state = np.random.RandomState(seed + 3).get_state()

    print("Running burn-in...")
    pos, prob, state = sampler.run_mcmc(pos, n_burn, progress=True)
    sampler.reset()
    print("Running main sampling...")
    sampler.run_mcmc(pos, n_steps, progress=True)
    samples = sampler.get_chain(discard=discard, thin=1, flat=True)
    tau = sampler.get_autocorr_time(quiet=True)  # warns instead of failing on short chains
    print("Autocorrelation times (steps): "
          + ", ".join(f"{name} {t:.0f}" for name, t in zip(names, tau)))
    print(f"Each chain has {n_steps} steps, {n_steps / np.max(tau):.0f} times the longest "
          "autocorrelation time.")

    # --- corner plot and 95% intervals ---------------------------------------
    truths = (list(true_params) if fit_rm else list(true_params[:5])) + [np.log(f_true)]
    summaries = [_summary(samples[:, i]) for i in range(ndim)]
    # quiet=True: corner otherwise logs "Too few points to create valid contours" when two
    # contour levels happen to fall on the same bin count; it adjusts them itself either way.
    fig = corner.corner(samples, labels=labels, truths=truths,
                        quantiles=[0.025, 0.5, 0.975], quiet=True)
    axes = np.array(fig.axes).reshape(ndim, ndim)
    for i, (symbol, (med, plus, minus, _)) in enumerate(zip(symbols, summaries)):
        axes[i, i].set_title(f"{symbol} = ${med}^{{+{plus}}}_{{-{minus}}}$")
    plt.show()

    rows = ["| Parameter | True value | Median and 95% range |", "|---|---|---|"]
    for label, truth, (med, plus, minus, d) in zip(labels, truths, summaries):
        rows.append(f"| {label} | {_fmt(truth, d)} | {med} (+{plus}/-{minus}) |")
    f_fit = np.exp(np.median(samples[:, -1]))
    display(Markdown("\n".join(rows)
                     + f"\n\nJitter: $f$ = {f_fit:.2g} m/s (simulated: {f_true:g} m/s)"))

    # --- final fit -------------------------------------------------------------
    best_params = np.median(samples, axis=0)

    plt.figure()
    plt.errorbar(t_obs, v_obs, yerr=np.sqrt(v_err**2 + f_true**2), fmt=".k",
                 label="Observed")
    plt.plot(t_grid, model_rv(list(best_params[:-1]), geometry)(t_grid), label="MCMC Fit")
    plt.plot(t_grid, model_rv(true_params, geometry)(t_grid), "--", label="True")
    plt.xlabel("Time (days)")
    plt.ylabel("Radial Velocity (m/s)")
    plt.legend()
    plt.grid()
    plt.show()

    return dict(t_obs=t_obs, v_obs=v_obs, v_err=v_err, de_result=result,
                sampler=sampler, samples=samples, tau=tau)
