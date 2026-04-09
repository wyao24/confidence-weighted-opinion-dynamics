import numpy as np
import matplotlib.pyplot as plt

class PredictiveMarketModel:
    """
    Opinion-dynamics predictive market.

    State per node i:
      p[i] in [0,1]  (probability)
      c[i] in [0,1]  (confidence)

    Aggregate:
      m = sum(c*p) / sum(c)   (fallback to mean(p) if sum(c) ~ 0)

    Interaction per step:
      - Pick two distinct nodes i, j uniformly
      - If both on same side of m:  c <- c + alpha_conf*(1 - c)   (saturating increase)
      - Else (opposite sides):      p move toward each other with beta_prob*(1 - c)
                                    c <- c*(1 - gamma_conf)       (proportional decrease)
    """

    def __init__(self, N=100, alpha_conf=0.03, beta_prob=0.2, gamma_conf=0.03, seed=None, p0=None, c0=None):
        self.N = int(N)
        self.alpha_conf = float(alpha_conf)
        self.beta_prob  = float(beta_prob)
        self.gamma_conf = float(gamma_conf)
        self.rng = np.random.default_rng(seed)
        self.under_m_hist = []    # count of agents with p < m at each step
        self.agreement_hist = []  # 1 = agreement, 0 = disagreement
        self.V_hist = []          # variance of p each step
        self.G_hist = []          # max |p_i - p_j| each step

        # Initialize states (optionally from provided arrays)
        if p0 is None:
            self.p = self.rng.uniform(0.0, 1.0, size=self.N)
        else:
            self.p = np.array(p0, dtype=float).copy()

        if c0 is None:
            self.c = self.rng.uniform(0.0, 1.0, size=self.N)
        else:
            self.c = np.array(c0, dtype=float).copy()

        # History
        self.m_hist = []
        self.mean_p_hist = []
        self.mean_c_hist = []
        self.delta_p_hist = []  # average absolute probability change per interaction

    def _compute_m(self, eps=1e-12):
        csum = float(np.sum(self.c))
        if csum < eps:
            return float(np.mean(self.p))
        return float(np.dot(self.c, self.p) / csum)

    def _one_interaction(self):
        m = self._compute_m()
        i, j = self.rng.choice(self.N, size=2, replace=False)
        same_side = (self.p[i] > m and self.p[j] > m) or (self.p[i] < m and self.p[j] < m)

        delta_p_avg = 0.0
        if same_side:
            # Saturating confidence increase
            self.c[i] = 1.0 - (1.0 - self.c[i]) * (1.0 - self.alpha_conf)
            self.c[j] = 1.0 - (1.0 - self.c[j]) * (1.0 - self.alpha_conf)
        else:
            # Probabilities move toward each other; more confident agents move less
            di = self.beta_prob * (1.0 - self.c[i]) * (self.p[j] - self.p[i])
            dj = self.beta_prob * (1.0 - self.c[j]) * (self.p[i] - self.p[j])
            self.p[i] = np.clip(self.p[i] + di, 0.0, 1.0)
            self.p[j] = np.clip(self.p[j] + dj, 0.0, 1.0)
            delta_p_avg = 0.5 * (abs(di) + abs(dj))
            # Proportional confidence decrease on disagreement
            self.c[i] *= (1.0 - self.gamma_conf)
            self.c[j] *= (1.0 - self.gamma_conf)

        # Clip confidences just in case of numeric drift
        self.c[i] = np.clip(self.c[i], 0.0, 1.0)
        self.c[j] = np.clip(self.c[j], 0.0, 1.0)

        return m, delta_p_avg, same_side

    def step(self):
        _, delta_p_avg, same_side = self._one_interaction()
        m_after = self._compute_m()
        self.m_hist.append(m_after)
        self.mean_p_hist.append(float(np.mean(self.p)))
        self.mean_c_hist.append(float(np.mean(self.c)))
        self.delta_p_hist.append(delta_p_avg)

        # NEW histories
        self.under_m_hist.append(int(np.sum(self.p < m_after)))   # count after the update
        self.agreement_hist.append(1 if same_side else 0)         # 1=agreement, 0=disagreement

        # Variance and max gap after this update
        p = self.p
        mean_p = float(np.mean(p))
        V = float(np.mean((p - mean_p)**2))
        G = float(np.max(p) - np.min(p))
        self.V_hist.append(V)
        self.G_hist.append(G)

    def run(self, T=2000):
        for _ in range(T):
            self.step()
        return {
            "m_hist": np.array(self.m_hist),
            "mean_p_hist": np.array(self.mean_p_hist),
            "mean_c_hist": np.array(self.mean_c_hist),
            "delta_p_hist": np.array(self.delta_p_hist),
            "under_m_hist": np.array(self.under_m_hist),
            "agreement_hist": np.array(self.agreement_hist),
            "V_hist": np.array(self.V_hist),   # NEW
            "G_hist": np.array(self.G_hist),   # NEW
            "final_p": self.p.copy(),
            "final_c": self.c.copy(),
        }




# ===== Helpers: rolling mean & variance-decay fit =====

def rolling_mean(x, window=500):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or window <= 1 or window >= len(x):
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")

def fit_variance_decay(V, t0=None, t1=None, eps=1e-12):
    """
    Fit log(V_t + eps) = a + lambda * t  on t in [t0, t1].
    Always returns a dict with keys: lambda, intercept, R2, tau, t0, t1.
    """
    import numpy as np

    out = {"lambda": np.nan, "intercept": np.nan, "R2": np.nan,
           "tau": np.nan, "t0": 0, "t1": 0}

    if V is None:
        return out
    V = np.asarray(V, dtype=float)
    T = len(V)
    if T < 5:
        out["t1"] = max(0, T-1)
        return out

    if t0 is None: t0 = max(5, T // 10)          # skip very early transient
    if t1 is None: t1 = max(t0 + 10, int(0.7*T)) # stop before very late tail
    t0 = max(0, min(t0, T-2))
    t1 = max(t0+2, min(t1, T-1))
    out["t0"], out["t1"] = t0, t1

    t = np.arange(T, dtype=float)
    sl = slice(t0, t1+1)
    y = np.log(V[sl] + eps)
    x = t[sl]

    try:
        a1, a0 = np.polyfit(x, y, deg=1)  # y ≈ a1*x + a0
        lam, intercept = a1, a0
        yhat = lam * x + intercept
        ss_res = np.sum((y - yhat)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        R2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
        tau = (-1.0/lam) if lam < 0 else np.inf

        out.update({"lambda": lam, "intercept": intercept, "R2": R2, "tau": tau})
        return out
    except Exception:
        # If anything goes wrong, return the default dict (with NaNs)
        return out





# ---- Plotting Section ----
def _plot_many(series_key, title, ylabel, normalize=False, smooth=False, window=200, N=None):
    plt.figure(figsize=(9, 4.5))
    for r, stats in enumerate(results):
        y = stats[series_key].astype(float)
        if normalize and N is not None and N > 0:
            y = y / N
        if smooth and len(y) > window:
            y = rolling_mean(y, window=window)
        plt.plot(y, label=f"run {r+1}", linewidth=1.5)
    plt.xlabel("Time step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


    a1, a0 = np.polyfit(x, y, deg=1)  # y ≈ a1*x + a0
    lam, intercept = a1, a0

    yhat = lam * x + intercept
    ss_res = np.sum((y - yhat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    R2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
    tau = (-1.0/lam) if lam < 0 else np.inf

    return {"lambda": lam, "intercept": intercept, "R2": R2, "tau": tau, "t0": t0, "t1": t1}

def sweep_alphagamma(alpha_list, gamma_list,
                     beta=0.2, N=100, T=4000,
                     runs_per_cell=3, eps_consensus=1e-3,
                     base_seed=None):
    if base_seed is None:
        base_seed = np.random.SeedSequence().entropy
    print(f"[sweep] base_seed={base_seed:.0f}")

    A, Gm = len(alpha_list), len(gamma_list)
    V_T = np.full((A, Gm), np.nan)
    T_eps = np.full((A, Gm), np.nan)
    mean_c_T = np.full((A, Gm), np.nan)
    mean_q = np.full((A, Gm), np.nan)

    for ai, alpha in enumerate(alpha_list):
        for gi, gamma in enumerate(gamma_list):
            VT_vals, Te_vals, cT_vals, q_vals = [], [], [], []
            for r in range(runs_per_cell):
                seed = int(base_seed) + 1000*ai + 10*gi + r

                rng0 = np.random.default_rng(seed)
                p0 = rng0.uniform(0, 1, size=N)
                c0 = rng0.uniform(0, 1, size=N)

                model = PredictiveMarketModel(N=N, alpha_conf=alpha, beta_prob=beta, gamma_conf=gamma,
                                              seed=seed+1, p0=p0, c0=c0)
                stats = model.run(T=T)

                VT_vals.append(stats["V_hist"][-1])
                cT_vals.append(np.mean(model.c))

                v = stats["V_hist"]
                idx = np.argmax(v < eps_consensus) if np.any(v < eps_consensus) else -1
                Te_vals.append(idx if idx >= 0 else np.nan)

                q_vals.append(np.mean(stats["agreement_hist"]))

            V_T[ai, gi] = np.nanmean(VT_vals)
            T_eps[ai, gi] = np.nanmean(Te_vals)
            mean_c_T[ai, gi] = np.nanmean(cT_vals)
            mean_q[ai, gi] = np.nanmean(q_vals)

            print(f"[alpha={alpha:.3f}, gamma={gamma:.3f}] "
                  f"V_T={V_T[ai,gi]:.4g}, T_eps={T_eps[ai,gi]}, c_T={mean_c_T[ai,gi]:.3f}, q={mean_q[ai,gi]:.3f}")

    return {"V_T": V_T, "T_eps": T_eps, "mean_c_T": mean_c_T, "mean_q": mean_q,
            "alpha_list": alpha_list, "gamma_list": gamma_list}


def sweep_alphabeta_gamma(alpha_list, beta_list, gamma_list,
                          N=100, T=3000, runs_per_cell=2,
                          eps_consensus=1e-3, base_seed=None):
    """
    3D sweep over (alpha, beta, gamma).
    Returns dict with 3D arrays shaped:
        (len(alpha_list), len(beta_list), len(gamma_list))
    for keys: V_T, T_eps, mean_c_T, mean_q, m_T, mean_p_T.
    """
    import numpy as np

    if base_seed is None:
        base_seed = np.random.SeedSequence().entropy
    print(f"[sweep 3D] base_seed={base_seed:.0f}")

    A, B, G = len(alpha_list), len(beta_list), len(gamma_list)

    V_T       = np.full((A, B, G), np.nan)
    T_eps     = np.full((A, B, G), np.nan)
    mean_c_T  = np.full((A, B, G), np.nan)
    mean_q    = np.full((A, B, G), np.nan)
    m_T       = np.full((A, B, G), np.nan)
    mean_p_T  = np.full((A, B, G), np.nan)

    for ai, alpha in enumerate(alpha_list):
        for bi, beta in enumerate(beta_list):
            for gi, gamma in enumerate(gamma_list):

                VT_vals, Te_vals, cT_vals, q_vals, mT_vals, pT_vals = [], [], [], [], [], []

                for r in range(runs_per_cell):
                    # Seed each cell/run deterministically
                    seed = int(base_seed) + 100000*ai + 1000*bi + 10*gi + r

                    # Shared initial state per cell (alpha,beta,gamma)
                    rng0 = np.random.default_rng(seed)
                    p0 = rng0.uniform(0, 1, size=N)
                    c0 = rng0.uniform(0, 1, size=N)

                    model = PredictiveMarketModel(
                        N=N,
                        alpha_conf=alpha,
                        beta_prob=beta,
                        gamma_conf=gamma,
                        seed=seed+1,
                        p0=p0,
                        c0=c0
                    )

                    stats = model.run(T=T)

                    v = np.asarray(stats["V_hist"], dtype=float)
                    m = np.asarray(stats["m_hist"], dtype=float)
                    mp = np.asarray(stats["mean_p_hist"], dtype=float)
                    mc = np.asarray(stats["mean_c_hist"], dtype=float)
                    agree = np.asarray(stats["agreement_hist"], dtype=float)

                    VT_vals.append(v[-1])
                    mT_vals.append(m[-1])
                    pT_vals.append(mp[-1])
                    cT_vals.append(mc[-1])



                    # time to epsilon-consensus: first time V <= eps
                    v_arr = np.asarray(v, dtype=float)

                    # If variance is broken, treat as "didn't reach consensus"
                    if v_arr.size == 0 or not np.any(np.isfinite(v_arr)):
                        Te_vals.append(float(T))
                    else:
                        mask = np.isfinite(v_arr) & (v_arr <= eps_consensus)
                        idx = int(np.argmax(mask)) if np.any(mask) else -1
                        Te_vals.append(float(idx) if idx >= 0 else float(T))


                    # --- DEBUG BLOCK ---
                    min_v = np.nanmin(v_arr) if np.any(np.isfinite(v_arr)) else np.nan
                    #print(f"[DEBUG α={alpha:.3f}, β={beta:.3f}, γ={gamma:.3f}, run={r}] "
                    #      f"min(V)={min_v:.6g}, eps={eps_consensus}, "
                    #      f"finite?={np.any(np.isfinite(v_arr))}")
                    # --- END DEBUG BLOCK ---

                    # mean agreement rate over second half (more “steady”)
                    q_vals.append(np.mean(agree[T//2:]))

                V_T[ai, bi, gi]      = np.nanmean(VT_vals)
                T_eps[ai, bi, gi]    = np.nanmean(Te_vals)
                mean_c_T[ai, bi, gi] = np.nanmean(cT_vals)
                mean_q[ai, bi, gi]   = np.nanmean(q_vals)
                m_T[ai, bi, gi]      = np.nanmean(mT_vals)
                mean_p_T[ai, bi, gi] = np.nanmean(pT_vals)

                print(f"[α={alpha:.3f}, β={beta:.3f}, γ={gamma:.3f}] "
                      f"m_T={m_T[ai,bi,gi]:.4f}, V_T={V_T[ai,bi,gi]:.4g}, "
                      f"c_T={mean_c_T[ai,bi,gi]:.3f}, q={mean_q[ai,bi,gi]:.3f}, "
                      f"T_eps={T_eps[ai,bi,gi]}")

    return {
        "alpha_list": alpha_list,
        "beta_list": beta_list,
        "gamma_list": gamma_list,
        "V_T": V_T,
        "T_eps": T_eps,
        "mean_c_T": mean_c_T,
        "mean_q": mean_q,
        "m_T": m_T,
        "mean_p_T": mean_p_T,
        "base_seed": base_seed
    }


def plot_heatmap(matrix, x_ticks, y_ticks, title, xlabel="gamma", ylabel="alpha"):
    plt.figure(figsize=(6.2, 5.2))
    im = plt.imshow(matrix, origin="lower", aspect="auto",
                    extent=[0, len(x_ticks)-1, 0, len(y_ticks)-1])
    plt.colorbar(im, shrink=0.85)
    plt.xticks(ticks=np.arange(len(x_ticks)), labels=[f"{g:.2f}" for g in x_ticks], rotation=45)
    plt.yticks(ticks=np.arange(len(y_ticks)), labels=[f"{a:.2f}" for a in y_ticks])
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.tight_layout(); plt.show()

def plot_heatmaps_over_beta(out, key, title_prefix):
    """
    Plots a 2D heatmap over (alpha,gamma) for each fixed beta.
    out: dict from sweep_alphabeta_gamma
    key: one of "m_T", "V_T", "mean_c_T", "T_eps", "mean_q", "mean_p_T"
    """
    import numpy as np

    alpha_list = out["alpha_list"]
    beta_list = out["beta_list"]
    gamma_list = out["gamma_list"]

    arr = out[key]  # shape (A,B,G)

    for bi, beta in enumerate(beta_list):
        mat = arr[:, bi, :]  # (A,G)
        plot_heatmap(
            mat,
            x_ticks=gamma_list,
            y_ticks=alpha_list,
            title=f"{title_prefix} (β={beta:.2f})",
            xlabel="gamma",
            ylabel="alpha"
        )




# --------- Multi-run harness with shared initial state and plotting ---------


def run_multiple_simulations(
    N=1000, T=5000, runs=5,
    alpha_conf=0.02, beta_prob=0.2, gamma_conf=0.01,
    base_seed=None
):
    """
    Creates a shared initial (p0, c0), then runs `runs` independent
    simulations from that same starting state with different RNG streams.
    Prints initial and final summary stats.
    """

    # If no seed provided, randomize it for new results each run
    if base_seed is None:
        base_seed = np.random.SeedSequence().entropy
    print(f"Using base seed: {base_seed:.0f}")

    rng = np.random.default_rng(base_seed)
    p0 = rng.uniform(0.0, 1.0, size=N)
    c0 = rng.uniform(0.0, 1.0, size=N)

    def compute_m(p, c):
        csum = c.sum()
        return np.mean(p) if csum < 1e-12 else float(np.dot(c, p) / csum)

    # Print initial shared state
    init_m = compute_m(p0, c0)
    print(f"\nInitial shared state:")
    print(f"  m0     = {init_m:.6f}")
    print(f"  mean p = {p0.mean():.6f}")
    print(f"  mean c = {c0.mean():.6f}\n")

    results = []
    for r in range(runs):
        model = PredictiveMarketModel(
            N=N, alpha_conf=alpha_conf, beta_prob=beta_prob, gamma_conf=gamma_conf,
            seed=int(base_seed) + 1000 + r,
            p0=p0, c0=c0
        )
        stats = model.run(T=T)

        fit = fit_variance_decay(stats.get("V_hist"))
        print(
            f"  V-fit: lambda={fit['lambda']:.4g}, tau={fit['tau']:.3g}, R^2={fit['R2']:.3f} "
            f"(window {fit['t0']}-{fit['t1']})"
        )


        results.append(stats)

        # Compute final summaries for this run
        final_m = model._compute_m()
        final_mean_p = np.mean(model.p)
        final_mean_c = np.mean(model.c)

        print(f"Run {r+1} complete:")
        print(f"  Final m     = {final_m:.6f}")
        print(f"  Final mean p = {final_mean_p:.6f}")
        print(f"  Final mean c = {final_mean_c:.6f}\n")

    # ---- Plotting Section ----
    def _plot_many(series_key, title, ylabel, normalize=False, smooth=False, window=200):
        """
        General plotting helper.
        - normalize: divides by N to plot fractions
        - smooth: applies rolling average (for binary or noisy data)
        """
        plt.figure(figsize=(9, 4.5))
        for r, stats in enumerate(results):
            y = stats[series_key].astype(float)

            # Normalize if requested
            if normalize:
                denom = float(len(stats.get("final_p", [])))  # fallback if missing
                if denom and denom > 0:
                    y = y / denom


            # Optional rolling average smoothing
            if smooth and len(y) > window:
                y = rolling_mean(y, window=window)

            plt.plot(y, label=f"run {r+1}", linewidth=1.5)

        plt.xlabel("Time step")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # 1) Aggregate m over time
    _plot_many("m_hist", "Aggregate m over time (10 runs)", "m")

    # 2) Average |Δp| per step
    _plot_many("delta_p_hist", "Average |Δp| per step (5 runs)", "avg |Δp|")

    # 3) Mean probability
    _plot_many("mean_p_hist", "Mean probability (mean p) over time (5 runs)", "mean p")

    # 4) Mean confidence
    _plot_many("mean_c_hist", "Mean confidence (mean c) over time (5 runs)", "mean c")

    # 5) Fraction of agents with p < m
    _plot_many("under_m_hist", "Fraction of agents below m over time (5 runs)",
              "fraction p < m", normalize=True)

    # 6) Agreement rate (smoothed)
    _plot_many("agreement_hist", "Agreement rate (smoothed, 200-step window)",
              "agreement rate", smooth=True, window=200)

    # 7) Variance V_t of beliefs
    _plot_many("V_hist", "Variance of beliefs V_t (5 runs)", "variance")

    # 8) Max gap G_t = max(p) - min(p)
    _plot_many("G_hist", "Max belief gap G_t (5 runs)", "max gap")



    return results



# ---------------- Example usage ----------------
if __name__ == "__main__":

    '''
    # Tweak these as you like
    N = 1000
    T = 500
    runs = 2
    alpha_conf = 0.03
    beta_prob  = 0.2
    gamma_conf = alpha_conf

    _ = run_multiple_simulations(
        N=N, T=T, runs=runs,
        alpha_conf=alpha_conf, beta_prob=beta_prob, gamma_conf=gamma_conf
    )
    '''


    # Example sweep (small grid first)
    # ---- 3-parameter sweep: alpha, beta, gamma (5x5x5 = 125 cells) ----
    alpha_list = np.linspace(0.0, 1.0, 10)
    beta_list  = np.linspace(0.0, 1.0, 10)
    gamma_list = np.linspace(0.0, 1.0, 10)

    out3 = sweep_alphabeta_gamma(
        alpha_list=alpha_list,
        beta_list=beta_list,
        gamma_list=gamma_list,
        N=1000,
        T=10000,
        runs_per_cell=5,          # bump to 5+ later if you want cleaner surfaces
        eps_consensus=1e-3
    )

    # ---- Heatmaps (one slice per beta) ----
    plot_heatmaps_over_beta(out3, "m_T",      "Final weighted mean m_T")
    plot_heatmaps_over_beta(out3, "V_T",      "Terminal variance V_T")
    plot_heatmaps_over_beta(out3, "mean_c_T", "Final mean confidence c_T")

    # Useful extras (recommended)
    plot_heatmaps_over_beta(out3, "mean_q",   "Mean agreement rate q (2nd half)")
    plot_heatmaps_over_beta(out3, "T_eps",    "Time to ε-consensus (avg)")
