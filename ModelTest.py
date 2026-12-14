# -*- coding: utf-8 -*-
import getopt, sys # Allows for command line arguments
import os
import shutil
import random as rnd
import numpy as np
import pandas as pd
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize
from scipy.stats import chi2, shapiro
from statsmodels.stats.diagnostic import acorr_ljungbox
import multiprocessing
"""
What Each New Rival Model Rules Out
* **`White_Noise` vs. Autoregressive models:** Confirms that the trajectory has genuine temporal continuity rather than correlated measurement noise.
* **`Wiener_3D` vs. `CAR1` / `CAR2`:** Rules out pure non-stationary random-walk drift (where increments are independent white noise).
* **`CVM_3D` vs. `CAR2_uncoupled`:** Because `CVM_3D` is the exact limit of CAR(2) comparing them isolates whether your variables are actively pulled back toward an equilibrium or merely have inertial velocity persistence.
* **`CAR1_uncoupled` vs. `CAR1_coupled` vs. `CAR2_coupled`:** Cleanly separates **cross-variable coupling** (9-df and 15-df LRTs) from **second-order inertial/oscillatory dynamics**.
"""
######################################################################
### READING ctl AND PROCESSING CES DATA FROM RAW TRAJECTORY FILES
######################################################################
# find number of cores
num_cores = multiprocessing.cpu_count()
n_permutations = 200
# read popstar ctl file
infile = open("popstar.ctl", "r")
infile_lines = infile.readlines()
for x in range(len(infile_lines)):
    infile_line = infile_lines[x]
    #print(infile_line)
    infile_line_array = str.split(infile_line, ",")
    header = infile_line_array[0]
    value = infile_line_array[1]
    #print(header)
    #print(value)
    if(header == "name"):
        name = value
        print("my file/folder name is",name)
    if(header == "int"):
        tm = value
        print("my time interval is",tm)
    if(header == "input"):
        fof = value
        print("file or folder is",fof)
    if(header == "fileExt"):
        ext = value
        print("my file extension(s) are",ext)
    if(header == "metro"):
        met = value
        print("my metronome option is",met)
    if(header == "beatInt"):
        btInt = value
        print("my beat interval is ",btInt)
    
    
if not os.path.exists('popstar_results'):
    os.mkdir('popstar_results')
    
 ###### variable assignments ######
inp = ""+name+""
tm = int(tm)
fof = ""+fof+""
lyr = "no"
ext = ""+ext+""
met = ""+met+""

if(fof == "file"):
    bInt = float(btInt)
 

if(fof == "folder"):
    lst = os.listdir("%s_analysis/intervals/" % (inp)) # your directory path
    number_files = len(lst)
    print("number of files")
    print(number_files)
    dir_list = os.listdir("%s_analysis/intervals/" % (inp))
    print(dir_list)
    ct = 0
    btInts = []
    for fname in dir_list:
        print(fname)
        dirname = fname
        for x in range(len(infile_lines)):
            infile_line = infile_lines[x]
            #print(infile_line)
            infile_line_array = str.split(infile_line, ",")
            header = infile_line_array[0]
            value = infile_line_array[1]
            if(header == "beatInt_%s" % ct):
                btInt = value
                btInt = float(btInt)
                btInts.append(btInt)
        ct = ct+1
    btInts = np.array(btInts)
    print(btInts)
    
if(met == "no"):
    print("CES stability calculations are not valid unless beat tracking is were used.\n")
    exit()



# ==============================================================================
# 1. EXACT CONTINUOUS-TIME 3D VECTOR KALMAN FILTER (7 RIVAL MODELS)
# ==============================================================================
def exact_discretization(A, B, Lq, dt):
    """Exact Van Loan discretization for dX = A X dt + B Lq dW."""
    n = A.shape[0]
    Qc = B @ (Lq @ Lq.T) @ B.T
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = -A
    M[:n, n:] = Qc
    M[n:, n:] = A.T
    EM = expm(M * dt)
    F = EM[n:, n:].T
    Q = F @ EM[:n, n:]
    return F, 0.5 * (Q + Q.T)


def stationary_cov(A, B, Lq):
    """Solve continuous Lyapunov equation A P + P A^T + B Lq Lq^T B^T = 0."""
    Qc = B @ (Lq @ Lq.T) @ B.T
    try:
        P0 = solve_continuous_lyapunov(A, -Qc)
        P0 = 0.5 * (P0 + P0.T)
        if np.min(np.linalg.eigvalsh(P0)) <= 1e-10:
            return np.eye(A.shape[0]) * 10.0
        return P0
    except Exception:
        return np.eye(A.shape[0]) * 10.0


def build_cholesky_3x3(diag_raw, off_raw):
    """Construct lower-triangular 3x3 matrix with positive diagonal."""
    L = np.zeros((3, 3))
    L[0, 0] = np.exp(diag_raw[0])
    L[1, 1] = np.exp(diag_raw[1])
    L[2, 2] = np.exp(diag_raw[2])
    L[1, 0] = off_raw[0]
    L[2, 0] = off_raw[1]
    L[2, 1] = off_raw[2]
    return L


def unpack_3d_system(model_type, params):
    """Build (A, B, Lq, H, R, is_stationary, x0_init, P0_init) for 7 rival models:

    Non-Autoregressive / Non-Stationary Baselines:
      - 'White_Noise':    IID 3D Gaussian (zero memory, k=6)
      - 'Wiener_3D':      Correlated 3D Brownian motion + obs noise (k=9)
      - 'CVM_3D':         Correlated Velocity / Integrated OU (A0=0, k=12)

    First-Order Autoregressive:
      - 'CAR1_uncoupled': 3 independent 1D OU processes (k=9)
      - 'CAR1_coupled':   Full 3D multivariate OU process (k=18)

    Second-Order Autoregressive:
      - 'CAR2_uncoupled': 3 independent 1D CAR(2) processes (k=12)
      - 'CAR2_coupled':   Full 3D coupled CAR(2) system (k=27)
    """
    if (model_type == "White_Noise"):
        # 6 params: Cholesky factor of total covariance Sigma = L L^T
        L = build_cholesky_3x3(params[:3], params[3:6])
        A = -100.0 * np.eye(3)  # Unused since F=0, Q=0
        B = np.zeros((3, 3))
        Lq = np.zeros((3, 3))
        H = np.eye(3)
        R = L @ L.T
        return A, B, Lq, H, R, False, np.zeros(3), np.zeros((3, 3))

    elif (model_type == "Wiener_3D"):
        # 9 params: 6 chol Lq + 3 diag obs noise
        Lq = build_cholesky_3x3(params[:3], params[3:6])
        r = np.exp(params[6:9])
        A = np.zeros((3, 3))
        B = np.eye(3)
        H = np.eye(3)
        R = np.diag(r**2)
        return A, B, Lq, H, R, False, None, np.eye(3) * 10.0

    elif (model_type == "CVM_3D"):
        # 12 params: 3 diag velocity damping + 6 chol Lq + 3 diag obs noise
        beta = np.exp(params[:3])
        Lq = build_cholesky_3x3(params[3:6], params[6:9])
        r = np.exp(params[9:12])
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), -np.diag(beta)]])
        B = np.vstack([np.zeros((3, 3)), np.eye(3)])
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        R = np.diag(r**2)
        # Stationary velocity covariance, diffuse position covariance
        Qc_v = Lq @ Lq.T
        Pv = solve_continuous_lyapunov(-np.diag(beta), -Qc_v)
        P0 = np.block([[np.eye(3) * 10.0, np.zeros((3, 3))], [np.zeros((3, 3)), 0.5 * (Pv + Pv.T)]])
        return A, B, Lq, H, R, False, None, P0

    elif (model_type == "CAR1_uncoupled"):
        # 9 params: 3 diag drift + 3 diag Lq + 3 diag obs noise
        A = -np.diag(np.exp(params[:3]))
        Lq = np.diag(np.exp(params[3:6]))
        r = np.exp(params[6:9])
        B = np.eye(3)
        H = np.eye(3)
        R = np.diag(r**2)

    elif (model_type == "CAR1_coupled"):
        # 18 params: 9 drift + 6 chol Lq + 3 diag obs noise
        A = params[:9].reshape(3, 3)
        Lq = build_cholesky_3x3(params[9:12], params[12:15])
        r = np.exp(params[15:18])
        B = np.eye(3)
        H = np.eye(3)
        R = np.diag(r**2)

    elif (model_type == "CAR2_uncoupled"):
        # 12 params: 3 diag A0 + 3 diag A1 + 3 diag Lq + 3 diag obs noise
        A0 = np.diag(np.exp(params[:3]))
        A1 = np.diag(np.exp(params[3:6]))
        Lq = np.diag(np.exp(params[6:9]))
        r = np.exp(params[9:12])
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [-A0, -A1]])
        B = np.vstack([np.zeros((3, 3)), np.eye(3)])
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        R = np.diag(r**2)

    elif model_type == ("CAR2_coupled"):
        # 27 params: 9 A0 + 9 A1 + 6 chol Lq + 3 diag obs noise
        A0 = params[:9].reshape(3, 3)
        A1 = params[9:18].reshape(3, 3)
        Lq = build_cholesky_3x3(params[18:21], params[21:24])
        r = np.exp(params[24:27])
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [-A0, -A1]])
        B = np.vstack([np.zeros((3, 3)), np.eye(3)])
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        R = np.diag(r**2)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Enforce strict Hurwitz stability for stationary AR models
    if np.max(np.real(np.linalg.eigvals(A))) >= -1e-4:
        return None
    P0 = stationary_cov(A, B, Lq)
    return A, B, Lq, H, R, True, np.zeros(A.shape[0]), P0


def kalman_filter_3d(t, Y, model_type, params):
    """Exact 3D multivariate Kalman filter log-likelihood and whitened innovations."""
    sys = unpack_3d_system(model_type, params)
    if sys is None:
        return -1e12, None

    A, B, Lq, H, R, is_stat, x_init, P_init = sys
    N = len(Y)
    dts = np.diff(t)
    dim_x = A.shape[0]

    if x_init is None:
        # Initialize non-stationary position at first observation
        x = np.zeros(dim_x)
        x[:3] = Y[0]
    else:
        x = x_init.copy()
    P = P_init.copy()

    loglik = 0.0
    whitened_innov = np.zeros((N, 3))
    const_3d = 3.0 * np.log(2.0 * np.pi)

    uniform = np.allclose(dts, dts[0])
    if uniform:
        if model_type == "White_Noise":
            F_const, Q_const = np.zeros((3, 3)), np.zeros((3, 3))
        else:
            F_const, Q_const = exact_discretization(A, B, Lq, dts[0])

    for i in range(N):
        if (i > 0):
            if model_type == "White_Noise":
                F, Q = np.zeros((3, 3)), np.zeros((3, 3))
            elif uniform:
                F, Q = F_const, Q_const
            else:
                F, Q = exact_discretization(A, B, Lq, dts[i - 1])
            x = F @ x
            P = F @ P @ F.T + Q

        y_pred = H @ x
        S = H @ P @ H.T + R
        try:
            L_S = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return -1e12, None

        err = Y[i] - y_pred
        e_w = np.linalg.solve(L_S, err)
        whitened_innov[i] = e_w

        logdet_S = 2.0 * np.sum(np.log(np.diag(L_S)))
        loglik += -0.5 * (const_3d + logdet_S + np.dot(e_w, e_w))

        K = np.linalg.solve(L_S.T, np.linalg.solve(L_S, H @ P)).T
        x = x + K @ err
        P = (np.eye(dim_x) - K @ H) @ P

    return loglik, whitened_innov


def fit_3d_model(t, Y_std, model_type, n_restarts=2):
    """MLE optimization across all 7 continuous-time models."""
    init_map = {
        "White_Noise": np.zeros(6),
        "Wiener_3D": np.concatenate([np.zeros(3), np.zeros(3), np.full(3, np.log(0.15))]),
        "CVM_3D": np.concatenate([np.zeros(3), np.zeros(3), np.zeros(3), np.full(3, np.log(0.15))]),
        "CAR1_uncoupled": np.concatenate([np.zeros(3), np.zeros(3), np.full(3, np.log(0.15))]),
        "CAR1_coupled": np.concatenate([(-np.eye(3)).ravel(), np.zeros(3), np.zeros(3), np.full(3, np.log(0.15))]),
        "CAR2_uncoupled": np.concatenate([np.zeros(3), np.full(3, np.log(1.5)), np.zeros(3), np.full(3, np.log(0.15)) ]),
        "CAR2_coupled": np.concatenate([np.eye(3).ravel(), (1.5 * np.eye(3)).ravel(),np.zeros(3), np.zeros(3), np.full(3, np.log(0.15))]),
    }
    x0_base = init_map[model_type]

    best_res = None
    for r_idx in range(n_restarts):
        x0 = x0_base if r_idx == 0 else x0_base + np.random.normal(0, 0.15, size=len(x0_base))
        res = minimize(
            lambda p: -kalman_filter_3d(t, Y_std, model_type, p)[0],
            x0,
            method="BFGS",
            options={"maxiter": 500},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    ll, innov = kalman_filter_3d(t, Y_std, model_type, best_res.x)
    k = len(x0_base)
    return {
        "params": best_res.x,
        "loglik": ll,
        "aic": 2 * k - 2 * ll,
        "bic": k * np.log(len(Y_std)) - 2 * ll,
        "innovations": innov,
        "k": k,
    }


# ==============================================================================
# 2. DIAGNOSTICS, NESTED HYPOTHESIS TESTS & BOOTSTRAP
# ==============================================================================
def simulate_3d_coupled_car2(t, params):
    """Simulate an unconstrained 3D coupled CAR(2) trajectory."""
    A, B, Lq, H, R, _, _, P0 = unpack_3d_system("CAR2_coupled", params)
    dts = np.diff(t)
    N = len(t)
    x = np.random.multivariate_normal(np.zeros(6), P0)
    Y_sim = np.zeros((N, 3))
    Y_sim[0] = H @ x + np.random.multivariate_normal(np.zeros(3), R)

    for i in range(1, N):
        F, Q = exact_discretization(A, B, Lq, dts[i - 1])
        x = F @ x + np.random.multivariate_normal(np.zeros(6), Q)
        Y_sim[i] = H @ x + np.random.multivariate_normal(np.zeros(3), R)
    return Y_sim


def analyze_3d_coupled_system(t, df, cols=("control", "energy", "surprise"), n_boot=20):
    print("\nanalyzing autoregressive model fits")
    """Full hypothesis-testing pipeline across all 7 rival models."""
    Y_raw = df[list(cols)].values.astype(float)
    means = Y_raw.mean(axis=0)
    stds = Y_raw.std(axis=0) + 1e-8
    Y_std = (Y_raw - means) / stds
    models = [
    "White_Noise",
    "Wiener_3D",
    "CVM_3D",
    "CAR1_uncoupled",
    "CAR1_coupled",
    "CAR2_uncoupled",
    "CAR2_coupled",
    ]
    fits = {m: fit_3d_model(t, Y_std, m, n_restarts=2) for m in models}
    summary = pd.DataFrame({
    m: {
    "k": fits[m]["k"],
    "LogLik": fits[m]["loglik"],
    "AIC": fits[m]["aic"],
    "BIC": fits[m]["bic"],
    #"Delta_AIC": fits[m]["aic"] - fits["White_Noise"]["aic"],
    #"Delta_BIC": fits[m]["bic"] - fits["White_Noise"]["bic"],
    "Delta_AIC": fits[m]["aic"] - min(fits[m]["aic"]),
    "Delta_BIC": fits[m]["bic"] - min(fits[m]["bic"]),
    }
    for m in models
    }).T.sort_values("AIC")
    print("\n[1] 3D Model Comparison Across Non-AR, CAR(1), and CAR(2) Rivals (Sorted by BIC):")
    print(summary.round(2))
    outfile.write("\n[1] 3D Model Comparison Across Non-AR, CAR(1), and CAR(2) Rivals (Sorted by BIC):")
    output_str = summary.round(2).to_string()
    outfile.write(output_str)
    #   2. Nested Likelihood Ratio Tests
    print("\n[2] Nested Likelihood Ratio Tests:")
    #outfile.write("\n[2] Nested Likelihood Ratio Tests:")
    tests = [
    ("Coupling in CAR(2)  [CAR2_coupled vs CAR2_uncoupled]", "CAR2_coupled", "CAR2_uncoupled", 15),
    ("Coupling in CAR(1)  [CAR1_coupled vs CAR1_uncoupled]", "CAR1_coupled", "CAR1_uncoupled", 9),
    ("2nd-Order Momentum  [CAR2_uncoupled vs CAR1_uncoupled]", "CAR2_uncoupled", "CAR1_uncoupled", 3),
    ("Mean Reversion      [CAR2_uncoupled vs CVM_3D]", "CAR2_uncoupled", "CVM_3D", 3),
    ]
    for label, m_full, m_null, df_diff in tests:
        lrt = 2.0 * (fits[m_full]["loglik"] - fits[m_null]["loglik"])
        pval = chi2.sf(max(lrt, 0.0), df=df_diff)
        print(f"  - {label:54s} | Chi2({df_diff:2d})={lrt:7.2f} | p={pval:.3e}")
        #outfile.write(f"  - {label:54s} | Chi2({df_diff:2d})={lrt:7.2f} | p={pval:.3e}")
    #  3. Whitened Innovation Diagnostics on CAR2_coupled
    innov = fits["CAR2_coupled"]["innovations"][5:]
    corr_mat = np.corrcoef(innov.T)
    max_off_diag = np.max(np.abs(corr_mat - np.eye(3)))
    lb_pvals = [
    acorr_ljungbox(innov[:, j], lags=[10], return_df=True)["lb_pvalue"].values[0]
    for j in range(3)
    ]
    sw_pvals = [shapiro(innov[:5000, j])[1] for j in range(3)]
    sq_norm = np.sum(innov**2, axis=1)
    lb_vol = acorr_ljungbox(sq_norm, lags=[10], return_df=True)["lb_pvalue"].values[0]
    print("\n[3] 3D Whitened Innovation Diagnostics for CAR2_coupled (p > 0.05 = pass):")
    print(f"  - Max Residual Cross-Corr (lag 0) : {max_off_diag:.4f} (target ~ 0)")
    outfile.write("\n[3] 3D Whitened Innovation Diagnostics for CAR2_coupled (p > 0.05 = pass):")
    outfile.write(f"  - Max Residual Cross-Corr (lag 0) : {max_off_diag:.4f} (target ~ 0)")
    for idx, c in enumerate(cols):
        print(f"  - {c:10s} | Ljung-Box p={lb_pvals[idx]:.4f} | Shapiro-Wilk p={sw_pvals[idx]:.4f}")
        print(f"  - 3D Radial Volatility Clustering p : {lb_vol:.4f}")
        outfile.write(f"  - {c:10s} | Ljung-Box p={lb_pvals[idx]:.4f} | Shapiro-Wilk p={sw_pvals[idx]:.4f}")
        outfile.write(f"  - 3D Radial Volatility Clustering p : {lb_vol:.4f}")
    # 4. Out-of-Sample Predictive Log-Likelihood (Last 20% holdout)
    split = int(0.8 * len(Y_std))
    Y_tr_std = (Y_raw - Y_raw[:split].mean(axis=0)) / (Y_raw[:split].std(axis=0) + 1e-8)
    print("\n[4] Out-of-Sample Predictive Log-Likelihood (Last 20% - Higher is better):")
    outfile.write("\n[4] Out-of-Sample Predictive Log-Likelihood (Last 20% - Higher is better):")
    for m in summary.index:
        ll_all, _ = kalman_filter_3d(t, Y_tr_std, m, fits[m]["params"])
        ll_tr, _ = kalman_filter_3d(t[:split], Y_tr_std[:split], m, fits[m]["params"])
        print(f"  - {m:16s}: {ll_all - ll_tr:8.2f}")
        outfile.write(f"  - {m:16s}: {ll_all - ll_tr:8.2f}")
    
    '''
    # 5. Parametric Bootstrap Goodness-of-Fit on ||e_t||^2 vs Chi2(3)
    sorted_sq = np.sort(sq_norm)
    emp_cdf = (np.arange(len(sorted_sq)) + 0.5) / len(sorted_sq)
    obs_ks = np.max(np.abs(emp_cdf - chi2.cdf(sorted_sq, df=3)))
    boot_ks = []
    for _ in range(n_boot):
        Y_b = simulate_3d_coupled_car2(t, fits["CAR2_coupled"]["params"])
        fit_b = fit_3d_model(t, Y_b, "CAR2_coupled", n_restarts=1)
        if fit_b["innovations"] is not None:
            sq_b = np.sort(np.sum(fit_b["innovations"][5:] ** 2, axis=1))
            boot_ks.append(np.max(np.abs(emp_cdf - chi2.cdf(sq_b, df=3))))
            boot_p = np.mean(np.array(boot_ks) >= obs_ks)
        print(f"\n[5] Parametric Bootstrap GOF ({n_boot} sims):")
        print(f"  - Bootstrap p-value (p > 0.05 consistent with 3D Coupled CAR(2)): {boot_p:.4f}")
   '''


if(__name__ == "__main__"):
    
    ############   test simulation of CAR(2) coupled system of control, energy, and surprise   ####
    '''
    print("simulating CAR(2) coupled data")
    np.random.seed()
    N = 500
    t = np.linspace(0, 50, N)
    A0_true = np.array([
    [1.4, -0.5,  0.1],
    [0.5,  1.2, -0.2],
    [-0.4, 0.3,  1.6],
    ])
    A1_true = np.array([
    [0.9,  0.1,  0.0],
    [-0.1, 0.8,  0.1],
    [0.0, -0.1,  1.1],
    ])
    true_params = np.concatenate([
    A0_true.ravel(),
    A1_true.ravel(),
    np.log([0.5, 0.5, 0.5]),
    [0.15, -0.1, 0.1],
    np.log([0.08, 0.08, 0.08]),
    ])
    Y_sim = simulate_3d_coupled_car2(t, true_params)
    df = pd.DataFrame(Y_sim, columns=["control", "energy", "surprise"])
    print(df)
    #print(t)
    '''
    #############  import data from CES raw data ############
    global outfile
    if(fof=="file"):  
        if not os.path.exists('%s_analysis/model_test' % (inp)):
            os.mkdir('%s_analysis/model_test' % (inp))
        print("make histogram")    
        if(ext == ".wav" or ext == ".mp3"):
            readPath = "%s_analysis/ternary_mfcc.txt" % (inp)
        if(ext == ".mp4"):
            readPath = "%s_analysis/ternary_video_raw.txt" % (inp)
        if(ext == ".txt"):
            readPath = "%s_analysis/ternary_raw.txt" % (inp)
        df = pd.read_csv(readPath, sep = ",")
        writePath = "%s_analysis/model_test/mm_inf_%s.txt" % (inp,inp)
        outfile = open(writePath, "w")
        print("analyzing %s" % readPath)
        print(df)
        N = int(len(df))
        #print(N)
        #t = np.linspace(0,N,num=50)
        t = np.arange(0, N)
        #print(t)
        ########  multimodel inference  ##########
        analyze_3d_coupled_system(t, df, n_boot=15)
        outfile.close()
        shutil.copy2("%s_analysis/model_test/mm_inf_%s.txt" % (inp,inp), "popstar_results/3Dmm_inf_%s.txt" % inp)
        ##########################################
    if(fof=="folder"):
        if not os.path.exists('%s_analysis/model_test' % (inp)):
            os.mkdir('%s_analysis/model_test' % (inp))
        print("make histograms")    
        lst = os.listdir("%s_analysis/intervals/" % (inp)) # your directory path
        number_files = len(lst)
        print("number of files")
        print(number_files)
        dir_list = os.listdir("%s_analysis/intervals/" % (inp))
        print(dir_list)
        cnt = 0
        for fname in dir_list:
            print(fname)
            dirname = fname
            if not os.path.exists('%s_analysis/model_test/%s' % (inp,dirname)):
                os.mkdir('%s_analysis/model_test/%s' % (inp,dirname))
            if(ext == ".wav" or ext == ".mp3"):
                readPath = "%s_analysis/ternary_mfcc_%s.txt" % (inp,dirname)
            if(ext == ".mp4"):
                readPath = "%s_analysis/ternary_video_raw_%s.txt" % (inp,dirname)
            if(ext == ".txt"):
                readPath = "%s_analysis/ternary_raw_%s.txt" % (inp,dirname)
            df = pd.read_csv(readPath, sep = ",")
            writePath = "%s_analysis/model_test/%s/mm_inf_%s.txt" % (inp,dirname,inp)
            outfile = open(writePath, "w")
            print("------------------------------------------------------------")
            print("\n\nanalyzing %s" % readPath)
            #print(df)
            N = int(len(df))
            #print(N)
            #t = np.linspace(0,N,num=50)
            t = np.arange(0, N)
            #print(t)
            ########  multimodel inference  ##########
            analyze_3d_coupled_system(t, df, n_boot=15)
            ##########################################
            outfile.close()
            shutil.copy2("%s_analysis/model_test/%s/mm_inf_%s.txt" % (inp,dirname,inp), "popstar_results/3Dmm_inf_%s.txt" % inp)
    #######################################
    print("\nmodel testing is complete\n")
    
