# -*- coding: utf-8 -*-
import getopt, sys # Allows for command line arguments
import os
import shutil
import time
import random as rnd
import logging
import numpy as np
import pandas as pd
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize
from scipy.stats import chi2, shapiro
from statsmodels.stats.diagnostic import acorr_ljungbox
import multiprocessing
import re
import matplotlib.pyplot as plt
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

if(fof == "file" and ext != ".txt"):
    bInt = float(btInt)
 

if(fof == "folder"):
    if(ext != ".txt"):
        lst = os.listdir("%s_analysis/intervals/" % (inp)) # your directory path
    if(ext == ".txt"):
        lst = os.listdir("%s_analysis/texts/" % (inp)) # your directory path
    number_files = len(lst)
    print("number of files")
    print(number_files)
    if(ext != ".txt"):
        dir_list = os.listdir("%s_analysis/intervals/" % (inp))
    if(ext == ".txt"):
        dir_list = os.listdir("%s_analysis/texts/" % (inp))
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
    
if(ext == ".txt"):
    infile = open("popstar_txt.ctl", "r")
    infile_lines = infile.readlines()
    for x in range(len(infile_lines)):
        infile_line = infile_lines[x]
        #print(infile_line)
        infile_line_array = str.split(infile_line, ",")
        header = infile_line_array[0]
        value = infile_line_array[1]
        #print(header)
        #print(value)
        if(header == "txt_chk"):
            tm = value
            print("my txt chunk length is",tm)
        if(header == "txt_stp"):
            stl = value
            print("my txt step length is",stl)
    infile.close()
    time.sleep(2)

    ###### rewrite variable assignments ######
    #inp = ""+name+""
    tm = int(tm)
    stl = int(stl)
    #fof = ""+fof+""
    #lyr = "no"
    #ext = ""+ext+""
    #met = ""+met+""

    
if(met == "no"):
    print("CES stability calculations are not valid unless beat tracking is were used.\n")
    exit()



# ==============================================================================
# 1. EXACT CONTINUOUS-TIME 3D VECTOR KALMAN FILTER (7 RIVAL MODELS)
# ==============================================================================
#def exact_discretization(A, B, Lq, dt):
#    """Exact Van Loan discretization for dX = A X dt + B Lq dW."""
#    n = A.shape[0]
#    Qc = B @ (Lq @ Lq.T) @ B.T
#    M = np.zeros((2 * n, 2 * n))
#    M[:n, :n] = -A
#    M[:n, n:] = Qc
#    M[n:, n:] = A.T
#    EM = expm(M * dt)
#    F = EM[n:, n:].T
#    Q = F @ EM[:n, n:]
#    return F, 0.5 * (Q + Q.T)

def exact_discretization(A, B, Lq, dt):
    """Exact Van Loan discretization for dX = A X dt + B Lq dW."""
    n = A.shape[0]
    Qc = B @ (Lq @ Lq.T) @ B.T
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = -A
    M[:n, n:] = Qc
    M[n:, n:] = A.T
    Md = M * dt
    # Prevent scaling-and-squaring overflow in expm before calling it
    if not np.all(np.isfinite(Md)) or np.max(np.abs(Md)) > 500.0:
        return None, None
    EM = expm(Md)
    if not np.all(np.isfinite(EM)):
        return None, None
    F = EM[n:, n:].T
    Q = F @ EM[:n, n:]
    if not np.all(np.isfinite(F)) or not np.all(np.isfinite(Q)):
        return None, None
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
    # Reject non-finite or absurdly large optimizer steps immediately
    
    #if not np.all(np.isfinite(params)) or np.any(np.abs(params) > 50.0):
    #    return None
    
    if not np.all(np.isfinite(params)) or np.any(np.abs(params) > 12.0):
        return None
    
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
    if not np.all(np.isfinite(A)):
        return None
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
            if F_const is None:
                return -1e12, None
            
    for i in range(N):
        if (i > 0):
            if model_type == "White_Noise":
                F, Q = np.zeros((3, 3)), np.zeros((3, 3))
            elif uniform:
                F, Q = F_const, Q_const
            else:
                F, Q = exact_discretization(A, B, Lq, dts[i - 1])
                if F is None:
                    return -1e12, None
            x = F @ x
            P = F @ P @ F.T + Q
            if not np.all(np.isfinite(P)):
                return -1e12, None
        y_pred = H @ x
        S = H @ P @ H.T + R
        if not np.all(np.isfinite(S)):
            return -1e12, None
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
        # Joseph stabilized covariance update
        I_KH = np.eye(dim_x) - K @ H
        P = I_KH @ P @ I_KH.T + K @ R @ K.T
        P = 0.5 * (P + P.T)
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
            method="L-BFGS-B",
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
# 2. DIAGNOSTICS, NESTED HYPOTHESIS TESTS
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
    min_aic = min(fits[m]["aic"] for m in models)
    min_bic = min(fits[m]["bic"] for m in models)
    summary = pd.DataFrame({
    m: {
    "k": fits[m]["k"],
    "LogLik": fits[m]["loglik"],
    "AIC": fits[m]["aic"],
    "BIC": fits[m]["bic"],
    "Delta_AIC": fits[m]["aic"] - min_aic,
    "Delta_BIC": fits[m]["bic"] - min_bic,
    }
    for m in models
    }).T.sort_values("AIC")
    print("\n[1] 3D Model Comparison Across Non-AR, CAR(1), and CAR(2) Rivals (Sorted by AIC):")
    print(summary.round(2))
    outfile.write("\n[1] 3D Model Comparison Across Non-AR, CAR(1), and CAR(2) Rivals (Sorted by AIC):")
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

######################################################################
########  summary table functions 
######################################################################

def summary_table():
   print("make summary table")
   writePath = "%s_analysis/best_ARmodel_summary_%s.txt" % (inp,inp)
   outfile2 = open(writePath, "w")
   lst = os.listdir("%s_analysis/model_test/" % (inp)) # your directory path
   number_files = len(lst)
   print("number of files")
   print(number_files)
   dir_list = os.listdir("%s_analysis/model_test/" % (inp))
   print(dir_list)
   cnt = 0
   win_CAR2_coupled = 0
   win_CAR2_uncoupled = 0
   win_CAR1_coupled = 0
   win_CAR1_uncoupled = 0
   win_CVM_3D = 0
   win_Wiener_3D = 0
   win_White_Noise = 0
   #######################################
   for fname in dir_list:
       print(fname)
       dirname = fname
       readPath = "popstar_results/3Dmm_inf_%s_%s.txt" % (inp,dirname)
       results = []
       cnt = cnt+1
       try:
           with open(readPath, "r") as file:
               while True:
                   line = file.readline()
                   if not line:  # Break when EOF is reached
                       break
                   #print(line.strip())
                   parts = line.strip().split()
               
                   if len(parts) >= 4:
                       if(parts[0] == "White_Noise"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_White_Noise =  win_White_Noise +1
                       if(parts[0] == "Wiener_3D"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_Wiener_3D =  win_Wiener_3D +1
                       if(parts[0] == "CVM_3D"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_CVM_3D =  win_CVM_3D +1
                       if(parts[0] == "CAR1_uncoupled"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_CAR1_uncoupled =  win_CAR1_uncoupled +1
                       if(parts[0] == "CAR1_coupled"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_CAR1_coupled =  win_CAR1_coupled +1
                       if(parts[0] == "CAR2_uncoupled"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_CAR2_uncoupled =  win_CAR2_uncoupled +1
                       if(parts[0] == "CAR2_coupled"):
                           results.append((parts[0], float(parts[5])))
                           if(float(parts[5])==0):
                               win_CAR2_coupled =  win_CAR2_coupled +1
                           
           print(results)
       except:
           print("no readPath")
           cnt = cnt-1
           continue 
   #####################################################
   percent_CAR2_coupled = round(win_CAR2_coupled/cnt*100,3)
   percent_CAR2_uncoupled = round(win_CAR2_uncoupled/cnt*100,3)
   percent_CAR1_coupled = round(win_CAR1_coupled/cnt*100,3)
   percent_CAR1_uncoupled = round(win_CAR1_uncoupled/cnt*100,3)
   percent_White_Noise = round(win_White_Noise/cnt*100,3)
   percent_Wiener_3D = round(win_Wiener_3D/cnt*100,3)
   percent_CVM_3D= round(win_CVM_3D/cnt*100,3)
   print("best model as CAR2_coupled = %s percent" % percent_CAR2_coupled)
   outfile2.write("best model as CAR2_coupled = %s percent\n" % percent_CAR2_coupled)
   print("best model as CAR2_uncoupled = %s percent" % percent_CAR2_uncoupled)
   outfile2.write("best model as CAR2_uncoupled = %s percent\n" % percent_CAR2_uncoupled)
   print("best model as CAR1_coupled = %s percent" % percent_CAR1_coupled)
   outfile2.write("best model as CAR1_coupled = %s percent\n" % percent_CAR1_coupled)
   print("best model as CAR1_uncoupled = %s percent" % percent_CAR1_uncoupled)
   outfile2.write("best model as CAR1_uncoupled = %s percent\n" % percent_CAR1_uncoupled)
   print("best model as White_Noise = %s percent" % percent_White_Noise)
   outfile2.write("best model as White_Noise = %s percent\n" % percent_White_Noise)
   print("best model as Wiener_3D= %s percent" % percent_Wiener_3D)
   outfile2.write("best model as Wiener_3D = %s percent\n" % percent_Wiener_3D)
   print("best model as CVM_3D = %s percent" % percent_CVM_3D)
   outfile2.write("best model as CVM_3D = %s percent\n" % percent_CVM_3D)
   outfile2.close()


def bar_plot():
    # 1. Read the text file
    file_path = "%s_analysis/best_ARmodel_summary_%s.txt" % (inp,inp) 

    with open(file_path, "r") as f:
        text = f.read()

    # 2. Extract model names and percentages
    # Matches patterns like: "best model as <Model_Name> = <Number> percent"
    pattern = r"best model as\s+([A-Za-z0-9_]+)\s*=\s*([0-9.]+)\s*percent"
    matches = re.findall(pattern, text)

    models = [m[0] for m in matches]
    percentages = [float(m[1]) for m in matches]

    # 3. Create the bar chart
    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(models, percentages, color="#2b5c8f", edgecolor="black", width=0.6)

    # Add percentage labels directly above each bar
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),  # 4 points vertical offset
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # 4. Formatting and styling
    ax.set_ylabel("Best Model Selection (%)", fontsize=11)
    ax.set_title("Model Selection Comparison", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylim(0, 112)  # Extra headroom so the 100.0% label doesn't clip
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Clean up top/right spines and rotate x-labels for readability
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(rotation=25, ha="right", fontsize=10)

    plt.tight_layout()
    plt.savefig("%s_analysis/best_ARmodel_summary_%s.png" % (inp,inp), dpi=300)
    plt.show()

    
######################################################################
### MAIN function
######################################################################

    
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
            #readPath = "%s_analysis/ternary_mfcc.txt" % (inp)
            readPath = "%s_analysis/ternary.txt" % (inp)
            step = int(tm/bInt)+1
        if(ext == ".mp4"):
            readPath = "%s_analysis/ternary_video_raw.txt" % (inp)
            step = 2
        if(ext == ".txt"):
            readPath = "%s_analysis/ternary_norm_prelim.txt" % (inp)
            step = int(tm/stl)+1
        df = pd.read_csv(readPath, sep = ",")
        #print(df)
        #### eliminate window overlap in df #####
        smaller_df = df.iloc[::step].reset_index(drop=True)
        df = smaller_df
        writePath = "%s_analysis/model_test/mm_inf_%s.txt" % (inp,inp)
        outfile = open(writePath, "w")
        print("analyzing %s" % readPath)
        #print(df)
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
        if(ext != ".txt"):
            lst = os.listdir("%s_analysis/intervals/" % (inp)) # your directory path
        if(ext == ".txt"):
            lst = os.listdir("%s_analysis/texts/" % (inp)) # your directory path
        number_files = len(lst)
        print("number of files")
        print(number_files)
        if(ext != ".txt"):
            dir_list = os.listdir("%s_analysis/intervals/" % (inp))
        if(ext == ".txt"):
            dir_list = os.listdir("%s_analysis/texts/" % (inp))
        print(dir_list)
        cnt = 0
        
        # Configure logging error
        logging.basicConfig(filename="popstar_results/3D_ARfit_errors.log",level=logging.ERROR,format="%(asctime)s - %(levelname)s - %(message)s",)
        failed = []
        for fname in dir_list:
            print(fname)
            dirname = fname
            if not os.path.exists('%s_analysis/model_test/%s' % (inp,dirname)):
                os.mkdir('%s_analysis/model_test/%s' % (inp,dirname))
            if(ext == ".wav" or ext == ".mp3"):
                #readPath = "%s_analysis/ternary_mfcc_%s.txt" % (inp,dirname)
                readPath = "%s_analysis/ternary_%s.txt" % (inp,dirname)
                bInt = btInts[cnt]
                step = int(tm/bInt)+1
            if(ext == ".mp4"):
                readPath = "%s_analysis/ternary_video_raw_%s.txt" % (inp,dirname)
                step = 2
            if(ext == ".txt"):
                readPath = "%s_analysis/ternary_norm_prelim_%s.txt" % (inp,dirname)
                step = int(tm/stl)+1
            df = pd.read_csv(readPath, sep = ",")
            #print(df)
            #### eliminate window overlap in df #####
            smaller_df = df.iloc[::step].reset_index(drop=True)
            df = smaller_df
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
            try:
                analyze_3d_coupled_system(t, df, n_boot=15)
                failed.append({"id": dir_list, "status": "success", "fit": str(fname)})
            except (ValueError, np.linalg.LinAlgError, RuntimeError) as e:
                logging.exception(f"Fit failed for series {dir_list}: {fname}")
                failed.append({"id": dir_list, "status": "failed", "error": str(fname)})
                continue
            ##########################################
            outfile.close()
            shutil.copy2("%s_analysis/model_test/%s/mm_inf_%s.txt" % (inp,dirname,inp), "popstar_results/3Dmm_inf_%s_%s.txt" % (inp,dirname))
        cnt = cnt+1    
        ### make summary table ###
        summary_table()
        bar_plot()
        shutil.copy2("%s_analysis/best_ARmodel_summary_%s.txt" % (inp,inp), "popstar_results/best_ARmodel_summary_%s.txt" % (inp))
        shutil.copy2("%s_analysis/best_ARmodel_summary_%s.png" % (inp,inp), "popstar_results/best_ARmodel_summary_%s.png" % (inp))
        print("the following model fits failed to converge")
        print(failed)
        
    #######################################
    print("\nmodel testing is complete\n")
    
