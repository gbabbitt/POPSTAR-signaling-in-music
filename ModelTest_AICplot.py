# -*- coding: utf-8 -*-
import getopt, sys # Allows for command line arguments
import os
import glob
import re
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import multiprocessing


MODELS = [
    "CAR1_coupled",
    "CAR2_coupled",
    "CAR1_uncoupled",
    "CAR2_uncoupled",
    "CVM_3D",
    "Wiener_3D",
    "White_Noise",
]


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
    
if(met == "no"):
    print("CES stability calculations are not valid unless beat tracking is were used.\n")
    exit()


######################################################
#### define functions
######################################################

def parse_delta_aic(filepath: str | Path) -> dict[str, float]:
    """Extract Delta_AIC values for the 7 models from a single output file."""
    text = Path(filepath).read_text(encoding="utf-8")

    # Isolate section [1] up to the next bracketed section header (e.g., [2] or)
    sec1_match = re.search(r"\[1\].*?(?=\n\s*\[\d+\]|\Z)", text, flags=re.DOTALL)
    section_text = sec1_match.group(0) if sec1_match else text

    # Strip quotation marks around negative numbers (e.g., "-1241.40" -> -1241.40)
    cleaned = section_text.replace('"', "").replace("'", "")

    # Match: ModelName  k  LogLik  AIC  BIC  Delta_AIC  Delta_BIC
    num = r"[-+]?\d+(?:\.\d+)?"
    pattern = re.compile(
        rf"\b({'|'.join(map(re.escape, MODELS))})\s+"
        rf"({num})\s+({num})\s+({num})\s+({num})\s+({num})\s+({num})"
    )

    results = {}
    for match in pattern.finditer(cleaned):
        model_name = match.group(1)
        delta_aic = float(match.group(6))
        results[model_name] = delta_aic

    if len(results) != len(MODELS):
        missing = set(MODELS) - set(results)
        raise ValueError(f"Missing models in {filepath}: {missing}")

    return results


def analyze_and_plot(file_pattern: str, output_fig: str = "delta_aic_ranks.png"):
    files = sorted(glob.glob(file_pattern))
    if not files:
        raise FileNotFoundError(f"No files matched pattern: {file_pattern}")

    # 1. Extract Delta_AIC across all n files
    records = [parse_delta_aic(f) for f in files]
    df_delta_aic = pd.DataFrame(records)[MODELS]

    # 2. Convert Delta_AIC to ranks per file (1 = best/lowest Delta_AIC, 7 = worst)
    # method='min' assigns the same top rank in case of exact ties
    df_ranks = df_delta_aic.rank(axis=1, method="min").astype(int)

    # 3. Compute percentage of files each model achieved Ranks 1 through 7
    rank_cols = list(range(1, len(MODELS) + 1))
    pct_df = pd.DataFrame(index=MODELS, columns=rank_cols, dtype=float)
    for r in rank_cols:
        pct_df[r] = (df_ranks == r).mean(axis=0) * 100.0

    # Sort models on the chart by highest Rank 1 percentage, then Rank 2, etc.
    pct_df = pct_df.sort_values(by=rank_cols, ascending=False)

    print(f"Processed {len(files)} files.\n")
    print("Percentage of runs at each Rank (1 = Best, 7 = Worst):")
    print(pct_df.round(2))

    # 4. Plot 100% Stacked Horizontal Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = plt.cm.viridis_r(np.linspace(0.1, 0.9, len(rank_cols)))

    left = np.zeros(len(pct_df))
    y_pos = np.arange(len(pct_df))

    for idx, r in enumerate(rank_cols):
        widths = pct_df[r].values
        bars = ax.barh(
            y_pos,
            widths,
            left=left,
            height=0.65,
            label=f"Rank {r}",
            color=colors[idx],
            edgecolor="white",
            linewidth=0.8,
        )

        # Add percentage labels inside segments >= 6% wide
        for bar, w in zip(bars, widths):
            if w >= 6.0:
                text_color = "white" if idx < 4 else "black"
                ax.text(
                    bar.get_x() + w / 2.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{w:.1f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )
        left += widths

    ax.set_yticks(y_pos)
    ax.set_yticklabels(pct_df.index, fontsize=10, fontweight="bold")
    ax.invert_yaxis()  # Top-ranked model at the top
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of Files (%)", fontsize=11)
    ax.set_title(
        f"Model Rank Distribution by $\\Delta$AIC (n = {len(files)} files)",
        fontsize=13,
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        title="$\\Delta$AIC Rank (1 = Best)",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )

    plt.tight_layout()
    plt.savefig("%s_analysis/all_ARmodel_summary_AIC_%s.png" % (inp,inp), dpi=300, bbox_inches="tight")
    plt.show()

    return df_delta_aic, df_ranks, pct_df


if __name__ == "__main__":
    # Update this glob pattern to point to your n output files
    df_aic, df_ranks, pct_table = analyze_and_plot("popstar_results/3Dmm_inf*.txt")
    shutil.copy2("%s_analysis/all_ARmodel_summary_AIC_%s.png" % (inp,inp), "popstar_results/all_ARmodel_summary_AIC_%s.png" % (inp))
