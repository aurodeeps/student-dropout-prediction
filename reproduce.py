#runs the tests, reruns the baseline and checks it matches the saved table, then prints the final test results (saved, since the test set is only used once)

import subprocess
import sys
import pandas as pd

def run(cmd):
    print("\nrunning:", " ".join(cmd))
    if subprocess.run(cmd).returncode != 0:
        sys.exit("failed: " + " ".join(cmd))

run([sys.executable, "-m", "pytest", "-q"])

old = pd.read_csv("results/baseline_table.csv")
run([sys.executable, "scripts/run_baseline.py"])
new = pd.read_csv("results/baseline_table.csv")

cols = ["macro_F1", "accuracy", "cv_macro_F1_mean"]
diff = (old[cols] - new[cols]).abs().max().max()
if diff > 0.0001:
    sys.exit(f"baseline does not match (diff {diff:.4f})")
print("\nbaseline matches")

final = pd.read_csv("results/m5_final_test_table.csv")
print("\nfinal test results:")
print(final[["feature_set", "model", "macro_F1_mean", "ci95_low", "ci95_high"]].to_string(index=False))