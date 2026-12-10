"""
student_data_gen.py
-------------------
Generates a realistic synthetic dataset for the Student Exam Performance
Predictor and saves it to data/student_exam.csv.

Features
--------
study_hours_per_week        : 0 – 40  (hrs)
attendance_pct              : 0 – 100 (%)
prev_test_avg               : 0 – 100 (score)
assignment_completion_rate  : 0 – 100 (%)
class_participation_score   : 1 – 10

Target
------
pass  : 1 if student passes, 0 otherwise
"""

import pathlib
import numpy as np
import pandas as pd

SEED = 42
N = 2000

rng = np.random.default_rng(SEED)

ROOT = pathlib.Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT = DATA_DIR / "student_exam.csv"


def _clip(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(arr, lo, hi)


def generate(n: int = N) -> pd.DataFrame:
    # ---- raw features -------------------------------------------------------
    study_hours = _clip(rng.normal(15, 7, n), 0, 40)
    attendance  = _clip(rng.normal(72, 18, n), 0, 100)
    prev_avg    = _clip(rng.normal(65, 15, n), 0, 100)
    assign_rate = _clip(rng.normal(75, 20, n), 0, 100)
    particip    = _clip(rng.normal(5.5, 2, n), 1, 10)

    # ---- deterministic pass probability (logistic curve) --------------------
    # Weights chosen so ~65 % of students pass (realistic split).
    # Features are centred around their means before multiplying so the
    # intercept directly controls the base pass-rate.
    logit = (
        0.60                              # intercept  → ~65 % pass at means
        + 0.10  * (study_hours - 15)      # +1 hr/wk raises odds
        + 0.025 * (attendance  - 72)      # +1 ppt attendance
        + 0.040 * (prev_avg    - 65)      # +1 point on prev tests
        + 0.020 * (assign_rate - 75)      # +1 ppt completion
        + 0.18  * (particip    - 5.5)     # +1 participation point
    )
    prob_pass = 1 / (1 + np.exp(-logit))

    # Introduce a small amount of noise so the boundary isn't razor-sharp
    noise = rng.normal(0, 0.05, n)
    prob_pass = np.clip(prob_pass + noise, 0, 1)

    pass_label = (rng.uniform(0, 1, n) < prob_pass).astype(int)

    df = pd.DataFrame({
        "study_hours_per_week":       np.round(study_hours, 1),
        "attendance_pct":             np.round(attendance, 1),
        "prev_test_avg":              np.round(prev_avg, 1),
        "assignment_completion_rate": np.round(assign_rate, 1),
        "class_participation_score":  np.round(particip, 1),
        "pass":                       pass_label,
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv(OUTPUT, index=False)
    n_pass = df["pass"].sum()
    n_fail = len(df) - n_pass
    print(f"Dataset saved → {OUTPUT}")
    print(f"  Rows : {len(df)}")
    print(f"  Pass : {n_pass} ({n_pass/len(df)*100:.1f} %)")
    print(f"  Fail : {n_fail} ({n_fail/len(df)*100:.1f} %)")
