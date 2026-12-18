import glob
import os
import pandas as pd

with open("00README.txt", "r", encoding="utf-8", errors="ignore") as f:
    print("=== 00README.txt ===")
    print(f.read())

home_files = glob.glob("metadata/**/*home*.csv", recursive=True)
print("\n=== Home Metadata Files ===", home_files)

home = pd.read_csv(home_files[0])
print("Total homes:", len(home))
print("Columns:", list(home.columns))

if "study_class" in home.columns:
    print("\nstudy_class counts:")
    print(home["study_class"].value_counts(dropna=False))

for start_col, end_col in [("start_time", "end_time"), ("starttime", "endtime")]:
    if start_col in home.columns and end_col in home.columns:
        s = pd.to_datetime(home[start_col], dayfirst=True, errors="coerce")
        e = pd.to_datetime(home[end_col], dayfirst=True, errors="coerce")
        days = (e - s).dt.total_seconds() / 86400
        print(f"\nParticipation duration (days): mean={days.mean():.1f}, median={days.median():.1f}, min={days.min():.1f}, max={days.max():.1f}")

for folder in ["household_sensors", "auxiliarydata", "documentation"]:
    sample_files = sorted(glob.glob(f"{folder}/**/*", recursive=True))
    files_only = [p for p in sample_files if os.path.isfile(p)]
    print(f"\n=== {folder} ({len(files_only)} files) ===")
    for p in files_only[:10]:
        print(" ", p)
