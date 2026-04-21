# -*- coding: utf-8 -*-
"""
Created on Mon Apr 20 10:57:28 2026

@author: Computer
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import statsmodels.api as sm
import os

# ----------------------------
# LOAD DATA (with path check)
# ----------------------------
file_path = r"C:\Users\Computer\Downloads\nbaShots19_20.csv"


if not os.path.exists(file_path):
    # List files in Downloads to help find the correct name
    downloads = r"C:/Users/Computer/Downloads"
    csv_files = [f for f in os.listdir(downloads) if f.endswith(".csv")]
    print("CSV files found in Downloads folder:")
    for f in csv_files:
        print(" -", f)
    raise FileNotFoundError(f"Could not find: {file_path}\nCheck the filenames printed above.")

df = pd.read_csv(file_path)
print("File loaded successfully! Shape:", df.shape)

# -----------------------
# CLEAN DATA
# -----------------------
df = df.dropna()

# -----------------------
# SUMMARY STATISTICS
# -----------------------
fg_pct = df["SHOT_MADE_FLAG"].mean()
print("Overall FG%:", fg_pct)

shot_type_pct = df.groupby("SHOT_TYPE")["SHOT_MADE_FLAG"].mean()
print("\nFG% by shot type:")
print(shot_type_pct)

distance_pct = df.groupby("SHOT_ZONE_RANGE")["SHOT_MADE_FLAG"].mean()
print("\nFG% by distance:")
print(distance_pct)

# -----------------------
# REGRESSION ANALYSIS
# -----------------------
X = sm.add_constant(df[["SHOT_DISTANCE"]])
y = df["SHOT_MADE_FLAG"]

model = sm.OLS(y, X).fit()
print("\nRegression Results:")
print(model.summary())