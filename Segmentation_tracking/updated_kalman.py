import pandas as pd
import numpy as np
from filterpy.kalman import KalmanFilter

# ==================================
# LOAD CSV
# ==================================

df = pd.read_csv("crack_features.csv")

# ==================================
# KALMAN FILTER
# State:
# [Length, Width, dLength, dWidth]
# ==================================

kf = KalmanFilter(dim_x=4, dim_z=2)

kf.x = np.array([
    df["length_pixels"][0],
    df["width_pixels"][0],
    0,
    0
])

kf.F = np.array([
    [1,0,1,0],
    [0,1,0,1],
    [0,0,1,0],
    [0,0,0,1]
])

kf.H = np.array([
    [1,0,0,0],
    [0,1,0,0]
])

kf.P *= 100

kf.R = np.array([
    [5,0],
    [0,1]
])

kf.Q = np.eye(4) * 0.01

results = []

# ==================================
# RUN FILTER
# ==================================

for _, row in df.iterrows():

    measurement = np.array([
        row["length_pixels"],
        row["width_pixels"]
    ])

    kf.predict()
    kf.update(measurement)

    results.append([
        row["frame"],
        kf.x[0],   # length
        kf.x[1],   # width
        kf.x[2],   # growth rate length
        kf.x[3]    # growth rate width
    ])

# ==================================
# SAVE
# ==================================

out = pd.DataFrame(
    results,
    columns=[
        "frame",
        "filtered_length",
        "filtered_width",
        "length_growth_rate",
        "width_growth_rate"
    ]
)

out.to_csv(
    "kalman_results.csv",
    index=False
)

print(out.tail())

# ==================================
# FUTURE PREDICTION
# ==================================

print("\nFuture Prediction:\n")

for i in range(10):

    kf.predict()

    print(
        f"Future Frame {i+1}: "
        f"Length={kf.x[0]:.2f}, "
        f"Width={kf.x[1]:.2f}"
    )