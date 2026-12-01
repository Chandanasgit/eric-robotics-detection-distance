"""Numerical check of the rectified-stereo disparity-depth relation Z = f*B/d.

Two identical pinhole cameras, baseline B along x, optical axes parallel.
We project random 3D points into both cameras, measure the disparity
d = u_L - u_R, recover depth Z_hat = f*B/d, and compare with the true Z.
Also plots Z(d) and the depth error caused by a 1 px disparity error.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

F_PX, B_M, CX = 700.0, 0.12, 320.0      # focal length (px), baseline (m), principal point x
rng = np.random.default_rng(0)

# random 3D points in the left-camera frame (X right, Y down, Z forward)
P = np.column_stack([rng.uniform(-2, 2, 200), rng.uniform(-0.5, 1.0, 200),
                     rng.uniform(1.0, 15.0, 200)])

u_left = F_PX * P[:, 0] / P[:, 2] + CX                 # left camera at x = 0
u_right = F_PX * (P[:, 0] - B_M) / P[:, 2] + CX        # right camera shifted by +B
disp = u_left - u_right                                # = f*B/Z
Z_hat = F_PX * B_M / disp

print(f"f = {F_PX} px, B = {B_M} m")
print(f"max |Z_hat - Z| = {np.abs(Z_hat - P[:, 2]).max():.2e} m (should be ~0)")

# sensitivity: dZ = Z^2 / (f*B) * dd
Z = np.linspace(1, 15, 200)
err_1px = Z ** 2 / (F_PX * B_M) * 1.0

Path("results").mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(F_PX * B_M / Z, Z)
ax[0].scatter(disp, P[:, 2], s=6, c="r", label="simulated points")
ax[0].set_xlabel("disparity d (px)"); ax[0].set_ylabel("depth Z (m)")
ax[0].set_title("Z = f*B/d"); ax[0].legend()
ax[1].plot(Z, err_1px)
ax[1].set_xlabel("depth Z (m)"); ax[1].set_ylabel("depth error (m)")
ax[1].set_title("Error from a 1 px disparity error")
plt.tight_layout()
plt.savefig("results/disparity_depth.png", dpi=120)
print("Saved results/disparity_depth.png")
print(f"Error for 1 px disparity error at Z=5 m: {5**2/(F_PX*B_M):.2f} m, at Z=10 m: {10**2/(F_PX*B_M):.2f} m")
