# Epipolar geometry: disparity-depth relation

## Setup
Two identical pinhole cameras with focal length `f` (pixels), parallel optical axes and baseline `B` along the x-axis (a **rectified stereo pair**). The left camera centre is at the origin, the right camera centre at `(B, 0, 0)`. A world point is `P = (X, Y, Z)` in the left camera frame.

## Projection
Pinhole projection (principal point `c_x`):

- Left image: `u_L = f * X / Z + c_x`
- Right image: the point in the right camera frame is `(X - B, Y, Z)`, so `u_R = f * (X - B) / Z + c_x`
- Both images share the same row: `v_L = v_R = f * Y / Z + c_y`

## Epipolar constraint
The two camera centres and `P` span the epipolar plane. For a rectified pair this plane meets both image planes in horizontal lines, so the epipolar lines are image rows and the fundamental matrix is

```
F = [[0, 0, 0], [0, 0, -1], [0, 1, 0]]      (x_R^T F x_L = 0  <=>  v_L = v_R)
```

Matching therefore only needs a 1-D search along the row.

## Disparity-depth relation
Disparity `d = u_L - u_R`:

```
d = f*X/Z - f*(X - B)/Z = f * B / Z
```

so

```
Z = f * B / d
```

Depth is inversely proportional to disparity: near objects have large disparity, far objects small.

## Depth uncertainty
Differentiating `Z = f*B/d` with respect to `d`:

```
dZ = -(f*B / d^2) dd = -(Z^2 / (f*B)) dd
```

The depth error from a fixed disparity error `dd` grows with the **square** of the depth, and shrinks with a larger baseline or focal length. Example, `f = 700 px`, `B = 0.12 m`, `dd = 1 px`: the error is 0.30 m at Z = 5 m and 1.19 m at Z = 10 m.

## Link to this project
`src/distance.py` uses a single camera (monocular), so it cannot use `Z = f*B/d`. It uses the similar-triangles relation `Z = f * H_real / h_px` instead, which needs a known object height. With a stereo pair, `Z = f*B/d` needs no object-size assumption, and the two methods could be fused. `scripts/epipolar_depth.py` verifies the relation numerically.
