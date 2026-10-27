"""Reference SEN0581 / MaixSense-A010 depth-corruption model (numpy sketch, NOT repo code).

Input: clean radial (or planar) depth in metres from a 100x100 ray cast (H x W), the ray directions'
incidence cosine to the hit surface (optional), and a per-camera parameter dict drawn once per episode.
Output: what the host would decode from the 8-bit stream, in metres, with 0.0 = invalid.
Every number is a RANGE grounded in the sources listed in the findings; values marked GUESS need the bench.
"""
import numpy as np

PARAM_RANGES = {
    # geometry / intrinsics (100x100 grid)
    "f_px":            (71.0, 87.0),    # 70x60 datasheet -> fx 71.4 / fy 86.6; jconnell measured 76.1 (66.6 deg)
    "pp_offset_px":    (-3.0, 3.0),     # GUESS until AT+COEFF? u0,v0 read per unit
    "k1":              (-0.05, 0.05),   # GUESS; datasheet 'TOF Distortion < 2.5%'
    # range gates
    "near_m":          (0.15, 0.20),    # DFRobot 0.15 vs Sipeed 0.2
    "far_m":           (1.5, 2.5),      # DFRobot 1.5 vs Sipeed 2.5 (UNIT=0 encoding ceiling = 2.5 m)
    # depth error
    "scale_err":       (-0.01, 0.01),   # '<=1% / <=1cm' accuracy, per camera per episode
    "bias_m":          (-0.01, 0.01),
    "sigma0_m":        (0.003, 0.010),  # GUESS: temporal noise floor
    "sigma_d2":        (0.002, 0.010),  # GUESS: extra sigma per m^2 (iToF SNR ~ 1/d^2)
    "grazing_cos_min": (0.17, 0.34),    # GUESS: drop pixels with incidence > 70-80 deg
    "p_drop":          (0.00, 0.03),    # GUESS: random invalid pixels
    "p_edge_mix":      (0.3, 1.0),      # GUESS: share of depth-edge pixels that become mixed (flying) pixels
    "edge_thresh_m":   (0.05, 0.10),
    # quantisation: UNIT=0 -> mm=(p/5.1)^2; UNIT=k -> mm=k*p
    "unit":            0,
}

def sample_params(rng):
    return {k: (rng.uniform(*v) if isinstance(v, tuple) else v) for k, v in PARAM_RANGES.items()}

def encode_decode(d_m, unit):
    mm = d_m * 1000.0
    if unit == 0:
        p = np.clip(np.round(5.1 * np.sqrt(np.maximum(mm, 0))), 0, 255)
        return (p / 5.1) ** 2 / 1000.0, p
    p = np.clip(np.round(mm / unit), 0, 255)
    return p * unit / 1000.0, p

def corrupt(d, P, rng, cos_inc=None):
    d = d.copy()
    valid = np.isfinite(d) & (d > 0)
    # mixed / flying pixels at depth discontinuities: blend with the 4-neighbour that differs most
    pad = np.pad(d, 1, mode="edge")
    nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    diff = np.abs(nb - d[None]); far_nb = np.take_along_axis(nb, diff.argmax(0)[None], 0)[0]
    edge = diff.max(0) > P["edge_thresh_m"]
    mix = edge & (rng.random(d.shape) < P["p_edge_mix"])
    a = rng.random(d.shape)
    d = np.where(mix, a * d + (1 - a) * far_nb, d)
    # calibration error + temporal noise
    d = d * (1 + P["scale_err"]) + P["bias_m"]
    sigma = P["sigma0_m"] + P["sigma_d2"] * d ** 2
    d = d + rng.standard_normal(d.shape) * sigma
    # invalidity
    if cos_inc is not None:
        valid &= cos_inc > P["grazing_cos_min"]
    valid &= rng.random(d.shape) >= P["p_drop"]
    valid &= (d >= P["near_m"]) & (d <= P["far_m"])
    d_q, p = encode_decode(d, int(P["unit"]))
    valid &= p < 255           # 255 = saturated / beyond ceiling (jconnell treats >=255 as invalid)
    return np.where(valid, d_q, 0.0)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    P = sample_params(rng)
    # synthetic: ground ramp 0.9..2.4 m with a 'leg' plank at 0.6 m in columns 45-48
    d = np.tile(np.linspace(0.9, 2.4, 100)[:, None], (1, 100))
    d[:, 45:49] = 0.6
    out = corrupt(d, P, rng)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in P.items()})
    print("invalid frac", round(float((out == 0).mean()), 3), "| leg col 46 median", round(float(np.median(out[:, 46][out[:, 46] > 0])), 4),
          "| mixed px in cols 44/49 between 0.65 and 0.85 m:", int(((out[:, [44, 49]] > 0.65) & (out[:, [44, 49]] < 0.85)).sum()))
