"""
tower_deconvolution.py
Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-12-10

Wiener deconvolution of the tower map with the synthesized beam measured on
the Moon. The Moon (HEALPix, Nside=512, RING, centered on the north pole) is
projected onto a flat grid with the same pixel size as the tower map and used
as kernel. The tower map (regular az-el grid, cos(el) already included) is
padded, filtered in Fourier space and cropped back.
"""
# %% libraries
import numpy as np
import healpy as hp
import scipy as scp
import matplotlib.pyplot as plt
import pickle
from scipy.optimize import curve_fit
from scipy.interpolate import RegularGridInterpolator


from my_themes import set_theme
set_theme('terminal')
plt.ion()

# ----------------------------------------------------------------- parameters
KERNEL_HALF = 14.0       # deg, kernel half-size (includes the secondary peaks)
SIGMA_CLIP = 4.0         # kernel pixels below SIGMA_CLIP * sigma are set to 0
REG = 1e-2               # Wiener regularization (noise/signal), scan by hand
FLIP_UD, FLIP_LR = True, False   # kernel orientation, to be checked vs the tower


def mad_sigma(x):
    """
    Robust noise sigma from the median absolute deviation.
    """
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def gauss2d(xy, A, x0, y0, sigma1, sigma2, theta, c):
    """
    Rotated elliptical 2D Gaussian
    """
    x, y = xy
    u = (x - x0) * np.cos(theta) + (y - y0) * np.sin(theta)
    v = -(x - x0) * np.sin(theta) + (y - y0) * np.cos(theta)
    return A * np.exp(-0.5 * (u / sigma1) ** 2 - 0.5 * (v / sigma2) ** 2) + c


def gauss2d_ring(xy, A, x0, y0, sigma1, sigma2, theta, c, Ar, r0, s):
    """
    Rotated elliptical 2D Gaussian + circular Gaussian ring, same centre.

    The ring is a radial Gaussian profile peaking at r = r0 with width s,
    and models the shoulder around the central peak.
    """
    x, y = xy
    r = np.hypot(x - x0, y - y0)
    ring = Ar * np.exp(-0.5 * ((r - r0) / s) ** 2)
    return gauss2d(xy, A, x0, y0, sigma1, sigma2, theta, c) + ring


def fit_peak(X, Y, img, x0, y0, w, sig_noise):
    """
    Fit one peak in a square window of half-size w (deg) around (x0, y0).
    Returns popt, perr, chi2_red, and the window data (xs, ys, zs).
    """
    # Window selection
    sel = (np.abs(X - x0) < w) & (np.abs(Y - y0) < w) & np.isfinite(img)
    xs, ys, zs = X[sel], Y[sel], img[sel]

    # Offset: median of the pixels near the window border, where the peak has decayed
    border = np.maximum(np.abs(xs - x0), np.abs(ys - y0)) > 0.8 * w
    c0 = np.median(zs[border])

    # Intensity-weighted moments -> centroid and covariance matrix
    wgt = np.clip(zs - c0, 0, None)
    xm = np.sum(wgt * xs) / wgt.sum()
    ym = np.sum(wgt * ys) / wgt.sum()
    dx, dy = xs - xm, ys - ym
    C = np.array([[np.sum(wgt * dx * dx), np.sum(wgt * dx * dy)],
                  [np.sum(wgt * dx * dy), np.sum(wgt * dy * dy)]]) / wgt.sum()

    # Eigenvalues ascending: axis 1 is the major axis, theta its direction
    lam, vec = np.linalg.eigh(C)
    s2_0, s1_0 = np.sqrt(lam)
    theta0 = np.arctan2(vec[1, 1], vec[0, 1])
    p0 = [zs.max() - c0, xm, ym, s1_0, s2_0, theta0, c0]

    # Bounds: centre inside the window, theta within an interval of width pi
    lower = [0.0,    x0 - w, y0 - w, 0.05, 0.05, theta0 - np.pi / 2, -np.inf]
    upper = [np.inf, x0 + w, y0 + w, w,    w,    theta0 + np.pi / 2,  np.inf]

    # curve_fit with bounds requires p0 strictly inside them
    eps = 1e-6
    p0 = np.clip(p0, np.array(lower) + eps, np.array(upper) - eps)

    popt, pcov = curve_fit(
        gauss2d, np.vstack((xs, ys)), zs, p0=p0,
        sigma=np.full_like(zs, sig_noise), absolute_sigma=True,
        bounds=(lower, upper),
    )
    perr = np.sqrt(np.diag(pcov))

    # Reduced chi-square on the window pixels
    res = zs - gauss2d(np.vstack((xs, ys)), *popt)
    chi2_red = np.sum((res / sig_noise) ** 2) / (zs.size - len(popt))
    return popt, perr, chi2_red, (xs, ys, zs)


def fit_peak2(X, Y, img, p0, lower, upper, w, sig_noise):
    """
    Fit one peak in a square window of half-size w (deg) centred on the
    hand-picked position (p0[1], p0[2]).
    p0, lower, upper: [A, x0, y0, sigma1, sigma2, theta, c].
    Returns popt, perr, chi2_red, and the window data (xs, ys, zs).
    """
    # Window selection around the hand-picked centre
    sel = (np.abs(X - p0[1]) < w) & (np.abs(Y - p0[2]) < w) & np.isfinite(img)
    xs, ys, zs = X[sel], Y[sel], img[sel]

    popt, pcov = curve_fit(
        gauss2d, np.vstack((xs, ys)), zs, p0=p0,
        sigma=np.full_like(zs, sig_noise), absolute_sigma=True,
        bounds=(lower, upper),
    )
    perr = np.sqrt(np.diag(pcov))

    # Reduced chi-square on the window pixels
    res = zs - gauss2d(np.vstack((xs, ys)), *popt)
    chi2_red = np.sum((res / sig_noise) ** 2) / (zs.size - len(popt))
    return popt, perr, chi2_red, (xs, ys, zs)


def fit_peak_ring(X, Y, img, p0, lower, upper, w, sig_noise):
    """
    Fit one peak in a square window of half-size w (deg) centred on the
    hand-picked position (p0[1], p0[2]).
    p0, lower, upper: [A, x0, y0, sigma1, sigma2, theta, c, Ar, r0, s].
    Returns popt, perr, chi2_red, and the window data (xs, ys, zs).
    """
    # Window selection around the hand-picked centre
    sel = (np.abs(X - p0[1]) < w) & (np.abs(Y - p0[2]) < w) & np.isfinite(img)
    xs, ys, zs = X[sel], Y[sel], img[sel]

    popt, pcov = curve_fit(
        gauss2d_ring, np.vstack((xs, ys)), zs, p0=p0,
        sigma=np.full_like(zs, sig_noise), absolute_sigma=True,
        bounds=(lower, upper),
    )
    perr = np.sqrt(np.diag(pcov))

    # Reduced chi-square on the window pixels
    res = zs - gauss2d_ring(np.vstack((xs, ys)), *popt)
    chi2_red = np.sum((res / sig_noise) ** 2) / (zs.size - len(popt))
    return popt, perr, chi2_red, (xs, ys, zs)

def no_offset(p):
    p = np.array(p, copy=True)
    p[6] = 0.0   # c, same index in gauss2d and gauss2d_ring
    return p


# -----------------------------------------------------------------------------
# %% tower_map 
import json
import re
from bs4 import BeautifulSoup
import base64

DTYPE_MAP = {
    "i1": np.int8,
    "u1": np.uint8,
    "i2": np.int16,
    "u2": np.uint16,
    "i4": np.int32,
    "u4": np.uint32,
    "i8": np.int64,
    "u8": np.uint64,
    "f4": np.float32,
    "f8": np.float64,
}

def decode_axis(val):
        if isinstance(val, dict) and "bdata" in val and "dtype" in val:
            raw = base64.b64decode(val["bdata"])
            return np.frombuffer(raw, dtype=DTYPE_MAP[val["dtype"]]).tolist()
        return val or []


def read_sofia(html_file): 
    with open(html_file, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    for script in soup.find_all("script"):
        txt = script.string or ""
        if "Plotly.newPlot" in txt:
            match = re.search(r"Plotly\.newPlot\([^,]+,\s*(\[.*?\])\s*,\s*\{", txt, re.S)
            if match:
                traces = json.loads(match.group(1))
                for t in traces:
                    x = np.asarray(decode_axis(t.get("x")))
                    y = np.asarray(decode_axis(t.get("y")))
                    z = np.asarray(decode_axis(t.get("z")))

    return x, y, z

az, el, signal = read_sofia("raster_TES95_2026_11_28_1deg_s.html")
signal = signal.reshape(len(el), len(az))

az_mask = (az >= -20) & (az <= 40)
el_mask = el <= 61
tower  = signal[el_mask][:, az_mask]
sky = signal[el>61][:, az_mask]
az = az[az_mask]
el = el[el_mask]

x_old = el - el.min()
n_points = int(round((x_old[-1] - x_old[0]) / 0.1)) + 1
x_new = np.linspace(x_old[0], x_old[-1], n_points)
el = np.interp(x_new, x_old, el)

# inputs: az (Nx,), el (Ny,), tower (Ny, Nx), row 0 = minimum elevation
dpix = az[1] - az[0]                          # deg, assumed equal along el

tower = tower - np.nanmedian(sky)
Ny, Nx = tower.shape

fig, ax = plt.subplots()
im = ax.imshow(tower, extent=[az.min(), az.max(), el.min(), el.max()], origin="lower", aspect="auto") #norm=LogNorm(vmin=np.min(signal), vmax=11))
ax.set_xlabel("Azimuth")
ax.set_ylabel("Elevation")




dpix = 0.1 # deg
nx = int(np.floor((az.max() - az.min()) / dpix)) + 1
ny = int(np.floor((el.max() - el.min()) / dpix)) + 1
az_new = az.min() + dpix * np.arange(nx)
el_new = el.min() + dpix * np.arange(ny)


interp = RegularGridInterpolator((el, az), tower, method="linear", bounds_error=False, fill_value=np.nan)
El_new, Az_new = np.meshgrid(el_new, az_new, indexing="ij")
tower = interp((El_new, Az_new))              # (ny, nx)
az, el = az_new, el_new
Xt, Yt = np.meshgrid(az, el)

tower = tower - np.nanmedian(sky)
Ny, Nx = tower.shape

fig, ax = plt.subplots()
im = ax.pcolormesh(Xt, Yt, tower, shading="auto")
ax.set_xlabel("Azimuth [deg]")
ax.set_ylabel("Elevation [deg]")



# ---------------------------------------------------------------------------
# %% Moon 
TESNum, moon = pickle.load(open("2026-11-17_set_nside512_zenith_det_tshift-0.87_boresight-2.5_TES96.pkl", "rb" ))
moon = moon.flatten()
moon[moon==0] = hp.UNSEEN
npix_k = 2 * int(round(KERNEL_HALF / dpix)) + 1 # odd: peak on central pixel
moon = hp.gnomview(moon, rot=[0,90], min=-5e3, max=2e4, return_projected_map=True, xsize=npix_k, reso=dpix * 60.0, no_plot=False)
moon = np.ma.filled(moon, np.nan)
if FLIP_UD:
    moon = np.flipud(moon)
moon= moon - np.nanmedian(moon)   # Subtract the sky median
sig_noise = mad_sigma(moon[np.isfinite(moon)])   # Noise per pixel from the MAD of the finite pixels

c = (npix_k - 1) / 2
x = (np.arange(npix_k) - c) * 0.1     # deg, offset orizzontale
y = (np.arange(npix_k) - c) * 0.1     # deg, offset verticale (verso da verificare)
X, Y = np.meshgrid(x, y)              # (N, N)

fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, moon, vmin=-5e3, vmax=5e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")

# Pixel position of the maximum (row, col) -> coordinates in deg
iy, ix = np.unravel_index(np.nanargmax(moon), moon.shape)
print(X[iy, ix], Y[iy, ix])

# Central peak gaussian fit
#          A      x0     y0     sigma1 sigma2 theta     c      
p0    = [np.nanmax(moon),  0.0,  0.0,  0.38,  0.38,  0.0, 0.0]
lower = [4e4, -0.3, -0.3,  0.20,  0.20, -np.pi/2, -2e3]
upper = [6e4,  0.3,  0.3,  1.00,  1.00,  np.pi/2,  2e3]

popt, perr, chi2_red, win = fit_peak2(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

central = gauss2d(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
central_peak_noring = gauss2d(np.vstack((X.ravel(), Y.ravel())), *no_offset(popt)).reshape(X.shape)
ax.contour(X, Y, central, colors='white', levels=3)

res = moon - central
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=1.7e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")


# Radial profile of the residuals around the fitted centre
r = np.hypot(X - popt[1], Y - popt[2])
edges = np.arange(0.7, 5.0, 0.1)
radial_means = []
for r_in, r_out in zip(edges[:-1], edges[1:]):
    ring = (r > r_in) & (r < r_out)
    radial_means.append(np.nanmean(res[ring]))
    print(r_in, r_out, radial_means[-1])
fig, ax = plt.subplots()
ax.plot(edges[1:], radial_means)
ax.set_title("Radial profile of the residuals around the fitted center of the central peak")
ax.set_xlabel("Degrees")
ax.set_ylabel("Residuals")

# Azimuthal test: mean residual in 8 sectors of the 1.2-2.4 deg band
phi = np.arctan2(Y - popt[2], X - popt[1])
band = (r > 1.2) & (r < 2.4)
sector_edges = np.linspace(-np.pi, np.pi, 9)
for a, b in zip(sector_edges[:-1], sector_edges[1:]):
    sec = band & (phi >= a) & (phi < b)
    print(np.degrees(a), np.degrees(b), np.nanmean(res[sec]))



# Central peak gaussian + ring fit
#          A      x0     y0     sigma1 sigma2 theta     c      Ar     r0    s
p0    = [5.1e4,  0.02,  0.05,  0.42,  0.42,  0.0,     -200,  1500,  1.45, 0.4]
lower = [2.0e4, -0.30, -0.25,  0.20,  0.20, -np.pi/2, -2e3,  0,     0.8,  0.1]
upper = [8.0e4,  0.30,  0.35,  1.00,  1.00,  np.pi/2,  2e3,  5e3,   2.5,  1.0]
popt, perr, chi2_red, win = fit_peak_ring(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

central_ring = gauss2d_ring(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
ax.contour(X, Y, central_ring, colors='white', levels=3)

res = moon - central_ring
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=1.7e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")


# Radial profile of the residuals around the fitted centre
r = np.hypot(X - popt[1], Y - popt[2])
edges = np.arange(0.7, 5.0, 0.1)
radial_means = []
for r_in, r_out in zip(edges[:-1], edges[1:]):
    ring = (r > r_in) & (r < r_out)
    radial_means.append(np.nanmean(res[ring]))
    print(r_in, r_out, radial_means[-1])
fig, ax = plt.subplots()
ax.plot(edges[1:], radial_means)
ax.set_title("Radial profile of the residuals around the fitted center of the central peak")
ax.set_xlabel("Degrees")
ax.set_ylabel("Residuals")
ax.set_ylim(-1000,1550)

# Azimuthal test: mean residual in 8 sectors of the 1.2-2.4 deg band
phi = np.arctan2(Y - popt[2], X - popt[1])
band = (r > 1.2) & (r < 2.4)
sector_edges = np.linspace(-np.pi, np.pi, 9)
for a, b in zip(sector_edges[:-1], sector_edges[1:]):
    sec = band & (phi >= a) & (phi < b)
    print(np.degrees(a), np.degrees(b), np.nanmean(res[sec]))











# Central peak gaussian + ring fit (best model)
#          A      x0     y0     sigma1 sigma2 theta     c      Ar     r0    s
p0    = [5.5e4,  0.02,  0.05,  0.42,  0.42,  0.0,     -200,  1500,  0.0, 0.4]
lower = [4.0e4, -0.30, -0.25,  0.20,  0.20, -np.pi/2, -2e3,  0,     0.0,  0.1]
upper = [6.0e4,  0.30,  0.35,  1.00,  1.00,  np.pi/2,  2e3,  2e4,   0.001,  2.0]
popt, perr, chi2_red, win = fit_peak_ring(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

central_ring = gauss2d_ring(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
central_peak = gauss2d_ring(np.vstack((X.ravel(), Y.ravel())), *no_offset(popt)).reshape(X.shape)
ax.contour(X, Y, central_ring, colors='white', levels=3)

res = moon - central_ring
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=1.7e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")


# Radial profile of the residuals around the fitted centre
r = np.hypot(X - popt[1], Y - popt[2])
edges = np.arange(0.7, 5.0, 0.1)
radial_means = []
for r_in, r_out in zip(edges[:-1], edges[1:]):
    ring = (r > r_in) & (r < r_out)
    radial_means.append(np.nanmean(res[ring]))
    print(r_in, r_out, radial_means[-1])
fig, ax = plt.subplots()
ax.plot(edges[1:], radial_means)
ax.set_title("Radial profile of the residuals around the fitted center of the central peak")
ax.set_xlabel("Degrees")
ax.set_ylabel("Residuals")
ax.set_ylim(-1000,1550)

# Azimuthal test: mean residual in 8 sectors of the 1.2-2.4 deg band
phi = np.arctan2(Y - popt[2], X - popt[1])
band = (r > 1.2) & (r < 2.4)
sector_edges = np.linspace(-np.pi, np.pi, 9)
for a, b in zip(sector_edges[:-1], sector_edges[1:]):
    sec = band & (phi >= a) & (phi < b)
    print(np.degrees(a), np.degrees(b), np.nanmean(res[sec]))








# Up sx secondary peak gaussian fit
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, moon, vmin=-5e3, vmax=7e3)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")


#          A      x0     y0     sigma1 sigma2 theta     c      
p0    = [5e3, -5.57,  6.0,  0.4,  0.4,  0.0, 0.0]
lower = [2e3, -6.0, 5.5,  0.20,  0.20, -np.pi/2, -2e3]
upper = [1e4, -5.0, 6.5,  1.00,  2.00,  np.pi/2,  2e3]

popt, perr, chi2_red, win = fit_peak2(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

upsx = gauss2d(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
upsx_peak = gauss2d(np.vstack((X.ravel(), Y.ravel())), *no_offset(popt)).reshape(X.shape)
ax.contour(X, Y, upsx, colors='white', levels=3)

res = moon - central - upsx
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=1.7e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")


# Up dx secondary peak gaussian fit
#          A      x0     y0     sigma1 sigma2 theta     c      
p0    = [5e3,  5.57,  6.0,  0.4,  0.4,  0.0, 0.0]
lower = [2e3, 5.0, 5.5,  0.20,  0.20, -np.pi/2, -2e3]
upper = [1.5e4, 6.0, 6.5,  2.00,  2.00,  np.pi/2,  2e3]

popt, perr, chi2_red, win = fit_peak2(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

updx = gauss2d(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
updx_peak = gauss2d(np.vstack((X.ravel(), Y.ravel())), *no_offset(popt)).reshape(X.shape)
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, moon, vmin=-5e3, vmax=7e3)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")
ax.contour(X, Y, updx, colors='white', levels=3)

res = moon - central - upsx - updx
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=1.7e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")



# down dx secondary peak gaussian fit
#          A      x0     y0     sigma1 sigma2 theta     c      
p0    = [5e3,  5.57,  -5.63,  0.4,  0.4,  0.0, 0.0]
lower = [2e3, 5.0, -6.5,  0.20,  0.20, -np.pi/2, -2e3]
upper = [1.5e4, 6.0, -5.0,  2.00,  2.00,  np.pi/2,  2e3]

popt, perr, chi2_red, win = fit_peak2(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

downdx = gauss2d(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
downdx_peak = gauss2d(np.vstack((X.ravel(), Y.ravel())), *no_offset(popt)).reshape(X.shape)
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, moon, vmin=-5e3, vmax=7e3)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")
ax.contour(X, Y, downdx, colors='white', levels=3)

res = moon - central - upsx - updx - downdx
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=1.7e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")



# down sx secondary peak gaussian fit
#          A      x0     y0     sigma1 sigma2 theta     c      
p0    = [5e3,  -5.57,  -5.63,  0.4,  0.4,  0.0, 0.0]
lower = [2e3, -6.0, -6.5,  0.20,  0.20, -np.pi/2, -2e3]
upper = [1.5e4, -5.0, -5.0,  2.00,  2.00,  np.pi/2,  2e3]

popt, perr, chi2_red, win = fit_peak2(X, Y, moon, p0, lower, upper, w=3.5, sig_noise=sig_noise)

downsx = gauss2d(np.vstack((X.ravel(), Y.ravel())), *popt).reshape(X.shape)
downsx_peak = gauss2d(np.vstack((X.ravel(), Y.ravel())), *no_offset(popt)).reshape(X.shape)
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, moon, vmin=-5e3, vmax=7e3)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")
ax.contour(X, Y, downsx, colors='white', levels=3)

res = moon - central_ring - upsx - updx - downdx - downsx
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, res, vmin=-3.5e3, vmax=5e3)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")

beam = central_peak_noring + updx_peak + upsx_peak + downsx_peak + downdx_peak
fig, ax = plt.subplots()
im = ax.pcolormesh(X, Y, beam, vmin=0, vmax=4e4)
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")

pad = npix_k // 2 
Ny, Nx = tower.shape
shape = (Ny + 2 * pad, Nx + 2 * pad)
#shape = (281 + 2 * pad, 281 + 2 * pad)
tower_pad = np.pad(tower, pad, mode="constant", constant_values=0.0)

# Put the kernel peak at the array origin, as the FFT expects
kernel_full = np.zeros(shape)
kernel_full[:npix_k, :npix_k] = beam
kernel_full = np.roll(kernel_full, (-(npix_k // 2), -(npix_k // 2)), axis=(0, 1))

# ------------------------------------------------------------ Wiener filter
K = scp.fft.rfft2(kernel_full)
D = scp.fft.rfft2(tower_pad)
W = np.conj(K) / (np.abs(K) ** 2 + REG)
decon_pad = scp.fft.irfft2(D * W, s=shape)

# Crop back to the original tower grid
decon = decon_pad[pad:pad + Ny, pad:pad + Nx]






for eps in (1e-6, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2,1):
    reg = eps * np.max(np.abs(K) ** 2)
    W = np.conj(K) / (np.abs(K) ** 2 + reg)
    decon = scp.fft.irfft2(D * W, s=shape)[pad:pad + Ny, pad:pad + Nx]
    # plot with pcolormesh(Xt, Yt, decon) and vmin, vmax = np.nanpercentile(decon, [1, 99])
    vmin, vmax = np.nanpercentile(decon, [1, 99])

    fig, ax = plt.subplots()
    im = ax.pcolormesh(Xt, Yt, decon, shading="auto", vmin=vmin, vmax=vmax)
    ax.set_aspect("equal")
    ax.set_xlabel("x [deg]"); ax.set_ylabel("y [deg]")
    #ax.set_title(f'{eps}')
    #fig.colorbar(im)



reg = 1e-3 * np.max(np.abs(K) ** 2)
W = np.conj(K) / (np.abs(K) ** 2 + reg)
decon = scp.fft.irfft2(D * W, s=shape)[pad:pad + Ny, pad:pad + Nx]
# plot with pcolormesh(Xt, Yt, decon) and vmin, vmax = np.nanpercentile(decon, [1, 99])
vmin, vmax = np.nanpercentile(decon, [1, 99])

fig, ax = plt.subplots()
im = ax.pcolormesh(Xt, Yt, decon, shading="auto", vmin=vmin, vmax=vmax)
ax.set_aspect("equal")
ax.set_xlabel("x [deg]"); ax.set_ylabel("y [deg]")













az0, el0 = np.radians(11.5), np.radians(50.0)   # projection centre, near the tower: to be chosen

# Regular grid on the tangent plane, same dpix as the kernel
xg = np.arange(-20.0, 20.0 + dpix / 2, dpix)    # deg, example extent: choose it to cover the region of interest
yg = np.arange(-15.0, 15.0 + dpix / 2, dpix)
Xg, Yg = np.meshgrid(np.radians(xg), np.radians(yg))

# Inverse gnomonic projection: tangent plane -> (az, el)
rho = np.hypot(Xg, Yg)
rho[rho == 0] = 1e-12                            # avoids 0/0 at the projection centre
c = np.arctan(rho)
el_g = np.arcsin(np.cos(c) * np.sin(el0) + Yg * np.sin(c) * np.cos(el0) / rho)
az_g = az0 + np.arctan2(Xg * np.sin(c),
                        rho * np.cos(el0) * np.cos(c) - Yg * np.sin(el0) * np.sin(c))

tower = interp((np.degrees(el_g), np.degrees(az_g)))
tower = np.nan_to_num(tower - np.nanmedian(sky), nan=0.0)   # 0 = sky level after median subtraction
Xt, Yt = np.meshgrid(xg, yg)                                 # tower coordinates [deg on the sky]

fig, ax = plt.subplots()
im = ax.pcolormesh(Xt, Yt, tower, shading="auto")
ax.set_aspect("equal")
ax.set_xlabel("x [deg]")
ax.set_ylabel("y [deg]")
































