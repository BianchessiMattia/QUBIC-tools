from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pickle
import healpy as hp
import scipy as scp
from scipy.interpolate import LinearNDInterpolator

from qubicpack.qubicfp import qubicfp
from qubicpack.mapmaking import plot_map, make_map_no_modulation
from moon_functions import get_azel_as_zenith

from plot_functions import plot_flags, save_figure, on_click
from my_themes import set_theme
set_theme('terminal')
plt.ion()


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


def get_simple_rotation_matrix(axis, angle):
    one = np.ones_like(angle)
    zero = np.zeros_like(angle)
    if axis == "x":
        R = np.array([[one, zero, zero],
                      [zero, np.cos(angle), -np.sin(angle)],
                      [zero, np.sin(angle), np.cos(angle)]])
    elif axis == "y":
        R = np.array([[np.cos(angle), zero, np.sin(angle)],
                      [zero, one, zero],
                      [-np.sin(angle), zero, np.cos(angle)]])
    elif axis == "z":
        R = np.array([[np.cos(angle), -np.sin(angle), zero],
                      [np.sin(angle), np.cos(angle), zero],
                      [zero, zero, one]])
    else:
        raise ValueError("{} is not a good axis.".format(axis))
    return R


def spherical2cartesian(rho, theta, phi, coord="spherical", axis="first"): # axis is the axis where the coords for each point will be
    if coord == "horizontal": # theta is azimuth and phi is elevation
        theta_ = theta.copy()
        theta = np.pi/2 - np.radians(phi.copy())
        phi = np.radians(theta_)
    elif coord != "spherical":
        raise ValueError("Argument coord = {} not understood.".format(coord))
    x = rho * np.sin(theta) * np.cos(phi)
    y = rho * np.sin(theta) * np.sin(phi)
    z = rho * np.cos(theta)
    res = np.array([x, y, z])
    if axis == "first":
        return res
    elif axis == "last":
        return np.moveaxis(res, 0, -1)
    else:
        raise ValueError("Argument axis = {} not understood.".format(axis))



def cartesian2spherical(x, y, z, coord="spherical", axis="first"):
    rho = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(z/rho)
    phi = np.arctan2(y, x)
    if coord == "horizontal":
        theta_ = theta.copy()
        theta = np.degrees(phi).copy()
        phi = 90 - np.degrees(theta_)
        # theta, phi = np.degrees(phi), 90 - np.degrees(theta)
    elif coord != "spherical":
        raise ValueError("Argument coord = {} not understood.".format(coord))
    res = np.array([rho, theta, phi])
    if axis == "first":
        return res
    elif axis == "last":
        return np.moveaxis(res, 0, -1)
    else:
        raise ValueError("Argument axis = {} not understood.".format(axis))


az, el, signal = read_sofia("raster_TES95_2026_11_28_1deg_s.html")

signal += np.abs(np.nanmin(signal))
signal = signal.reshape(len(el), len(az))

az_mask = (az >= -20) & (az <= 40)
el_mask = el <= 61
az = az[az_mask]
el = el[el_mask]
signal  = signal[el_mask][:, az_mask] 


fig, ax = plt.subplots()
im = ax.imshow(signal, extent=[az.min(), az.max(), el.min(), el.max()], origin="lower", aspect="auto", norm=LogNorm(vmin=np.min(signal), vmax=11))
ax.set_xlabel("Azimuth")
ax.set_ylabel("Elevation")


# --- Inputs from the plotly map ---
# az: (Nx,), el: (Ny,), z: (Ny, Nx)  ->  z[i, j] <-> (az[j], el[i])
Ny, Nx = signal.shape

# Flatten the rectangular grid into scattered points (same C-order for all)
AZ, EL = np.meshgrid(az, el)                        # (Ny, Nx)
az_flat, el_flat, z_flat = AZ.ravel(), EL.ravel(), signal.ravel()

# Point-by-point geometric correction: (az_i, el_i) -> (az_c_i, el_c_i)
az_c, el_c = get_azel_as_zenith(az_flat, el_flat, azt_source=np.full_like(az_flat, 11.5), elt_source=np.full_like(el_flat, 50.0), boresight_angle=-3.2)     # (Ny*Nx,), (Ny*Nx,)


# Keep only valid samples, otherwise the Delaunay triangulation fails
#ok = np.isfinite(z_flat) & np.isfinite(az_c) & np.isfinite(el_c)
#az_c = az_c.reshape(104,600)
#el_c = el_c.reshape(104,600)
pts = np.column_stack((az_c, el_c))         # (n_ok, 2)

# Linear interpolator: triangulation is built once and reusable
interp = LinearNDInterpolator(pts, z_flat) 

new_pixels = spherical2cartesian(1, AZ, EL, coord="horizontal", axis="first")
rotation_matrix = get_simple_rotation_matrix("z", -np.radians(11.5)) # rotation x --> y # rotation to put source at azimuth = 0
new_pixels = np.einsum("ij,j...k->i...k", rotation_matrix, new_pixels) # efficient matrix multiplication, it is an Einstein's sum
rotation_matrix = get_simple_rotation_matrix("y", np.radians(50.0) - np.pi/2) # rotation z --> x # rotation to put source at elevation = 90
new_pixels = np.einsum("ij,j...k->i...k", rotation_matrix, new_pixels)

new_positions = cartesian2spherical(new_pixels[0], new_pixels[1], new_pixels[2], coord='horizontal', axis='last')

map_grid = interp(new_positions[:,:,1:])

fig, ax = plt.subplots()
im = ax.imshow(map_grid, origin="lower", aspect='5.5')










DATA_DIR = Path('/home/mbianchess/se/data/')
obs_date = '2026-11-28'
keyword = 'tower'

datasets = sorted((DATA_DIR / obs_date).glob(f"*{keyword}*"))
datasets

dataset_index = 0
a = qubicfp()
a.read_qubicstudio_dataset(str(datasets[dataset_index]))


x_old = np.arange(len(el))
x_new = np.linspace(x_old[0], x_old[-1], 600)

el_interp = np.interp(x_new, x_old, el)
az_grid, el_grid = np.meshgrid(az, el_interp)

az_zenith, el_zenith = get_azel_as_zenith(az_grid.flatten(), el_grid.flatten(), azt_source=np.full_like(az_grid.flatten(), 11.5), elt_source=np.full_like(el_grid.flatten(), 50.0), boresight_angle=-3.2)

points = np.column_stack((az_zenith, el_zenith))

from scipy.interpolate import interp1d

# signal ha forma (n_el_old, n_az)
# elt_old ha forma (n_el_old,), elt_600 ha forma (600,), az ha forma (n_az,)
f_interp = interp1d(el, signal, axis=0, kind="linear", bounds_error=False, fill_value=np.nan)
signal_600 = f_interp(el_interp)  # forma: (600, n_az)



map_interpolator = scp.interpolate.LinearNDInterpolator(points, signal_600.flatten())


points = np.column_stack((az_grid.ravel(), el_grid.ravel()))
new_tower = map_interpolator(points).reshape(600,600)
fig, ax = plt.subplots()
ax.imshow(new_tower, )
mesh = ax.pcolormesh(az_grid, el_grid, new_tower, shading="auto")



ax.set_xlabel("Azimuth")
ax.set_ylabel("Elevation")
plt.show()



TESNum, onemap = pickle.load(open("202607_stack_detzenith_nside512_boresight-3.2_zenith_TES95.pkl", "rb" ))
onemap[onemap==0] = hp.UNSEEN
moon = hp.gnomview(onemap, reso=12, rot=[0,90], min=-5e3, max=2e4, return_projected_map=True)

X = np.arange(moon.data.shape[0])
Y = np.arange(moon.data.shape[1])
XX, YY = np.meshgrid(X, Y) 
no_UNSEEN_mask = ~moon.mask
map_interpolator = scp.interpolate.LinearNDInterpolator(np.moveaxis([XX[no_UNSEEN_mask], YY[no_UNSEEN_mask]], 0, -1), moon[no_UNSEEN_mask])
new_moon = map_interpolator(np.moveaxis([XX, YY], 0, -1))

import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

# signal ha forma (n_el_old, n_az)
# elt_old ha forma (n_el_old,), elt_600 ha forma (600,), az ha forma (n_az,)
f_interp = interp1d(elt_old, signal, axis=0, kind="linear", bounds_error=False, fill_value=np.nan)
signal_600 = f_interp(elt_600)  # forma: (600, n_az)

fig, ax = plt.subplots()
mesh = ax.pcolormesh(az, elt_600, signal_600, shading="auto")
plt.colorbar(mesh, ax=ax)
ax.set_xlabel("Azimuth")
ax.set_ylabel("Elevation")
plt.show()

fig, ax = plt.subplots()
im = ax.imshow(new_moon, origin="lower", vmin=-5e3, vmax=2e4, cmap="viridis")





##############################################################

import qubic.io
from pysimulators import FitsArray
import healpy as hp
import matplotlib.pyplot as plt
plt.ion()
mymap = qubic.io.read_map('~/Downloads/healpix_TESNum_96.fits')
mymap = qubic.io.read_map('~/Downloads/healpix_TESNum_93.fits')
hp.mollview(mymap)
hp.gnomview(mymap, reso=12)
az = FitsArray('~/Downloads/azimuth.fits')
el = FitsArray('~/Downloads/elevation.fits')

#############################################################











fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(projection='polar')
ax.set_aspect(1)

scatter_DB = ax.scatter(np.radians(az_c), 90 - el_c, c='r', s=80, alpha=0.8, label='Whatever')
scatter2 = ax.scatter(np.radians(new_positions[...,1]), 90 - new_positions[...,2], c='green', s=80, alpha=0.8, label='Whatever2')










# Target square grid, defined on the range of the corrected coordinates
N = 200                             # pixels per side
az_g = np.linspace(az_c[ok].min(), az_c[ok].max(), N)
el_g = np.linspace(el_c[ok].min(), el_c[ok].max(), N)
AZ_g, EL_g = np.meshgrid(az_g, el_g) 
map_grid = interp(az, EL_g)



ax.set_xlabel("Azimuth")
ax.set_ylabel("Elevation")
