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


from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from qubicpack.qubicfp import qubicfp
from qubicpack.mapmaking import plot_map, make_map_no_modulation

from plot_functions import plot_flags, save_figure, on_click
from my_themes import set_theme
set_theme('terminal')
plt.ion()

DATA_DIR = Path('/home/mbianchess/se/data/')
obs_date = '2026-11-05'
keyword = 'tower'

datasets = sorted((DATA_DIR / obs_date).glob(f"*{keyword}*"))
datasets

dataset_index = 0
a = qubicfp()
a.read_qubicstudio_dataset(str(datasets[dataset_index]))

mapinfo = a.make_map_no_modulation(TES=96, el_stepsize=1., hk_timeoffset=-0.5, do_baseline=True)
plot_map(mapinfo)
