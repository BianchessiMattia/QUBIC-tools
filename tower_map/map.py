from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from qubicpack.qubicfp import qubicfp
from qubicpack.mapmaking import plot_map, interpolate_azscan, simple_smooth, project_image
from qubicpack.mapmaking import make_map_no_modulation
from qubicpack.pointing import read_pointing_bindat

from plot_functions import plot_flags, save_figure, on_click
from my_themes import set_theme
set_theme('terminal')
plt.ion()

DATA_DIR = Path('/home/mbianchess/se/data/')
obs_date = '2026-11-16'
keyword = 'tower'

datasets = sorted((DATA_DIR / obs_date).glob(f"*{keyword}*"))
datasets

### Interactive timeline of one dataset
dataset_index = 0
a = qubicfp()
a.read_qubicstudio_dataset(str(datasets[dataset_index]))
a.plot_timeline(TES=96, plot_azel=True)

### Map
mapinfo = a.make_map_no_modulation(TES=96, el_stepsize=1., hk_timeoffset=-0.89, do_baseline=True)
plot_map(mapinfo, separate_figs=False)

### Pointings
pointings = read_pointing_bindat(datasets[dataset_index] / 'Hks/POINTING.dat')

az_res = pointings['data']['AZ']['ACT_POS_RES'] + 9.0
az_enc = pointings['data']['AZ']['ACT_POS_ENC'] + 9.0
el_res = pointings['data']['EL']['ACT_POS_RES'] + 49.935
el_enc = pointings['data']['EL']['ACT_POS_ENC'] + 49.935 
timestamp1 = pointings['header']['TIMESTAMP1']
timestamp2 = pointings['header']['TIMESTAMP2']
timestamp_rx = pointings['header']['RX_TIMESTAMP']
plt.ion()
fig, ax = plt.subplots()
ax.plot(timestamp2, el_enc, label='encoder, timestamp2') #, marker='.', ls='none', markersize=1)
ax.plot(timestamp2, el_res, label='resolver, timestamp2') #,  marker='.', ls='none', markersize=1)
ax.plot(timestamp1, el_enc, label='encoder, timestamp1') #,  marker='.', ls='none', markersize=1)
ax.plot(timestamp1, el_res, label='resolver, timestamp1') #,  marker='.', ls='none', markersize=1)
ax.legend()
ax.set_xlabel('Time [s]')
ax.set_ylabel('Elevation [deg]')
plt.connect('button_press_event', on_click)
#save_figure('elevation_problem_encoder_resolver', extension='png')



################################################################################
def my_make_map_no_modulation(self,
                           TES=None,
                           asic=None,
                           el_stepsize=0.3,
                           az_npts=1000,
                           azimuth=None,
                           elevation=None,
                           timeaxis=None,
                           backforth=True,
                           tau=None,
                           hk_timeoffset=None,
                           debug=False):
    '''
    make a map from scan data which does not use source modulation

    arguments:
         el_stepsize = how much we moved in elevation after each azimuth scan
                       (maybe we can determine this from the elevation data)
         az_npts = interpolate the azimuth scan onto this number of points
         asic = asic number
         TES = TES number
         backforth = True/False did we go back and forth in azimuth on the same elevation?
         tau = time constant (None if not applying the deconvolution)
         debug = True/False should we make a plot of the azimuth scans?

    '''
    args =self.args_ok(TES,asic,allow_multiple_TES=False)
    if args is None:return
    TES,asic = args
    
    retval = {} # dictionary with all kinds of stuff to return

    # azimuth and elevation
    if elevation is None: 
        el_raw = self.elevation()
    else:
        el_raw = elevation
    if azimuth is None: 
        az_raw = self.azimuth()
    else:
        az_raw = azimuth
    if timeaxis is None:
        position_timeaxis = self.timeaxis(datatype='position').copy()
    else:
        position_timeaxis = timeaxis.copy()

    if hk_timeoffset is not None:
        position_timeaxis += hk_timeoffset
    sci_timeaxis = self.timeaxis(datatype='sci',asic=asic)
    data_raw = self.timeline(TES=TES,asic=asic)

    # deconvolve the time constant, if requested
    retval['tau'] = tau
    if tau is not None:
        clock_diagnostic = self.timestamp_diagnostic(asic=asic)
        sampling_frequency = clock_diagnostic['mean_samples_per_pps']
        sampling_period = 1/sampling_frequency
        derivative = np.gradient(data_raw, sampling_period)
        ### Well known proxy for exponential deconvolution (JCH)
        signal = data_raw + derivative*tau
    else:
        signal = data_raw
        
    # interpolate hk data to science data
    data = signal
    az = np.interp(sci_timeaxis,position_timeaxis,az_raw)
    el = np.interp(sci_timeaxis,position_timeaxis,el_raw)

    # find the indexes of the elevation which are the same
    el_index_list = []
    el0 = el.max()
    while el0>=el.min():
        el1 = el0 - el_stepsize
        el_index_list.append( (el<=el0) & (el>el1) )
        el0 -= el_stepsize
    el_npts = len(el_index_list)
    el_axis = np.zeros(el_npts)
    az_npts_scan1 = np.zeros(el_npts)
    az_npts_scan2 = np.zeros(el_npts)
    az_npts_fullscan = np.zeros(el_npts)
    az_crossover = np.zeros(el_npts)
    chi2 = np.zeros(el_npts) # difference between up-scan and down-scan per elevation
    

    # azimuth data will be interpolated to az_npts points
    az_min = az.min()
    az_max = az.max()
    az_range = az_max - az_min
    az_axis = az_min + np.arange(az_npts)*az_range/(az_npts-1)


    # make the two maps:  scan-up in azimuth, and scan-down in azimuth
    img_scan1 = np.zeros((el_npts,az_npts))
    img_scan2 = np.zeros((el_npts,az_npts))
    debug1 = False
    debug2 = False
    if debug:
        fig = plt.figure()
        fig.canvas.manager.set_window_title('plt: map debug')
        debug1 = 1
        debug2 = 2

    for idx,el_indexes in enumerate(el_index_list):
        el_axis[idx] = el[el_indexes].mean()
        if el_indexes.sum()<3:continue
        azpts_full = az[el_indexes]
        az_npts_fullscan[idx] = azpts_full.size
        
        az_idx_crossover = np.argmax(azpts_full)
        az_crossover[idx] = az_idx_crossover
        if not backforth: az_idx_crossover = 0

        azpts_scan1 = azpts_full[az_idx_crossover:]
        az_npts_scan1[idx] = azpts_scan1.size
        datapts_interp = interpolate_azscan(az_axis,azpts_scan1,-data[el_indexes][az_idx_crossover:],debug=debug1)
        if datapts_interp is not None:
            img_scan1[idx,:] = datapts_interp
            

        azpts_scan2 = azpts_full[:az_idx_crossover]
        az_npts_scan2[idx] = azpts_scan2.size
        datapts_interp = interpolate_azscan(az_axis,azpts_scan2,-data[el_indexes][:az_idx_crossover],debug=debug2)
        if datapts_interp is not None:
            img_scan2[idx,:] = datapts_interp


            

    # return values
    if azpts_scan1[0]<azpts_scan1[-1]:
        retval['image scan up'] = img_scan1
        retval['image scan down'] = img_scan2
        retval['az npts up'] = az_npts_scan1
        retval['az npts down'] = az_npts_scan2
    else:
        retval['image scan up'] = img_scan2
        retval['image scan down'] = img_scan1
        retval['az npts up'] = az_npts_scan2
        retval['az npts down'] = az_npts_scan1

    retval['az crossover'] = az_crossover
    retval['az npts per scan'] = az_npts_fullscan
    retval['az'] = az_axis
    retval['el'] = el_axis
    calinfo = self.calsource_info()
    if calinfo is None or calinfo['calsource']['status']=='OFF':
        calstr = 'calsource OFF'
    else:
        calstr = '%.3fGHz' % calinfo['calsource']['frequency']
    ttl = '%s %s, ASIC=%i, TES=%i' % (self.obsdate.strftime('%Y-%m-%d-%H:%M:%S'),calstr,asic,TES)
    if tau is not None:
        ttl += ' with time constant $\\tau=%.1f$ms' % (tau*1000)
    retval['title'] = ttl
    retval['obsdate'] = self.obsdate
    retval['asic'] = asic
    retval['TES'] = TES
    retval['calinfo'] = calinfo
    retval['el stepsize'] = el_stepsize
    retval['az npts'] = az_npts
    retval['el npts'] = el_npts
    retval['image combined'] = 0.5*(img_scan1+img_scan2)
    retval['image diff'] = img_scan1 - img_scan2


    # some stuff for the debug plot
    if debug:
        ax = fig.get_axes()[0]
        ax.text(0.5,1.01,ttl,ha='center',va='bottom',transform=ax.transAxes)
        ax.set_xlabel('azimuth / degrees')
            
    return retval

mapinfo_res_t1 = a.make_map_no_modulation(TES=96, asic=1, azimuth=az_res, elevation=el_res, position_timeaxis=timestamp1, el_stepsize=1.)
plot_map(mapinfo_res_t1)
mapinfo_res_t2 = a.make_map_no_modulation(TES=96, asic=1, azimuth=az_res, elevation=el_res, position_timeaxis=timestamp2, el_stepsize=1.)
plot_map(mapinfo_res_t2)
mapinfo_res_trx = a.make_map_no_modulation(TES=96, asic=1, azimuth=az_res, elevation=el_res, position_timeaxis=timestamp_rx)
plot_map(mapinfo_res_trx)


mapinfo_enc_t1 = my_make_map_no_modulation(a,TES=96, asic=1, azimuth=az_enc, elevation=el_enc, timeaxis=timestamp1, el_stepsize=1., hk_timeoffset=-0.2)
plot_map(mapinfo_enc_t1, separate_figs=False)
mapinfo_enc_t2 = my_make_map_no_modulation(a,TES=96, asic=1, azimuth=az_enc, elevation=el_enc, timeaxis=timestamp2, el_stepsize=1., hk_timeoffset=-0.5)
plot_map(mapinfo_enc_t2)
mapinfo_enc_trx = my_make_map_no_modulation(a,TES=96, asic=1, azimuth=az_enc, elevation=el_enc, timeaxis=timestamp_rx, el_stepsize=1., hk_timeoffset=-0.5)
plot_map(mapinfo_enc_trx)

mapinfo_res_t1 = my_make_map_no_modulation(a,TES=96, asic=1, azimuth=az_res, elevation=el_res, timeaxis=timestamp1, el_stepsize=1., hk_timeoffset=-0.5)
plot_map(mapinfo_res_t1)
mapinfo_res_t2 = my_make_map_no_modulation(a,TES=96, asic=1, azimuth=az_res, elevation=el_res, timeaxis=timestamp2, el_stepsize=1., hk_timeoffset=-0.5)
plot_map(mapinfo_res_t2)
mapinfo_res_trx = my_make_map_no_modulation(a,TES=96, asic=1, azimuth=az_res, elevation=el_res, timeaxis=timestamp_rx, el_stepsize=1., hk_timeoffset=-0.5)
plot_map(mapinfo_res_trx)

################################################################################
