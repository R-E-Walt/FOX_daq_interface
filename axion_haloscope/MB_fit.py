from __future__ import annotations

"""
Some extra functions for fitting Maxwell-Boltzmann distributions to each candidate peak, found using the psd
Fits to the combined spectrum, not the weighted grand spectrum (as this can change lineshape)
All candidates are fitted, and then filtered based on chi^2 

"""

from typing import Tuple
import numpy as np
from typing import Optional
import scipy.stats as stats
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from axion_haloscope.lineshape import shm_speed_pdf

C = 299_792_458.0 

def shm_maxwell_profile(
    freqs_hz: np.ndarray,
    f0_hz: float,
    v0=220e3,
    v_esc=544e6,
    v_earth=232e3,
) -> np.ndarray:
    """
    Map SHM speed distribution to frequency-space power profile, similar to lineshape.py.

    Parameters
    ==========
    freqs_hz: np.ndarray
        Frequency axis of spectra
    f0_hz: float
        Axion/Resonant Frequency
    v0 : float
        Dispersion (circular speed) [m/s]
    v_esc : float
        Galactic escape speed [m/s]
    v_earth : float
        Earth's speed through halo [m/s]

    Returns
    =======
    prof: np.ndarray
        Power profile evaluated at `freqs_hz`, normalized so that `prof.sum() == 1` 
        (unit-sum over the input grid).
    """
    v_grid, p_v = shm_speed_pdf(v0=v0, v_esc=v_esc, v_earth=v_earth,nv=5*len(freqs_hz))

    f_shift = (f0_hz**2 / (C*C)) * (v_grid**2)
    coeff=(np.max(freqs_hz)-np.min(freqs_hz)-f0_hz)/(np.max(f_shift)-np.min(f_shift))
    #coefficient to make sure frequency grids are mapping properly
    f_vals = f0_hz + coeff*f_shift
    prof =p_v*v_grid
    
    prof = np.interp(freqs_hz, f_vals, p_v * v_grid, left=0.0, right=0.0)
 
    return prof 

def shm_fit_model(freqs_hz: np.ndarray,
                   f0_hz: float,
                     amplitude: float
                  ) -> np.ndarray:
    """
    Using the SHM maxwell profile from lineshape.py

    Parameters
    ==========
    freqs_hz: np.ndarray
        Frequency axis of spectra
    f0_hz: float
        Axion frequency
    amplitude:
        Amplitude of MB distribution 
    """
    v0=float(220e3)
    v_esc=544e3
    v_earth=232e3
    profile = shm_maxwell_profile(freqs_hz, f0_hz=f0_hz, v0=v0,v_esc=v_esc, v_earth=v_earth)
    return amplitude * profile


def red_chisq(data_y,model_y,dof,sigma): # RSS divided by degrees of freedom
    residuals = data_y - model_y 
    sq=[]
    for item in sigma:
        sq.append(item**2)
    rss = np.sum(residuals**2/sq)
    return rss/dof; # dof is no. of data minus paramters to find

def fit_to_candidates(
    freqs_hz: np.ndarray,
    psd: np.ndarray,
    sigma: np.ndarray,
    main_plots_dir: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Use identified candidate indices, but fit to combined spec instead of grand

    Parameters
    ----------
    freqs_hz: np.ndarray
        The rf grid data from the combined spectra.
    psd : np.ndarray
        This is the psd of the combined spec
    sigma:
        list of standard deviations on the data points (bins)
    main_plots_dir: str
        where the output plots get saved to. At the moment it is just the main_plots directory
    

    Returns
    -------
    fit_params : np.ndarray
        Fitted parameters for each candidate (amplitude, mean, stddev).
    fit_errors : np.ndarray
        Errors associated with the fitted parameters.
    """

    fit_params = []
    fit_errors = []
    plt.figure()
    # first plot combined spec
    plt.plot(freqs_hz, psd, label='Combined Spectrum', color='cornflowerblue',linewidth=1)

    i=0
    while i <len(psd)-10:
        m=1
        p_cut=[]
        f_cut=[]
        s_cut=[]
        p_err=[]
        if psd[i]>0 and -0.1e6< freqs_hz[i]<0.1e6:
            # only fit to raised peaks
            m=1
            p_cut.append(psd[i+m-2])
            f_cut.append(freqs_hz[i+m-2])
            s_cut.append(sigma[i+m-2])
            p_err.append(0.5*(0.5*np.abs(psd[i+m-1]-psd[i+m-1-1])+0.5*np.abs(psd[i+m-1-1]-psd[i+m-2-1])))
            while psd[i+m-1]>0:
                p_cut.append(psd[i+m-1])
                f_cut.append(freqs_hz[i+m-1])
                s_cut.append(sigma[i+m-1])
                p_err.append(0.5*(0.5*np.abs(psd[i+m]-psd[i+m-1])+0.5*np.abs(psd[i+m-1]-psd[i+m-2])))
                m=m+1
            # assume that any adjacent raised bins are part of same candidate
            p_cut.append(psd[i+m])
            f_cut.append(freqs_hz[i+m])
            s_cut.append(sigma[i+m])
            p_err.append(0.5*(0.5*np.abs(psd[i+m+1]-psd[i+m-1+1])+0.5*np.abs(psd[i+m-1+1]-psd[i+m-2+1])))
       
    
        if len(f_cut)>4 and np.max(f_cut)-np.min(f_cut)>10e3:
            # assume a minimum linewidth for axion peak
            dof=len(f_cut)-2 # degrees of freedom for reduced chi-squared
            amplitude_guess=psd[i+int((m-1)/5)]*(np.max(f_cut)-np.min(f_cut))
            f0_guess= freqs_hz[i]
            x_data = f_cut
            
            # initial guess for starting frequency and distribution amplitude
            initial_guess = [f0_guess,amplitude_guess] 
            # f0 based off of first raised bin, amplitude a crude estimate of area under curve

            try:

                popt, pcov = curve_fit(shm_fit_model, f_cut, p_cut, p0=initial_guess,method="trf", sigma=p_err) 
                fit_params.append(popt)
                fit_errors.append(np.sqrt(np.diag(pcov)))

                fitted_x=np.linspace(np.min(f_cut),np.max(f_cut),(len(f_cut)))

                fitted_y=shm_fit_model(fitted_x, *popt)
                red_fitted_y=shm_fit_model(f_cut, *popt)
                chisq=red_chisq(p_cut,red_fitted_y,dof,p_err)

                # parameter error bands
                y1 = shm_fit_model(fitted_x, popt[0] - pcov[0,0]**0.5, popt[1] - pcov[1,1]**0.5)
                y2 = shm_fit_model(fitted_x, popt[0] + pcov[0,0]**0.5, popt[1] + pcov[1,1]**0.5)

                print(chisq)
                if np.abs(chisq)<100: # change this
                    plt.fill_between(fitted_x, y1, y2, facecolor="gray", alpha=0.45)
                    plt.plot(fitted_x, fitted_y, linewidth=1,linestyle="--", color='black', label=f"Chi^2 = {chisq}")
            except RuntimeError:
                print("A Maxwell-Boltzmann Curve could not be fitted to the spectrum cut.")
        i=i+m   

      
    plt.xlabel('Frequency [Hz]')
    plt.ylim(-0.1,0.6)
    plt.xlim(-0.1e6,0.1e6)
    plt.ylabel('PSD [V^2/Hz]')
    plt.grid()
    plt.legend()
    plt.savefig(f'{main_plots_dir}/candidate_fit{m}.png',dpi=150)
    plt.close()

    return np.array(fit_params), np.array(fit_errors)
