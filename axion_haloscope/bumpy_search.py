from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import pyBumpHunter as bh
from axion_haloscope.rebin import rebin_ml
from scipy.special import gammainc as G 
import math
from tqdm import tqdm
import pandas as pd
from scipy.optimize import curve_fit
import random as rnd
from datetime import datetime
from axion_haloscope.utils                import create_directory

"""
Know that 
1) binning changes peaks and candidates, so checking what the average power for each frequency with 
each rebin is
2) The noise should be Gaussian (mostly Johnson noise) so if there is much deviation from Gaussian dist
could be signal

Compute average psd or z for each point with different rebin. 
Make histogram of noise
Fit a Gaussian to noise
Make reference from hist of Gaussian
Use average and reference with PyBumpHunter to search for bumps

"""

def bumpsearch(
        cands: np.ndarray,
        power_spec: np.ndarray,
        freq_grid: np.ndarray,
        background: np.ndarray,
        sigma_c: np.ndarray,
        file_names: np.ndarray,
        main_plots_dir: Path,
        threshold: float,
        initial_binning_factor: int,
        binning_step: int,
        max_bin_factor: int,
        fs_start: int,
        fs_end: int,
        fs_step: int,
        bins: int,
    ):
    # later should figure out where to make binning options configurable

    bump_dir = create_directory(main_plots_dir, "bump_search")
    """
    Parameters
    ==========
    power_spec: array
        array of combined power spectrum, to search for bumps
    freq_grid: array
        combined rf grid, just in case
    background: array
        a reference with which to compare bumps. This may be a calculated baseline,
        standard deviation etc. Will decide in a bit
    threshold: float
        extra potential threshold in terms of standard deviation
    """

    """
    Ok so stages:
    1) put in your data
    - gonna want to check that loading in right, is positive?
    1b) could potentially require a background reference, but maybe not
    - could change quite a lot
    - use the baseline for this
    """

   # excess=unbinned_data-background
    #if all(excess)<0:
     #   raise ValueError("All data lies below expected background, consider recalculating your background")

    """
    2) scan the distribution for bumps
    - first use peak heights: you want candidates over a certain sigma
    - set an initial binning
    - calculate the p values of the bumps
    - then if there are any that stand out, use a window to bin them across a small range, changing start
    - this way we don't have to scan everything (too much time)
    """

    # =====================================================
    # Pick out some candidates
    # =====================================================

    #start with slightly tweaked version of find_candidates
    min_separation=3
    std=np.std(power_spec)
    thresh=std
    raw = np.where(power_spec >= thresh)[0].tolist()
    if not raw:
        return [], power_spec
    cand_ind = []
    i = 0
    while i < len(raw):
        j = i
        group = [raw[i]]
        while j + 1 < len(raw) and (raw[j+1] - raw[j]) <= min_separation:
            j += 1
            group.append(raw[j])
        cand_ind.append(max(group, key=lambda k: power_spec[k]))
        i = j + 1
    
    # =======================================================
    # Scan alg 1
    # =======================================================

    """
    If i wrap around, the moving window doesn't have to go all the way across, just move the length of the bins
    """
    unbinned_data=[]
    freqs_short=[]
    sigmas=[]
    for i in range(0,len(power_spec)):
        if 2e6>freq_grid[i]>-2.5e6:
            unbinned_data.append(power_spec[i])
            freqs_short.append(freq_grid[i])
            sigmas.append(float(sigma_c[i]))

    print(sigmas)
    unbinned=unbinned_data

    """
    
    res_shift= np.zeros_like(unbinned)
    m_tot=0
   
    for i in tqdm(range(initial_binning_factor, max_bin_factor, binning_step),desc="Performing bump search"):
        unbinned=unbinned_data
        n=0
        while n<i:
            conc_seg=unbinned[0:n+i]
            unbin_extend=np.concatenate([unbinned,conc_seg])
            for m in range(0,len(unbinned),i):
                seg=unbin_extend[m+n:m+n+i]
                val=np.sum(seg)/i
                res_shift[m+n:m+n+i]=res_shift[m+n:m+n+i]+valEvents
                if 50 in range(m+n,m+n+i):
                    m_tot+=1

                
            n+=1

    res_shift=res_shift/m_tot
    z_shift=res_shift/sigma_c
    plt.figure(figsize=(13, 7))
    m=0

    plt.plot(freq_grid,z_shift,color='black', linewidth=1)
    #plt.xlim(-0.5e6,0.5e6)
    #plt.ylim(0.0008,0.0009)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Power [V^2/Hz]")
    plt.grid()
    #plt.legend()
    plt.savefig(f"{bump_dir}/raised_bins.png", dpi=150)
    plt.close()

    """
    # =====================================================
    # Scan bits where p>0
    # =====================================================
    """
    Maybe an average?
    """
    scan_val = np.zeros_like(unbinned)

    for i in tqdm(range(0,len(scan_val)),desc="Performing scan on combined spec"):
        #if p_val[i]>0:
        ms=[]
        for m in range(fs_start, fs_end,fs_step):
            left = int(i - m // 2)
            right = left + m
            ms.append(m)
            interval=np.asarray(unbinned[left:right])
            sseg=np.asarray(sigmas[left:right])
           

            weights = 1.0 / sseg**2
            combined_sigma = np.sqrt(1.0 / np.average(weights))
            

            if np.sum(sseg)>0:
                scan_val[i]=scan_val[i]+np.sum(weights * interval) / (np.sqrt(np.sum(weights)))

    # =======================================================
    # Scan alg 2
    # =======================================================

    scan_val=scan_val/len(ms)
    #scan_val=scan_val/sigma_c

    
    plt.figure(figsize=(13,7))
    plt.plot(freqs_short,scan_val)
    plt.xlabel("Frequency [Hz]")
    #plt.xlim(-0.5e6,1.5e6)
   # for cand in cands:
    #    if scan_val[cand]>0:
     #       plt.scatter(freqs_short[cand],scan_val[cand],color='orange')
    plt.ylabel("Amplitude relative to expected noise")
    plt.title("Second stage bump search")
    plt.tight_layout()
    plt.savefig(f"{bump_dir}/scan_val.png",dpi=150)
    plt.close()

    hist=np.histogram(scan_val,bins=bins,density=True)
    bin_centers=[]
    for i in range(len(hist[1])-1):
        bin_centers.append((hist[1][i]+hist[1][i+1])/2)

    def gauss(x, A, x0, sigma):
        func = (A * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2)))
        return func

    guess = [np.max(hist[0]),0,np.std(bin_centers)]
    params,cov=curve_fit(gauss,bin_centers,hist[0],guess)
    errs=np.sqrt(np.diag(cov))
    x_fit=np.linspace(np.min(hist[1]),np.max(bin_centers),500)
    y_fit=gauss(x_fit,*params)
    plt.figure()
    plt.hist(scan_val,bins=bins,color='cornflowerblue', label="Rebinned z averages",density=True)
    plt.plot(x_fit,y_fit,color="black",ls='--',label='Gaussian least squares')
    plt.xlabel("Z-score value of rebinned scan")
    #plt.ylim(0,1.5)
    plt.legend()
    plt.ylabel("Normalised counts")
    plt.grid()
    plt.savefig(f"{bump_dir}/scan_hist.png",dpi=150)
    plt.close()

    #df={"Candidate freq": freqs_short[cands], "Bump search significance": scan_val[cands]}
    #df1=pd.DataFrame(data=df)
    #print(df1)
    


    N = 500000
    mydata=[]
    i = 1
    while i < N+1:
        valuex=rnd.gauss(params[1],params[2])
        mydata.append(valuex)
        i += 1

    ref=np.histogram(mydata, bins=bins,density=True)   


    plt.figure(figsize=(12, 8))
    plt.title("Test distribution")
    scan=plt.hist(
                scan_val,
                bins=bins,
                histtype="step",
                label="data",
                linewidth=2,
                density=True
    )


    resid=[]
    for i in range(0,len(bin_centers)):
        nearest=np.argmin(np.abs(x_fit-scan[1][i]))
        resid.append(scan[0][i]-y_fit[nearest])

    plt.figure()
    plt.step(bin_centers,resid)
    plt.title("Residuals from Gaussian")
    plt.xlabel("($\overline{P}_{obs}$-SG)/$sigma$")
    plt.ylabel("Normalised count")
    plt.savefig(f"{bump_dir}/residuals.png",dpi=150)
    plt.close()
        

    """
   
    for i in tqdm(range(power_spec.size), desc="Performing scan on combined spec"):
    
    width_results = []

    for m in valid_widths:
        left = i - m // 2
        right = left + m

        if left < 0 or right > power_spec.size:
            continue

        x = unbinned[left:right]
        sigma = sigma_c[left:right]
        valid = np.isfinite(x) & np.isfinite(sigma) & (sigma > 0)

        if not np.any(valid):
            continue

        weights = 1.0 / sigma[valid]**2
        combined = np.sum(weights * x[valid])
        combined_sigma = np.sqrt(1.0 / np.sum(weights))

        width_results.append(combined / combined_sigma)

    if width_results:
        scan_val[i] = max(width_results)
    
    """
    return scan_val

