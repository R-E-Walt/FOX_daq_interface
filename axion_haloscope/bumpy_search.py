from __future__ import annotations
import matplotlib.pyplot as plt

import numpy as np
from pathlib import Path
import pyBumpHunter as bh
from scipy.special import gammainc as G 
import math
from tqdm import tqdm
from scipy.optimize import curve_fit
import random as rnd
from datetime import datetime
from axion_haloscope.utils                import create_directory

import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)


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
        power_spec: np.ndarray,
        freq_grid: np.ndarray,
        sigma_c: np.ndarray,
        run_dir: Path,
        fs_start: int,
        bin_width_max: int,
        fs_step: int,
        bins: int,
        crop_min: float,
        crop_max: float,
        grand_spec_max: float,
        
    ):

    bump_dir = create_directory(run_dir, "bump_search")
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

    plt.figure()
    plt.plot(freq_grid,power_spec)
    plt.title("Combined spec")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("PSD [V^2/Hz]")
    plt.xlim(-1e6,2.5e6)
    plt.savefig(f"{bump_dir}/comb.png",dpi=150)
    plt.close()
# =======================================================
    # Trim to get rid of SG end wobbles
    # =======================================================

    unbinned_data=[]
    freqs_short=[]
    sigmas=[]
    for i in range(0,len(power_spec)):
        if crop_max>freq_grid[i]>crop_min:
            unbinned_data.append(power_spec[i])
            freqs_short.append(freq_grid[i])
            sigmas.append(float(sigma_c[i]))

    unbinned=unbinned_data

    # set maximum rebin to around 100 kHz width
    fs_end = int(bin_width_max/((np.max(freqs_short)-np.min(freqs_short))/len(freqs_short)))
    print(f"Maximum binning factor: {fs_end}")
    print(f"Maximum bin width [Hz]: {(freqs_short[1]-freqs_short[0])*fs_end}")
        
    # =====================================================
    # Average z score over diff bins
    # =====================================================
    """
    Maybe an average?
    """
    scan_val = np.zeros_like(unbinned)

    for i in tqdm(range(0,len(scan_val)),desc="Performing bump scan on combined spec"):
        #if p_val[i]>0:
        ms=[]
        for m in range(fs_start, fs_end,fs_step):
            left = int(i - m // 2)
            right = left + m
            ms.append(m)
            interval=np.asarray(unbinned[left:right])
            sseg=np.asarray(sigmas[left:right])
           

            weights = 1.0 / sseg**2
           
            if np.sum(sseg)>0:
                scan_val[i]=scan_val[i]+np.sum(weights * interval) / (np.sqrt(np.sum(weights)))

    scan_val=(scan_val/len(ms))
    scan_val=scan_val*(grand_spec_max/np.max(scan_val))

    # =====================================================
    # Pick out some candidates
    # =====================================================

    #start with slightly tweaked version of find_candidates

    # by height and separation:
    min_separation=3
    std=np.std(scan_val)
    thresh=std
    raw = np.where(scan_val >= thresh)[0].tolist()
    if not raw:
        return [], scan_val
    cand_ind = []
    i = 0
    while i < len(raw):
        j = i
        group = [raw[i]]
        while j + 1 < len(raw) and (raw[j+1] - raw[j]) <= min_separation:
            j += 1
            group.append(raw[j])
        cand_ind.append(max(group, key=lambda k: scan_val[k]))
        i = j + 1

    # by width
    cand_suit=[]
    for i in cand_ind:
        m=i
        n=i
        while scan_val[m]>0 and m>0:
            m=m-1
        while scan_val[n]>0 and n<len(scan_val)-1:
            n=n+1
        diff=freqs_short[n]-freqs_short[m]
        if 1e6>diff>1e3:
            cand_suit.append(int(i))
        else:
            print("Candidate peak unsuitable width")
    
    plt.figure(figsize=(13,7))
    plt.plot(freqs_short,scan_val)
    freqs_short=np.asarray(freqs_short)
    cand_suit=np.asarray(cand_suit)
    if len(cand_suit)>0:
        plt.scatter(freqs_short[cand_suit],scan_val[cand_suit],color='orange',label="Candidates")
    plt.hlines(thresh,  xmin=np.min(freqs_short), xmax=np.max(freqs_short),color="tab:red", ls="--", label=f"threshold ({thresh:.2f}σ)")
    plt.hlines(3, xmin=np.min(freqs_short), xmax=np.max(freqs_short),color="tab:orange", ls="--", label=f"Observation (3σ)")
    plt.hlines(5, xmin=np.min(freqs_short), xmax=np.max(freqs_short),color="tab:purple", ls="--", label=f"Discovery (5σ)")
    plt.xlim(np.min(freqs_short),np.max(freqs_short))
    plt.legend()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Z Score")
    plt.title("Grand spectrum bin averages")
    plt.tight_layout()
    plt.savefig(f"{bump_dir}/grand_average.png",dpi=150)
    plt.close()

    # =======================================================
    # Compare noise to Gaussian
    # =======================================================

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
    plt.legend()
    plt.title("Gaussian-Noise Comparison")
    plt.ylabel("Normalised counts")
    plt.grid()
    plt.savefig(f"{bump_dir}/scan_hist.png",dpi=150)
    plt.close()

    # ================================
    # Residuals from Gaussian
    # ================================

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
    fit_hist_x=[]
    fit_hist_y=[]
    for i in range(0,len(bin_centers)):
        nearest=np.argmin(np.abs(x_fit-scan[1][i]))
        fit_hist_y.append(y_fit[nearest])
        fit_hist_x.append(x_fit[nearest])
        resid.append(scan[0][i]-y_fit[nearest])

    plt.figure()
    plt.step(bin_centers,resid)
    plt.title("Residuals from Gaussian")
    plt.grid()
    plt.xlabel(r"($\overline{P}_{obs}$-SG)/$\sigma$")
    plt.ylabel("Normalised count")
    plt.savefig(f"{bump_dir}/residuals.png",dpi=150)
    plt.close()

    # Check that the reference Gaussian still looks ok
    
    plt.figure()
    plt.step(bin_centers,scan[0])
    plt.step(bin_centers, fit_hist_y)
    plt.title("Model Hist Check")
    plt.xlabel(r"($\overline{P}_{obs}$-SG)/$\sigma$")
    plt.ylabel("Normalised count")
    plt.savefig(f"{bump_dir}/model_check.png",dpi=150)
    plt.close()
            

    # ======================================
    # Averaged residuals for rebinned hist
    # ======================================

    res_avg = np.zeros_like(scan[0])
    additions=np.zeros_like(scan[0])

    unbinned=scan[0]
    
    for i in tqdm(range(0,len(res_avg)),desc="Performing scan on histogram"):
        for m in range(1, 8,1):
            left = int(i - m // 2)
            right = left + m
            interval=np.asarray(unbinned[left:right])
            res_avg[i]=res_avg[i]+np.mean(interval)
            additions[i]=additions[i]+1

    res_avg=res_avg/additions


    resid=[]
    fit_hist_x=[]
    fit_hist_y=[]
    for i in range(0,len(bin_centers)):
        nearest=np.argmin(np.abs(x_fit-scan[1][i]))
        fit_hist_y.append(y_fit[nearest])
        fit_hist_x.append(x_fit[nearest])
        resid.append(res_avg[i]-y_fit[nearest])

    plt.figure()
    plt.step(bin_centers,resid)
    plt.title("Residuals from Gaussian (Rebinned)")
    plt.grid()
    plt.xlabel(r"($\overline{P}_{obs}$-SG)/$\sigma$")
    plt.ylabel("Normalised count")
    plt.savefig(f"{bump_dir}/residuals_avg.png",dpi=150)
    plt.close()

    # ===================================================
    # Filter Candidates based on Gaussian residuals
    # ===================================================

    cands_final=[]
    for idx in cand_suit:
        cand_z=scan_val[idx]
        closest=np.argmin(np.abs(bin_centers-cand_z))
        if bin_centers[closest]<-1*np.min(bin_centers):
            mirror=np.argmin(np.abs(bin_centers+cand_z))
            if resid[closest]>0 and resid[closest]>resid[mirror]:
                cands_final.append(idx)
        else:
            cands_final.append(idx)

    plt.figure(figsize=(13,7))
    plt.plot(freqs_short,scan_val)
    freqs_short=np.asarray(freqs_short)
    cands_final=np.asarray(cands_final)
    if len(cands_final)>0:
        plt.scatter(freqs_short[cands_final],scan_val[cands_final],color='orange',label="Candidates")
    plt.hlines(thresh,  xmin=np.min(freqs_short), xmax=np.max(freqs_short),color="tab:red", ls="--", label=f"threshold ({thresh:.2f}σ)")
    plt.hlines(3, xmin=np.min(freqs_short), xmax=np.max(freqs_short),color="tab:orange", ls="--", label=f"Observation (3σ)")
    plt.hlines(5, xmin=np.min(freqs_short), xmax=np.max(freqs_short),color="tab:purple", ls="--", label=f"Discovery (5σ)")
    plt.xlim(np.min(freqs_short),np.max(freqs_short))
    plt.legend()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Z Score")
    plt.title("Grand spectrum with filterted candidates")
    plt.tight_layout()
    plt.savefig(f"{bump_dir}/filtered_cand.png",dpi=150)
    plt.close()

    # =========================
    # PyBumpHunter
    # =========================
    
    rang = [np.min(x_fit),np.max(x_fit)]
    hunter = bh.BumpHunter1D(
    rang=rang,
    width_min=1,
    width_max=6,
    width_step=1,
    scan_step=1,
    npe=100,
    nworker=1,
    seed=None,
    )

    # Call the bump_scan method
    print("####bump_scan call####")
    begin = datetime.now()
    hunter.bump_scan(scan[0], fit_hist_y)
    end = datetime.now()
    print(f"time={end - begin}")
    print("")

    # Print bump
    print(hunter.bump_info(scan[0]))

    # Get and save tomography plot
    # P values for different tested widths of window
    hunter.plot_tomography(scan[0], filename=f"{bump_dir}/tomography.png")

    # Get and save bump plot
    hunter.plot_bump(scan[0], fit_hist_y, filename=f"{bump_dir}/bump.png")

    # Get and save statistics plot
    hunter.plot_stat(show_Pval=True, filename=f"{bump_dir}/BH_statistics.png")
   
    return scan_val, errs

