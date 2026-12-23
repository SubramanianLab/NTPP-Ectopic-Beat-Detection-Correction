# NTPP Beat Correction

This repository contains the reference implementation of a neural temporal point process (NTPP) that detects and corrects erroneous and ectopic heartbeats in a series of R-peak times. It accompanies the paper *A Neural Temporal Point Process for Real-Time Detection and Correction of Erroneous and Ectopic Heartbeats* by Ananya Dua and Sandya Subramanian ([preprint: link to be added]).

## Overview

Accurate heartbeat times are the foundation for analyzing electrocardiogram (ECG) and photoplethysmogram (PPG) recordings. Heart rate and heart rate variability (HRV) estimation, arrhythmia screening, and higher-level predictive modeling all depend on them. Automated and AI-driven pipelines in particular must first operate on a trustworthy sequence of beats, since errors introduced at this stage propagate to every model that follows. Beat correction is therefore a critical step in clinical monitoring, and equally in wearable, at-home, and longitudinal cardiac monitoring, where recordings can last several days and artifacts occur naturally.

Most correction methods in common use are rule-based heuristics, which can degrade over prolonged recordings or when the heart rhythm changes over time. Probabilistic point-process methods model the timing of heartbeats explicitly and are physiologically grounded and interpretable, but they re-estimate their parameters at every step, which is computationally demanding for recordings of several days. This project keeps the probabilistic framework and learns the distribution of the next interval with a neural network, so that multi-day recordings can be corrected in a single pass on a laptop.

A gated recurrent unit (GRU) summarizes the history of RR intervals and predicts the distribution of the next interval as a mixture of lognormals. Each new beat is compared with this prediction and tested against four types of error: extra, missed, misplaced, and two consecutive misplaced beats. When an error is found, the beat is removed, inserted, or moved to its most likely time.

Several properties make the method practical for long recordings:

- **It needs no training data or annotations.** The network is pretrained on the first five minutes of each recording and then adapts online as heart rate and variability change over the day.
- **It works with any beat detector.** The only input is a list of beat times, so the raw ECG is not required.
- **It scales to multi-day recordings.** The cost per beat does not grow with the length of the recording. In the paper, ambulatory recordings of 44–72 hours were each processed in 12–40 minutes on one core of an Apple M1 Pro laptop.
- **It runs locally.** Recordings do not need to be uploaded or leave your computer.

## Installation

The code requires Python 3.9 or later, along with NumPy, SciPy, and PyTorch. A GPU is not needed.

```bash
git clone https://github.com/SubramanianLab/NTPP-Ectopic-Beat-Detection-Correction.git
cd NTPP-Ectopic-Beat-Detection-Correction
pip install -r requirements.txt
```

## Quick start

The `examples` folder contains a synthetic 15-minute recording with two missed beats, two extra beats, two misplaced beats, and one pair of consecutive misplaced beats. To correct it, run:

```bash
python ntpp_detector.py --input_file examples/rpeaks_example.txt --labels_file labels.txt
```

The detector should find all seven errors and leave the other beats unchanged:

```
   0  normal                                1044
   1  inserted (missed beat)                   2
   2  removed (extra beat)                     2
   3  moved (misplaced beat)                   2
   4  moved (two misplaced beats)              2
```

You can compare your output with `examples/labels_example.txt`.

## Preparing your data

The input is a text file with one R-peak time per line, **in seconds**. Many beat detectors return sample indices instead, which need to be divided by the sampling rate first:

```python
import numpy as np

np.savetxt("rpeaks.txt", sample_indices / sampling_rate, fmt="%.6f")
```

If the median RR interval is not between 0.25 and 3 seconds, the detector stops with an error, since this usually means that the times are in milliseconds or samples.

## Output

The output file has one row per beat, with its time in seconds and a code that describes what was done to it, separated by a tab.

| Code | Meaning |
|---|---|
| 0 | Normal beat, unchanged |
| 1 | Beat inserted where one was missed |
| 2 | Extra beat, removed |
| 3 | Misplaced beat, moved |
| 4 | One of two consecutive misplaced beats, moved |
| 32 | Extra beat, removed during burn-in before pretraining |
| 64 | First beat after a long gap that was left unfilled |

Inserted and moved beats are listed at their corrected times. Removed beats stay in the file at their original times and need to be dropped to obtain the corrected series.

### Using the corrected series for HRV

The following example extracts the corrected RR intervals and computes two common HRV measures. Intervals that span an unfilled gap are not true RR intervals and are therefore excluded.

```python
import numpy as np

times, codes = np.loadtxt("labels.txt", unpack=True)
keep = ~np.isin(codes, (2, 32))
times, codes = times[keep], codes[keep]

rr = np.diff(times)
rr[codes[1:] == 64] = np.nan

sdnn = 1000 * np.nanstd(rr, ddof=1)
rmssd = 1000 * np.sqrt(np.nanmean(np.diff(rr) ** 2))
print(f"SDNN {sdnn:.1f} ms, RMSSD {rmssd:.1f} ms")
```

### Calling the detector from Python

```python
import numpy as np
import torch
from ntpp_detector import MixtureOfLogNormalsGRU, NTPPDetector

torch.manual_seed(42)
detector = NTPPDetector(MixtureOfLogNormalsGRU())
beat, counts = detector.detect_and_correct(np.loadtxt("examples/rpeaks_example.txt"))

while beat is not None:
    print(beat.time, beat.code)
    beat = beat.next
```

## How it works

### Interval model

Let $u_k$ be the time of the most recently accepted beat and $w_{k+1} = u_{k+1} - u_k$ the interval to the next one. The GRU encodes the history of intervals $\mathcal{H}_k$, and its output layer gives the density of the next interval, $f(\cdot \mid \mathcal{H}_k)$, as a mixture of eight lognormals. The density of the sum of the next $n$ intervals, $f_{S_n}(\cdot \mid \mathcal{H}_k)$, is derived from the same model with the Fenton–Wilkinson approximation and accounts for the dependence between successive intervals.

### Error hypotheses

If the next beat is normal, its log-likelihood is $p = \log f(w_{k+1} \mid \mathcal{H}_k)$. This is the reference against which each error hypothesis is compared, and a hypothesis is considered only if it exceeds the reference by a threshold $\eta$.

- **Extra beat.** The beat $u_{k+1}$ is an artifact, such as noise, and the true interval runs from $u_k$ to $u_{k+2}$. Its log-likelihood is $p_e = \log f(u_{k+2} - u_k \mid \mathcal{H}_k)$, and the hypothesis holds if $p_e > p + \eta_e$. The beat is removed.

- **Missed beat.** A true beat between $u_k$ and $u_{k+1}$ was not detected, so the observed interval is the sum of two. Its log-likelihood is $p_s = \log f_{S_2}(w_{k+1} \mid \mathcal{H}_k)$, and the hypothesis holds if $p_s > p + \eta_s$. A beat is inserted at the most likely time, or two beats if the interval is longer than 2.5 times the expected one.

- **Misplaced beat.** The beat $u_{k+1}$ is a true beat at the wrong time. This includes premature ectopic beats, which are moved to the time expected in sinus rhythm. The test covers the same span as the extra-beat test but treats it as the sum of two intervals: $p_m = \log f_{S_2}(u_{k+2} - u_k \mid \mathcal{H}_k)$. The hypothesis holds if $p_m > p + \eta_m$, and the beat is moved to its most likely time.

- **Two misplaced beats.** The beats $u_{k+1}$ and $u_{k+2}$ are both at the wrong time, as in a couplet of premature beats. The log-likelihood is $p_t = \log f_{S_3}(u_{k+3} - u_k \mid \mathcal{H}_k)$, and the hypothesis holds if $p_t > \max(p, p_m) + \eta_t$. Both beats are moved jointly.

Beat times are chosen to maximize the joint likelihood of the resulting intervals, using a grid search followed by L-BFGS refinement.

### Look-back

Some ectopic beats arrive only slightly early and pass as normal. The compensatory pause that follows then makes the next, normal beat look misplaced. When a misplaced hypothesis holds and the interval $w_{k+1}$ is longer than expected, the detector therefore also considers moving the preceding beat $u_k$.

### Validation

The tests above only propose corrections. Before one is applied, the detector compares the likelihood of the next three intervals with and without it, and the correction must raise their log-likelihood by a stricter margin $\hat{\eta}$. If several corrections meet their margins, the one with the largest gain beyond its margin is applied. This step prevents corrections that fit a single interval well but make the following rhythm less plausible.

### Online adaptation

Every 15 beats, the output layer is updated on the corrected intervals of the preceding 90 seconds. Intervals next to an inserted or moved beat and remaining outliers are left out of this update, so that errors are not learned as normal rhythm. The GRU itself keeps its pretrained weights.

The full derivations are given in the paper and its appendices.

## Performance

The paper evaluates the detector in three settings with the default parameters.

| Data | Setting | Result |
|---|---|---|
| [MIT-BIH Long-Term ECG Database](https://physionet.org/content/ltdb/) | 5 records of 20.5–23.5 h with 43,534 scored ectopic beats | Sensitivity 0.902, specificity 0.994, PPV 0.944 |
| [Fantasia Database](https://physionet.org/content/fantasia/) | 10 records of healthy subjects with artifacts injected into 1%, 5%, and 10% of beats | Sensitivity 0.960, 0.964, 0.959; F1 0.944, 0.969, 0.966 |
| Ambulatory ECG recorded at home | 10 complete recordings of 44–72 h, 2.7 million beats in total | 4.8 ms per beat on one laptop core |

On the injected artifacts, the detector found 99.6–100% of the missed beats, and the corrected RR-interval distributions stayed close to the clean ones (Wasserstein distance 0.13–0.52 ms). The datasets are not included in this repository.

## Parameters

The defaults are the values used for all results in the paper. The thresholds decide when a correction is proposed, and the margins decide when it is accepted.

| | Extra | Missed | Misplaced | Two misplaced |
|---|---|---|---|---|
| Threshold $\eta$ | `--eta_e` 2.0 | `--eta_s` 0 | `--eta_m` 2.0 | `--eta_t` 2.5 |
| Margin $\hat{\eta}$ | `--eta_imp_e` 8.75 | `--eta_imp_s` 3.85 | `--eta_imp_m` 6.5 | `--eta_imp_t` 20.0 |

Lowering a margin generally corrects more beats of that type, at the cost of altering more normal beats. All other options, including those for pretraining and online adaptation, are listed by:

```bash
python ntpp_detector.py --help
```

Results are reproducible for a given seed on the same machine. Floating-point differences between processors or PyTorch versions can change a small number of corrections.

## Limitations

- **Sinus rhythm.** The detector corrects beats toward an underlying sinus rhythm. It was evaluated on recordings in predominantly sinus rhythm and should not be used where an irregular rhythm needs to be preserved, such as sustained atrial fibrillation.
- **Subtle timing errors.** Only beat times are used, not the ECG waveform. Ectopic beats that arrive close to their expected time and misplaced beats with small shifts are therefore harder to detect. For example, 54% of injected beats shifted by 50–100 ms were found, compared with 97% of those shifted by at least 200 ms.
- **Burn-in.** The first five minutes are used for pretraining. Corrections are still made in this period, but it should be left out when evaluating performance.
- **Long gaps.** Intervals longer than three expected RR intervals are not filled, since there is no reliable rhythm from which to place the missing beats.
- **Intended use.** This is research software for preparing beat sequences for downstream analyses. It is not intended for clinical use.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{dua2026ntpp,
  title   = {A Neural Temporal Point Process for Real-Time Detection and Correction of Erroneous and Ectopic Heartbeats},
  author  = {Dua, Ananya and Subramanian, Sandya},
  journal = {bioRxiv},
  year    = {2026},
  note    = {Preprint}
}
```

The hypothesis-testing framework builds on the point-process method of Citi, Brown, and Barbieri:

> L. Citi, E. N. Brown, and R. Barbieri, "A real-time automated point-process method for the detection and correction of erroneous and ectopic heartbeats," *IEEE Transactions on Biomedical Engineering*, vol. 59, no. 10, pp. 2828–2837, 2012.

## License

This project is released under the BSD 3-Clause License. See [LICENSE](LICENSE) for details.
