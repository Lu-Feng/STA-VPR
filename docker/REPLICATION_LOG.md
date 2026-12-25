---
venue: RAL
year: 2021
repo: Lu-Feng__STA-VPR
url: https://github.com/Lu-Feng/STA-VPR
commit: 25dcfee
paper: "STA-VPR: Spatio-Temporal Alignment for Visual Place Recognition"
languages: Python (Numba CUDA, PyTorch, Keras/TensorFlow)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.sh, docker/run_demo.sh, docker/run_stavpr.py, docker/compare.py
base_image: tensorflow/tensorflow:1.10.0-gpu-py3
gpu_required: "no (optional; without a GPU that CUDA 9.0 supports, the demo uses the CPU)"
data: "downloaded (authors' Dropbox: Nordland 457 MB, UA 141 MB, Berlin A100 46 MB, Gardens Point 32 MB; DenseNet161-Places365 110 MB; Keras VGG16 553 MB)"
demo: "authors' STAVPRdemo.py on the paper's datasets with both pretrained backbones; max F1 against Table IV"
run_command: docker/fetch_data.sh <data> && docker build -t osrr/lu-feng__sta-vpr:demo . && docker run --rm --gpus all -v <data>:/data osrr/lu-feng__sta-vpr:demo
result: success
result_detail: "all 12 STA-VPR cells of Table IV within the tolerances set beforehand, 11 of them within 0.005 (synth-Nord 0.900/0.987 vs 0.904/0.985, Nordland 0.975/0.994 vs 0.977/0.994; Berlin VGG 0.832 vs 0.857); needs a repair of a race condition in the released GPU kernel, which alone gives 0.177 on synth-Nord on this small GPU"
fixes: "single-GPU device index; TensorFlow memory growth; race condition in the GPU sequence matching (LMDTW_Process) removed in a copy; Berlin A100 GroundTruth.csv used instead of the identity; one misnamed Berlin image; image names through links; feature lists stored once to fit 6 GB of RAM"
image_size: 4.57 GB
build_minutes: 14
work_minutes: 352
date: "2026-12-25"
---

## Summary

STA-VPR matches places with mid-layer CNN features: an adaptive DTW aligns 7 vertical strips of two images (spatial
alignment) and LM-DTW aligns a 20-frame query sequence with the reference sequence (temporal alignment). All data and
weights are still online, and the README's exact versions (Python 3.5, CUDA 9.0, PyTorch 1.1, TensorFlow 1.10,
Numba 0.44.1) still install and run on a Pascal GPU with driver 580. All 12 STA-VPR cells of Table IV
(6 datasets, 2 backbones) come out within the tolerances set beforehand, 11 of them within 0.005. The claim of the paper
holds: on synth-Nord F1 goes from 0.11 without alignment to 0.90 (DenseNet) and 0.99 (VGG).

Two things have to be known to get these numbers. (1) The released GPU kernel for sequence matching has a race
condition: with the 3584 references of Nordland on this 10-core Quadro P3000 it loses most results and F1 falls to
0.177 on synth-Nord (paper 0.904). The authors' own CPU version of the same function gives 0.900 on the same distance
matrix. The kernel was repaired in a copy. (2) Berlin A100 has to be scored with the `GroundTruth.csv` in the authors'
archive; the script as released compares with "query i = reference i" and gives 0.584 instead of 0.873.

## Repository

- `STAVPRdemo.py` (main script, F1 and PR curve), `STAVPR.py` (Numba CUDA kernels), `STAVPR_nonumba.py` (plain Python),
  `densenet.py`, `vgg.py` (features), `temporal_align.py`, `spatial_align.py`, `STAVPRconfig.yaml`. HEAD 25dcfee.
- No Docker files, no licence file, no training code. The networks are pretrained backbones used as they are.

## Steps

1. Read the paper (arXiv 2103.13580) and the code. The settings agree: l = 20, beta = 2 (candidate of 40 frames), 7 strips,
   xi = 3 (`|i-j| > 2` excluded), and adaptive parameter a = sqrt(1 + |I - 4|). The tolerance is in the config file; Table I
   gives 3 frames for Nordland, synth-Nord and UA, and 2 for Gardens Point and Berlin A100.
2. Pass criterion, written before the first run: all 12 STA-VPR cells of Table IV without GRP/RA (the paper's default)
   within 0.02 (Gardens Point, UA), 0.03 (Nordland, synth-Nord; the authors warn that the released images are resized) or
   0.05 (Berlin A100, only 62 query sequences), and on synth-Nord a gain of at least 0.5 over no alignment for both
   backbones. The CSV was named as the ground truth of Berlin A100 at that point.
3. Data: the four Dropbox links and both weight links work (1.34 GB). The MIT server gave about 13 KB/s per connection.
   The Berlin archive has one file without a dot (`Live/image0060png`), which the fetch script renames. synth-Nord is
   made with the authors' `synth_Nord.py` from the Nordland archive.
4. Image: `tensorflow/tensorflow:1.10.0-gpu-py3` already is Ubuntu 16.04, Python 3.5.2 and CUDA 9.0 with libNVVM, which
   Numba finds through `NUMBAPRO_NVVM` and `NUMBAPRO_LIBDEVICE`. First build failed only because
   `opencv-python-headless 4.2.0.32` does not exist (4.1.2.30 used).
5. `docker/run_stavpr.py` copies the scripts to a temporary directory, applies text substitutions to the copy
   (`patches()`), writes the config and runs `STAVPRdemo.py`. No tracked file is changed. Substitutions:
   - `CUDA_VISIBLE_DEVICES` "1" -> "0" (the script hides the only GPU of a one-GPU machine);
   - TensorFlow `allow_growth` (it reserves the whole GPU otherwise and Numba gets nothing);
   - Berlin A100: ground truth from the CSV;
   - the repaired LM-DTW kernel (step 7);
   - VGG features stored in one array instead of lists (step 8);
   - images are linked as `ImageXXX.jpg`, instead of editing the file pattern as the README proposes.
6. The runs on Gardens Point, UA and Berlin A100 matched the paper at once. With VGG the process sometimes ends with a
   segmentation fault after it has printed the F1-score (TensorFlow and Numba closing the same GPU, not confirmed); the
   runner accepts the result and prints the exit code.
7. synth-Nord with DenseNet gave **0.1771** (paper 0.904), while the single-image F1 was 0.767. All matches were in the last
   references (IDs of 3200 and above). Cause: every thread of `LMDTW_Process` (`STAVPR.py:20`) first sets the whole shared
   `tempList` to 1.0 and at the end searches its minimum. If the GPU cannot hold all blocks at once, blocks that start late
   erase the results of the finished ones. Evidence:
   - the authors' CPU `LMDTW` on the same saved matrix gives F1 0.8997 (2912 of 3565 sequences correct; the GPU 330);
   - with the matrix cut to fewer references, the released kernel agrees with the repaired one in 510 of 510 test queries
     at 1000 references, but in 150 of 510 at 2000 and 46 of 510 at 3584. The smallest ID it returns is 1600 for 2000-3000
     references and 3200 for 3584, so the results are erased every 1600 references (200 blocks) on this 10-core GPU;
   - on the small datasets (85, 200 and 646 references) GPU and CPU give the same match for every sequence.
   The paper used a GTX Titan X, which has 24 cores. If blocks scale with cores it holds 480 of them, enough for the 448 of
   Nordland, so the authors would not have seen it (an inference, not tested). The repair sets the list and searches the
   minimum on the host. It gives the same match as the CPU version in 3565 of 3565 sequences, both on
   Nordland with DenseNet and on synth-Nord with VGG.
   **The numbers of the criterion were not changed, but the repair was added after this failed run.** With the released
   kernel the criterion fails on this GPU.
8. synth-Nord with VGG was first killed by the 6 GB memory limit of the container (kernel log: memory cgroup out of
   memory). The features of 7168 images were held twice. Storing them once needs 3.7 GB, and the
   distance matrices of Gardens Point DL&NR (with and without alignment) are byte-identical before and after.
9. Extra checks: `STAVPRdemo.py` counts the first and last 10 query frames as correct without a check
   (`PRcurve_sequence`, lines 55-60). The authors' `temporal_align.py` shows that all 20 are within the tolerance in the 8 runs
   on the small datasets, so the F1 does not change. A separate script (scratch only) recomputes the F1 from the printed
   matches and gives the same values.

## Result

Max F1, ours / paper (Table IV). "fixed" is the kernel without the race; on the first four datasets it makes no difference.

| Dataset | STA-VPR DenseNet | STA-VPR VGG | no alignment DenseNet | no alignment VGG pool4 |
| --- | --- | --- | --- | --- |
| Gardens Point DL&DR | 0.972 / 0.972 | 0.980 / 0.979 | 0.898 / 0.898 | 0.847 / 0.847 |
| Gardens Point DL&NR | 0.969 / 0.969 | 0.980 / 0.979 | 0.834 / 0.834 | 0.738 / 0.738 |
| UA | 0.968 / 0.968 | 0.991 / 0.991 | 0.955 / 0.955 | 0.980 / 0.979 |
| Berlin A100 (CSV) | 0.873 / 0.873 | 0.832 / 0.857 | 0.734 / 0.714 | 0.527 / 0.683 |
| Nordland (fixed) | 0.975 / 0.977 | 0.994 / 0.994 | not run / 0.919 | not run / 0.987 |
| synth-Nord (fixed) | 0.900 / 0.904 | 0.987 / 0.985 | 0.110 / 0.116 | 0.112 / 0.114 |

Other values:

| | ours | paper |
| --- | --- | --- |
| synth-Nord DenseNet, released GPU kernel | 0.177 | 0.904 |
| Berlin A100, identity ground truth as in the script, DenseNet / VGG | 0.584 / 0.633 | 0.873 / 0.857 |
| GRP + RA, DL&DR, DenseNet / VGG | 0.980 / 0.972 | 0.960 / 0.978 |
| GRP + RA, DL&NR, DenseNet / VGG | 0.936 / 0.944 | 0.947 / 0.953 |
| GRP + RA, UA, DenseNet / VGG | 0.944 / 0.989 | 0.963 / 0.990 |
| GRP + RA, Berlin A100, DenseNet / VGG | 0.815 / 0.815 | 0.857 / 0.801 |
| Vanilla DTW (Table III), DenseNet, DL&DR / DL&NR | 0.953 / 0.947 | 0.953 / 0.947 |
| VGG fc6 without alignment, DL&DR / DL&NR / Berlin | 0.916 / 0.671 / 0.527 | 0.916 / 0.671 / 0.527 |

GRP uses a random projection without a seed, one run each, so those cells are not expected to match exactly.

Output of `docker/compare.py` on the 12 cells. The first eight come from the documented `docker run` (default user, read-only
data, no network), which printed `RESULT: PASS` for them; the Nordland and synth-Nord runs were started one by one with
`run_stavpr.py` in the same image, not with `run_demo.sh all`.

```
[demo] dataset     backbone  method          F1   paper    diff
[demo] gp-dldr     densenet  STA-VPR      0.972   0.972  -0.000  ok
[demo] gp-dldr     vgg       STA-VPR      0.980   0.979  +0.001  ok
[demo] gp-dlnr     densenet  STA-VPR      0.969   0.969  -0.000  ok
[demo] gp-dlnr     vgg       STA-VPR      0.980   0.979  +0.001  ok
[demo] ua          densenet  STA-VPR      0.968   0.968  +0.000  ok
[demo] ua          vgg       STA-VPR      0.991   0.991  +0.000  ok
[demo] berlin      densenet  STA-VPR      0.873   0.873  +0.000  ok
[demo] berlin      vgg       STA-VPR      0.832   0.857  -0.025  ok
[demo] nordland    densenet  STA-VPR      0.975   0.977  -0.002  ok
[demo] synth-nord  vgg       STA-VPR      0.987   0.985  +0.002  ok
[demo] nordland    vgg       STA-VPR      0.994   0.994  +0.000  ok
[demo] synth-nord  densenet  STA-VPR      0.900   0.904  -0.004  ok
[demo] synth-nord  densenet  no-align     0.110   0.116  -0.006  alignment gains 0.790
[demo] synth-nord  vgg       no-align     0.112   0.114  -0.002  alignment gains 0.875
[demo] 12 of the 12 STA-VPR cells of Table IV evaluated
[demo] RESULT: PASS
```

## Reviewer note (2026-12-25)

The F1-scores of nine of the twelve cells were computed again from the saved distance matrices, with separate code for the
sequence matching and the score (numpy, no GPU). They agree with the table: Gardens Point DL&DR DenseNet 0.9716, DL&NR VGG 0.9795,
UA VGG 0.9914, Berlin DenseNet 0.8732 and VGG 0.8321, synth-Nord DenseNet 0.8997 and VGG 0.9869, Nordland DenseNet 0.9753 and VGG 0.9942. This
code shares nothing with the repaired kernel, so the repair restores the published algorithm and does not change it.

## Test of this branch

Tested on 2026-12-25 on a second computer (2 CPU cores, 24 GB of RAM for the container). Its GPU is an RTX 3090, which CUDA 9.0 does
not support. **So everything in this section ran on the CPU, and the GPU path was not run again.**

Changes since the first replication:
- `run_stavpr.py` asks the NVIDIA driver for the architecture of the GPU. If CUDA 9.0 does not support it, or there is no GPU, it says
  so and uses the CPU. `--device gpu` stops with a message instead. Both cases were tested, with the RTX 3090 and without a GPU.
- On the CPU, PyTorch and TensorFlow (a CPU build of the same version 1.10) compute the features, and the authors' CPU version of the
  matching, `STAVPR_nonumba.py`, is compiled with Numba in the temporary copy. One change for speed: the cosine distances of the strips
  come from a matrix product, not from one `pdist` call each.
- On a supported GPU nothing changes: the patched copies of the authors' files are identical, byte by byte, to those of the first
  replication in all 72 combinations of options that were compared.

Max F1 on the CPU, compared with the GPU of the first replication:

| Dataset | DenseNet CPU / GPU / paper | VGG CPU / GPU / paper |
| --- | --- | --- |
| Gardens Point DL&DR | 0.9716 / 0.972 / 0.972 | 0.9795 / 0.980 / 0.979 |
| Gardens Point DL&NR | 0.9689 / 0.969 / 0.969 | 0.9795 / 0.980 / 0.979 |
| UA | 0.9680 / 0.968 / 0.968 | 0.9914 / 0.991 / 0.991 |
| Berlin A100 (CSV) | 0.8732 / 0.873 / 0.873 | 0.8321 / 0.832 / 0.857 |
| synth-Nord, complete | 0.8997 / 0.900 / 0.904 | 0.9869 / 0.987 / 0.985 |

The default demo (first four datasets) ran from a fresh clone of the branch and printed `RESULT: PASS`, in 21 minutes
(an earlier run took 30). Berlin A100 also ran without the NVIDIA driver. The two
synth-Nord runs were started one by one (41 and 55 minutes). Nordland and the runs without alignment on synth-Nord were not repeated.
With spatial alignment only, synth-Nord gives 0.767 with DenseNet; Fig. 6 of the paper has 0.77.

Other checks:
- **F1 with separate code.** The ten scores were computed again from the saved distance matrices, with another implementation of the
  sequence matching and the score. All agree to four digits.
- **The race condition.** With the same synth-Nord matrix, we kept only the results of the references from 3200 on, as if the
  earlier ones had been erased. This gives F1 0.1771 with DenseNet, the value of the released kernel on the Quadro P3000.
  The released kernel itself was not run here, because the GPU is not supported by these versions.
- **Berlin A100 with VGG.** Other ways to read the images do not give the two values of the paper (0.857 with alignment, 0.683
  without): area interpolation 0.832 / 0.527, JPEG compression 0.841 / 0.527, no `preprocess_input` 0.824 / 0.566, RGB instead of BGR
  0.904 / 0.566, RGB with nearest-neighbour interpolation 0.797 / 0.554.
- **Issue #2.** The screenshots show an RTX 3080 Ti, also not supported by these versions, and sequence distances of 0.0001 to 0.0008
  between different places. The features were probably wrong because of the GPU. This was not tested.
- **First and last 10 query frames.** The paper says that they are "compensated with temporal frame alignment", so counting them as
  correct after this check is the intended use.

## How to reproduce

These are the commands of the first replication, which needs an NVIDIA GPU that CUDA 9.0 supports (tested on Pascal; Turing
and newer are not supported). The branch of this file also runs on the CPU, with the same commands (see "Test of this branch").

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Lu-Feng__STA-VPR.git
cd Lu-Feng__STA-VPR
docker/fetch_data.sh <data>                       # absolute path; 1.34 GB
docker build -t osrr/lu-feng__sta-vpr:demo .
# Gardens Point, UA, Berlin A100 with both backbones (about 5 minutes)
docker run --rm --gpus all -v <data>:/data osrr/lu-feng__sta-vpr:demo
# also Nordland and synth-Nord (12 cells, more than an hour on a Quadro P3000)
docker run --rm --gpus all -v <data>:/data osrr/lu-feng__sta-vpr:demo docker/run_demo.sh all
# one run; --lmdtw released shows the race on a small GPU
docker run --rm --gpus all -v <data>:/data osrr/lu-feng__sta-vpr:demo \
    python3 docker/run_stavpr.py --dataset synth-nord --model densenet --lmdtw released
```

## Limitations / notes

- Berlin A100 with VGG pool4 is the only part that does not match: 0.832 against 0.857 with alignment (within the 0.05
  allowed) and 0.527 against 0.683 without. fc6 of the same network gives the paper's 0.527, so images, ground truth and
  weights are right. Is the paper's pool4 cell for Berlin from another setting? Not known.
- The first version of the image had no CPU path: `densenet.py` calls `.cuda()` and TensorFlow 1.10 GPU does not import without
  the driver library. This branch adds one. `--nonumba` moves only the matching to the CPU and was not run to the end.
- `vgg.py` gives OpenCV's BGR image to `preprocess_input`, which expects RGB. Left as it is, since the paper's numbers
  come from it.
- Not run: Nordland without alignment, GRP + RA on Nordland and synth-Nord, vanilla DTW on Nordland and synth-Nord, and the
  sliding window of Table III (not in the code). `run_demo.sh all` was not run as one command.
- Times are not compared with Table V: the computer was shared. One Nordland or synth-Nord run takes about 16 minutes.
- The other methods of Table IV (SeqSLAM, NetVLAD, SAES, SSM-VPR) are not in the repository and were not run.
