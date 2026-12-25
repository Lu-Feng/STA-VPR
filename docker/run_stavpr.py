#!/usr/bin/env python3
"""Run the authors' STAVPRdemo.py on one dataset and print the F1-scores.

The tracked files are never edited: the five scripts are copied to a temporary
directory, the substitutions listed in patches() are applied to the copy, a
STAVPRconfig.yaml is written there, and STAVPRdemo.py is started from it.
"""
import argparse
import csv
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

SRC = os.environ.get("STAVPR_SRC", "/opt/sta-vpr")
DATA = os.environ.get("STAVPR_DATA", "/data")
# made from Nordland by the authors' synth_Nord.py; an absolute path is allowed
SYNTH = os.environ.get("STAVPR_SYNTH", "Nordland3584/synth_Nord")
FILES = ["STAVPRdemo.py", "STAVPR.py", "STAVPR_nonumba.py", "densenet.py", "vgg.py"]

# name: (reference dir, query dir, file pattern, references, queries, tolerance);
# the tolerances are those of Table I of the paper
DATASETS = {
    "nordland": ("Nordland3584/Summer", "Nordland3584/Winter", "{}.jpg", 3584, 3584, 3),
    "synth-nord": (SYNTH + "/Summer", SYNTH + "/Winter", "{}.jpg", 3584, 3584, 3),
    "gp-dldr": ("GardensPoint/day_left", "GardensPoint/day_right", "Image{:03d}.jpg", 200, 200, 2),
    "gp-dlnr": ("GardensPoint/day_left", "GardensPoint/night_right", "Image{:03d}.jpg", 200, 200, 2),
    "ua": ("UA/day", "UA/evening", "{}.jpg", 646, 646, 3),
    "berlin": ("BerlinA100/Reference", "BerlinA100/Live", "image{:04d}.png", 85, 81, 2),
}


# CUDA 9.0, PyTorch 1.1 and TensorFlow 1.10 have code for these GPUs only (Kepler to
# Volta). With newer ones the features can be wrong without an error (probably issue #2).
OLDEST, NEWEST = (3, 5), (7, 0)

FEATURES = '''class Features:
    """List-like store that writes each image's 7 local features into one array."""
    def __init__(self, id_range):
        self.data = np.empty((id_range[1] - id_range[0], 7, 14336), np.float32)
        self.count = 0

    def append(self, feature):
        self.data[self.count] = feature
        self.count += 1


'''


# The authors' CPU version (STAVPR_nonumba.py), compiled with Numba. The cosine distances
# of the strips come from one matrix product per block instead of one pdist call each.
CPU_ALIGN_OLD = '''def alignDistance(aC,H,flag=True):
    l_aC = len(aC)
    l_H = len(H)
    D_aCH = np.zeros([l_aC, l_H])
    sta = "start to compute distance matrix D_aCH"
    for ii in tqdm(range(D_aCH.shape[0]), sta):
'''
CPU_ALIGN_NEW = '''def unit(features):
    data = np.asarray(features, np.float32)
    return data / np.linalg.norm(data, axis=-1, keepdims=True)

def alignDistance(aC,H,flag=True):
    aC, H = unit(aC), unit(H)
    rows = []
    for start in range(0, len(aC), 64):
        part = aC[start:start + 64]
        cosine = 1 - np.dot(part.reshape(-1, part.shape[2]), H.reshape(-1, H.shape[2]).T)
        rows.append(alignBlock(cosine.reshape(len(part), 7, len(H), 7), flag))
    return np.concatenate(rows).astype(np.float32)

@numba.njit(parallel=True)
def alignBlock(cosine, flag):
    D_aCH = np.zeros((cosine.shape[0], cosine.shape[2]))
    for ii in numba.prange(D_aCH.shape[0]):
'''


def cpu_patches(args):
    """The changes for a computer without a GPU that CUDA 9.0 supports."""
    cpu = "STAVPR_nonumba.py"
    out = [
        ("STAVPRdemo.py", 'os.environ["CUDA_VISIBLE_DEVICES"] = "1"',
         'os.environ["CUDA_VISIBLE_DEVICES"] = ""'),
        ("STAVPRdemo.py", "from STAVPR import", "from STAVPR_nonumba import"),
        ("densenet.py", 'torch.load("densenet161_places365.pth.tar")',
         'torch.load("densenet161_places365.pth.tar", map_location="cpu")'),
        ("densenet.py", "    densenet = densenet.cuda()\n", ""),
        ("densenet.py", "        x = x.cuda()\n", "", 2),
        (cpu, "import math\n", "import math\nimport numba\n"),
        (cpu, "def LMDTW(D_CH):", "@numba.njit\ndef LMDTW(D_CH):"),
        (cpu, "np.zeros([Hl, 2])", "np.zeros((Hl, 2))"),
        (cpu, "np.zeros([Cl, Tl])", "np.zeros((Cl, Tl))", 2),
        (cpu, "np.zeros([l1, l2])", "np.zeros((l1, l2))", 2),
        (cpu, "pdist([aC[ii][i],H[jj][j]], 'cosine')", "cosine[ii, i, jj, j]"),
        (cpu, CPU_ALIGN_OLD, CPU_ALIGN_NEW),
        (cpu, "def cosineDistance(aC,H):\n",
         "def cosineDistance(aC,H):\n    return 1 - np.dot(unit(aC), unit(H).T)\n"),
    ]
    if args.variant == "vanilla":
        out.append((cpu, "a = math.sqrt(1.0 + abs(I3 - 3))", "a = 1.0"))
    return out


def gpu_patches(args):
    """The changes for a computer with one GPU that CUDA 9.0 supports."""
    out = [("STAVPRdemo.py", 'os.environ["CUDA_VISIBLE_DEVICES"] = "1"',
            'os.environ["CUDA_VISIBLE_DEVICES"] = "0"')]
    if args.variant == "vanilla":
        # "originalDTW set x=1" in the authors' comment
        out.append(("STAVPR.py", "a = math.sqrt(1.0 + abs(I3 - 3))", "a = 1.0"))
    if args.lmdtw == "fixed":
        # Every thread of LMDTW_Process resets the shared list of results and searches its
        # minimum. When the GPU cannot hold all blocks at once (3584 references on a small
        # GPU), late blocks erase the results of the finished ones. Do both on the host.
        out.append(("STAVPR.py", "    for i in range(Hl):\n        tempList[i][0]=1.0 ",
                    "    # (reset on the host) "))
        out.append(("STAVPR.py", "    d_tempList=cuda.device_array(tempList.shape, np.float32)",
                    "    tempList[:, 0] = 1.0\n"
                    "    d_tempList=cuda.to_device(tempList.astype(np.float32))"))
        out.append(("STAVPR.py", "    return d_out.copy_to_host()",
                    "    best = d_tempList.copy_to_host()\n"
                    "    i = int(np.argmin(best[:, 0]))\n"
                    "    return np.array([best[i, 0], i, i + best[i, 1]], np.float32)"))
    if args.nonumba:
        # README: "change STAVPR in Line 19 to STAVPR_nonumba"
        out.append(("STAVPRdemo.py", "from STAVPR import", "from STAVPR_nonumba import"))
    return out


def patches(args):
    """(file, old text, new text[, count]) for every change made to the copy."""
    out = cpu_patches(args) if args.device == "cpu" else gpu_patches(args)
    # TensorFlow 1.10 reserves the whole GPU by default and leaves nothing for Numba.
    # On the CPU it starts one thread per core of the computer, also in a limited container.
    options = ("intra_op_parallelism_threads={}".format(cpu_count()) if args.device == "cpu"
               else "gpu_options=tf.GPUOptions(allow_growth=True)")
    out.append(("vgg.py", "    base_model = VGG16(weights='imagenet')",
                "    import tensorflow as tf\n"
                "    from keras import backend as K\n"
                "    K.set_session(tf.Session(config=tf.ConfigProto(\n"
                "        " + options + ")))\n"
                "    base_model = VGG16(weights='imagenet')"))
    # Same features, stored once: the lists and their copies need more than 6 GB of RAM
    # for the 7168 Nordland images (14336 values x 7 strips each)
    out.append(("vgg.py", "    H=[]\n    aC=[]\n", "    H = Features(H_range)\n    aC = Features(aC_range)\n"))
    out.append(("vgg.py", "    return H,aC", "    return H.data, aC.data"))
    out.append(("vgg.py", "def vggFeature(", FEATURES + "def vggFeature("))
    out.append(("STAVPR.py", "rp_H, rp_aC = np.array(H), np.array(aC)",
                "rp_H, rp_aC = np.asarray(H), np.asarray(aC)"))
    if args.dataset == "berlin" and args.gt == "file":
        # the released ground truth is not "query i = reference i"
        out.append(("STAVPRdemo.py", "import yaml\n",
                    "import yaml\nimport json\nGT = json.load(open('ground_truth.json'))\n"))
        out.append(("STAVPRdemo.py", "midGT = int(i * interval + 0.5 * (l - 1))",
                    "midGT = GT[int(i * interval + 0.5 * (l - 1))]"))
        out.append(("STAVPRdemo.py", "abs(i-resultImgID[i])", "abs(GT[i]-resultImgID[i])"))
    if args.variant == "noalign":
        # the authors' commented-out line, on holistic (concatenated) features
        out.append(("STAVPRdemo.py", "    D_aCH = alignDistance(aC, H, GRPandRA_flag)",
                    "    D_aCH = cosineDistance(np.asarray(aC).reshape(len(aC), -1),\n"
                    "                           np.asarray(H).reshape(len(H), -1))"))
    return out


def cpu_count():
    """CPUs that this container may use (docker run --cpus)."""
    count = len(os.sched_getaffinity(0))
    try:
        if os.path.exists("/sys/fs/cgroup/cpu.max"):
            with open("/sys/fs/cgroup/cpu.max") as handle:
                quota, period = handle.read().split()
        else:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as handle:
                quota = handle.read()
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as handle:
                period = handle.read()
        if int(quota) > 0:
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):  # no limit
        pass
    return count


def find_gpu():
    """(name, architecture) of the first GPU, or None. Asks the driver only."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    count, device = ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) or not count.value:
        return None
    name = ctypes.create_string_buffer(100)
    major, minor = ctypes.c_int(), ctypes.c_int()
    if (cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetName(name, 100, device)
            or cuda.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device)):
        return None
    return name.value.decode(), (major.value, minor.value)


def choose_device(wanted):
    """"gpu" or "cpu". Never starts CUDA 9.0 on a GPU that it does not support."""
    if wanted == "cpu":
        return "cpu"
    gpu = find_gpu()
    if gpu is None:
        reason = "no NVIDIA GPU found"
    elif not OLDEST <= gpu[1] <= NEWEST:
        reason = "{} (architecture {}.{}) is not supported by CUDA 9.0".format(gpu[0], *gpu[1])
    else:
        return "gpu"
    if wanted == "gpu":
        sys.exit("[stavpr] " + reason + ": stopped, use --device cpu")
    print("[stavpr] " + reason + ": using the CPU", flush=True)
    return "cpu"


def link_images(src, pattern, count, dst):
    """Give the images the ImageXXX.jpg names the code expects."""
    os.makedirs(dst)
    for i in range(count):
        path = os.path.join(src, pattern.format(i))
        if not os.path.isfile(path):
            sys.exit("missing image: " + path)
        os.symlink(path, os.path.join(dst, "Image{:03d}.jpg".format(i)))


def read_ground_truth(path):
    """Reference frame of every query frame from the released file."""
    table = {}
    with open(path, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            table[int(row["Live"])] = int(row["Reference"])
    return [table[i] for i in range(len(table))]


def prepare(args, work):
    ref, query, pattern, n_ref, n_query, tolerance = DATASETS[args.dataset]
    for name in FILES:
        shutil.copyfile(os.path.join(SRC, name), os.path.join(work, name))
    for name, old, new, *count in patches(args):
        path = os.path.join(work, name)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        if text.count(old) != (count[0] if count else 1):
            sys.exit("cannot patch {}: {!r}".format(name, old))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text.replace(old, new))
    link_images(os.path.join(DATA, ref), pattern, n_ref, os.path.join(work, "ref"))
    link_images(os.path.join(DATA, query), pattern, n_query, os.path.join(work, "query"))
    if args.dataset == "berlin":
        with open(os.path.join(work, "ground_truth.json"), "w") as handle:
            json.dump(read_ground_truth(os.path.join(DATA, "BerlinA100/GroundTruth.csv")), handle)
    config = ("H_path: {w}/ref/\naC_path: {w}/query/\nH_range: [0, {h}]\naC_range: [0, {q}]\n"
              "tolerance: {t}\nmodelName: {m}\nGRPandRA_flag: {g}\nsingleImg_flag: True\n")
    with open(os.path.join(work, "STAVPRconfig.yaml"), "w") as handle:
        handle.write(config.format(w=work, h=n_ref, q=n_query, t=tolerance, m=args.model, g=args.grp))
    os.symlink(os.path.join(DATA, "models/densenet161_places365.pth.tar"),
               os.path.join(work, "densenet161_places365.pth.tar"))
    # Keras 2.2.4 looks for the weights in ~/.keras/models
    keras = os.path.join(work, ".keras/models")
    os.makedirs(keras)
    vgg = "vgg16_weights_tf_dim_ordering_tf_kernels.h5"
    os.symlink(os.path.join(DATA, "models", vgg), os.path.join(keras, vgg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--model", choices=["densenet", "vgg"], required=True)
    parser.add_argument("--variant", choices=["stavpr", "noalign", "vanilla"], default="stavpr")
    parser.add_argument("--grp", action="store_true", help="GRP and restricted alignment")
    parser.add_argument("--gt", choices=["file", "identity"], default="file",
                        help="Berlin A100 only: GroundTruth.csv, or query i = reference i as in the code")
    parser.add_argument("--lmdtw", choices=["fixed", "released"], default="fixed",
                        help="GPU sequence matching without its race condition, or as released")
    parser.add_argument("--nonumba", action="store_true",
                        help="CPU version of the matching, not compiled; the features need the GPU")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"],
                        default=os.environ.get("STAVPR_DEVICE", "auto"),
                        help="auto: the CPU if CUDA 9.0 does not support the GPU")
    parser.add_argument("--out", default=os.environ.get("STAVPR_OUT"),
                        help="directory for the log and the distance matrix")
    args = parser.parse_args()
    args.device = choose_device(args.device)
    if args.device == "cpu" and (args.nonumba or args.lmdtw == "released"):
        sys.exit("[stavpr] --nonumba and --lmdtw released need a GPU that CUDA 9.0 supports")

    name = "_".join([args.dataset, args.model, args.variant]
                    + ["grp"] * args.grp + ["identity"] * (args.gt == "identity")
                    + ["released"] * (args.lmdtw == "released") + ["nonumba"] * args.nonumba)
    with tempfile.TemporaryDirectory(prefix="stavpr_") as work:
        prepare(args, work)
        env = dict(os.environ, HOME=work, MPLBACKEND="Agg",
                   PYTHONIOENCODING="utf-8")
        if args.device == "cpu":
            threads = str(cpu_count())
            # the GPU build of TensorFlow cannot be imported without the NVIDIA driver
            env.update(PYTHONPATH="/opt/tensorflow-cpu", OMP_NUM_THREADS=threads,
                       OPENBLAS_NUM_THREADS=threads, NUMBA_NUM_THREADS=threads)
        start = time.time()
        proc = subprocess.run([sys.executable, "STAVPRdemo.py"], cwd=work, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        seconds = time.time() - start
        text = proc.stdout.decode("utf-8", "replace")
        if args.out:
            with open(os.path.join(args.out, name + ".log"), "w", encoding="utf-8") as handle:
                handle.write(text)
            if os.path.isfile(os.path.join(work, "test.txt")):
                shutil.copyfile(os.path.join(work, "test.txt"),
                                os.path.join(args.out, name + "_distance.txt"))
    single = re.search(r"F-score of single image matching: ([\d.]+)", text)
    sequence = re.search(r"F-score: ([\d.]+)", text)
    # The F1-score is the last thing STAVPRdemo.py computes. With VGG on the larger
    # datasets, TensorFlow and Numba can crash while the finished process closes the GPU.
    if not single or not sequence:
        print(ascii(text[-3000:]).replace("\\n", "\n"))
        sys.exit("[stavpr] {} FAILED (exit code {})".format(name, proc.returncode))
    print("[stavpr] {} F1_sequence={:.4f} F1_single={:.4f} seconds={:.0f} device={}{}".format(
        name, float(sequence.group(1)), float(single.group(1)), seconds, args.device,
        " (exit code {} after the result)".format(proc.returncode) if proc.returncode else ""),
          flush=True)


if __name__ == "__main__":
    main()
