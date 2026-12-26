# STA-VPR (RA-L 2021): place recognition with spatio-temporal alignment of CNN features.
#
# The versions are those of the README: Python 3.5, CUDA 9.0, Numba 0.44.1,
# PyTorch 1.1, Keras 2.2.4, TensorFlow 1.10, scikit-learn 0.19.
# A GPU is optional. CUDA 9.0 supports NVIDIA GPUs up to Volta (tested on Pascal). With a newer
# one, or without a GPU, the demo uses the CPU: the same networks and the authors' CPU version of
# the matching (STAVPR_nonumba.py), compiled with Numba.
#
#   docker/fetch_data.sh <data>          # datasets and pretrained backbones, 1.3 GB
#   docker build -t stavpr:demo .
#   docker run --rm --gpus all -v <data>:/data stavpr:demo
#       # Gardens Point (2), UA, Berlin A100 with both backbones against Table IV
#   docker run --rm --gpus all -v <data>:/data stavpr:demo docker/run_demo.sh all
#       # also Nordland and synth-Nord (hours)
# Without a GPU, use the same commands without --gpus all (20 to 30 minutes with 2 CPU cores).
FROM tensorflow/tensorflow:1.10.0-gpu-py3

# Where Numba 0.44 finds the CUDA 9.0 compiler (libNVVM) that the image contains
ENV NUMBAPRO_NVVM=/usr/local/cuda-9.0/nvvm/lib64/libnvvm.so \
    NUMBAPRO_LIBDEVICE=/usr/local/cuda-9.0/nvvm/libdevice

RUN python3 -m pip install --no-cache-dir \
        pillow==6.2.2 numpy==1.14.5 numba==0.44.1 llvmlite==0.29.0 scikit-learn==0.19.2 \
        scipy==1.1.0 Keras==2.2.4 opencv-python-headless==4.1.2.30 PyYAML==5.3.1 tqdm==4.64.1
RUN python3 -m pip install --no-cache-dir \
        https://download.pytorch.org/whl/cu90/torch-1.1.0-cp35-cp35m-linux_x86_64.whl \
        torchvision==0.3.0
# CPU build of TensorFlow, used only when there is no supported GPU: the GPU build cannot be
# imported without the NVIDIA driver
RUN python3 -m pip install --no-cache-dir --no-deps --target /opt/tensorflow-cpu tensorflow==1.10.0

COPY . /opt/sta-vpr
WORKDIR /opt/sta-vpr
RUN useradd --create-home --uid 1000 stavpr
USER stavpr
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg STAVPR_DATA=/data
ENTRYPOINT []
CMD ["docker/run_demo.sh"]
