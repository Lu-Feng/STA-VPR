#!/usr/bin/env bash
# Download the authors' datasets and the pretrained backbones (about 1.3 GB):
#   docker/fetch_data.sh <data>
# The synth-Nord images are made later, inside the container (docker/run_demo.sh all).
set -euo pipefail
dir="${1:?usage: fetch_data.sh <data directory>}"
mkdir -p "$dir/zip" "$dir/models"

get() { # url file sha256
    if ! echo "$3  $2" | sha256sum --check --status 2>/dev/null; then
        curl -fL --retry 5 -C - -o "$2" "$1"
        echo "$3  $2" | sha256sum --check
    fi
}
dropbox="https://www.dropbox.com/s"
get "$dropbox/171k7xq2fgt5n6j/Gardens%20Point.zip?dl=1" "$dir/zip/GardensPoint.zip" 55af7d5745fbaef823981165d947458162df9c6c08ba7b1f554f5d39df5c64dc
get "$dropbox/q79bud2ruc41any/UA.zip?dl=1" "$dir/zip/UA.zip" 9382cf2d47346e44bcc2b170c11d0046b4219a12185ff142986a6cec32c0375e
get "$dropbox/3bdgpv0top3pj0a/BerlinA100.zip?dl=1" "$dir/zip/BerlinA100.zip" f2ea42eb7b03f50a4348631df3719c3e39a8050087ae7105ef3e4dc0a2023b15
get "$dropbox/o7lm0c9bv18q4zx/Nordland3584.zip?dl=1" "$dir/zip/Nordland3584.zip" 91e00a96f253dfb3a5653d3a1d0ba7538e4d99d76b7d094793d38561a11d31ce
get "http://places2.csail.mit.edu/models_places365/densenet161_places365.pth.tar" \
    "$dir/models/densenet161_places365.pth.tar" b311cb0e8bea8ecf34dee58da317c6217894db94721005c54cadcb7f2f2f9598
vgg="vgg16_weights_tf_dim_ordering_tf_kernels.h5"
get "https://storage.googleapis.com/tensorflow/keras-applications/vgg16/$vgg" "$dir/models/$vgg" 8b81f25be4126c5ec088f19901b2b34e9a40e3d46246c9d208a3d727462b4f5c

for name in GardensPoint UA BerlinA100 Nordland3584; do
    mkdir -p "$dir/$name"
    unzip -q -o "$dir/zip/$name.zip" -d "$dir/$name"
done
# one file of the Berlin archive has no dot before its extension
if [ -f "$dir/BerlinA100/Live/image0060png" ]; then
    mv "$dir/BerlinA100/Live/image0060png" "$dir/BerlinA100/Live/image0060.png"
fi
chmod -R a+rX "$dir"
echo "data ready in $dir"
