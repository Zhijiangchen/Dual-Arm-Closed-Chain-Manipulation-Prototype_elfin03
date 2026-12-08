#!/usr/bin/env bash
set -euo pipefail
archive=/mnt/box6d/envs/foundationpose_env.tar.gz
environment=/opt/foundationpose_env
test -f "$archive" || { echo "Missing FoundationPose archive: $archive" >&2; exit 1; }
test -f /mnt/box6d/FoundationPose/live_pose_server.py || { echo 'Missing live_pose_server.py' >&2; exit 1; }
test -f /mnt/box6d/datasets/box_d415/models/box3_m.obj || { echo 'Missing box3_m.obj' >&2; exit 1; }
test -f /mnt/box6d/FoundationPose/weights/2024-01-11-20-02-45/model_best.pth || { echo 'Missing score weights' >&2; exit 1; }
test -f /mnt/box6d/FoundationPose/weights/2023-10-28-18-33-37/model_best.pth || { echo 'Missing refine weights' >&2; exit 1; }
test -f /mnt/box6d/nvdiffrast-main/setup.py || { echo 'Missing nvdiffrast source' >&2; exit 1; }
mkdir -p "$environment"
export PATH="$environment/bin:$PATH"
export LD_LIBRARY_PATH="$environment/lib:${LD_LIBRARY_PATH:-}"
if [[ ! -f "$environment/.unpacked" ]]; then
  tar -xzf "$archive" -C "$environment"
  "$environment/bin/python" "$environment/bin/conda-unpack"
  touch "$environment/.unpacked"
fi
"$environment/bin/python" -c 'import torch,pytorch3d,open3d,cv2; assert torch.cuda.is_available(), "CUDA GPU unavailable"; print("FoundationPose CUDA:",torch.version.cuda,torch.cuda.get_device_name(0),flush=True)'
arch=$("$environment/bin/python" -c 'import torch; major,minor=torch.cuda.get_device_capability(0); print("{}.{}".format(major,minor))')
marker="$environment/.nvdiffrast-sm${arch/.}-cuda$("$environment/bin/python" -c 'import torch; print(torch.version.cuda)')"
if [[ ! -f "$marker" ]]; then
  echo "Building local nvdiffrast for GPU compute capability $arch"
  source_dir="$environment/local-nvdiffrast-src"
  mkdir -p "$source_dir"
  cp -a /mnt/box6d/nvdiffrast-main/csrc /mnt/box6d/nvdiffrast-main/nvdiffrast \
    /mnt/box6d/nvdiffrast-main/setup.py /mnt/box6d/nvdiffrast-main/pyproject.toml \
    /mnt/box6d/nvdiffrast-main/README.md "$source_dir/"
  export CUDA_HOME=/usr/local/cuda
  export TORCH_CUDA_ARCH_LIST="$arch"
  export MAX_JOBS=2
  "$environment/bin/python" -m pip install --no-index --no-deps --no-build-isolation \
    --force-reinstall "$source_dir"
fi
"$environment/bin/python" -c 'import nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print("nvdiffrast GPU rasterizer ready",flush=True)'
touch "$marker"
"$environment/bin/python" /limit_foundationpose_batch.py
if [[ "${1:-}" == '--check' ]]; then
  echo 'FoundationPose local environment ready'
  exit 0
fi
cd /mnt/box6d/FoundationPose
exec "$environment/bin/python" -u live_pose_server.py
