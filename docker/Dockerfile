# Runtime image for Muse Glimmer 1.5 (llama-server). Build context = llama.cpp/build/bin (see scripts/build_image.sh).
# BASE_IMAGE needs the CUDA 13.0 runtime libraries (cudart, cublas) the binaries were linked against,
# plus ffmpeg/ffprobe on PATH for video input.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY . /opt/llama/
ENV LD_LIBRARY_PATH=/opt/llama:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
ENTRYPOINT ["/opt/llama/llama-server"]
