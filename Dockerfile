FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0+PTX"

WORKDIR /tmp/duort-src
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE ./
COPY csrc ./csrc
COPY duort ./duort

RUN pip install --upgrade pip "setuptools>=77" wheel && \
    pip install --no-build-isolation ".[all]" && \
    rm -rf /tmp/duort-src
WORKDIR /workspace

EXPOSE 8000
ENTRYPOINT ["duort"]
CMD ["serve", "--help"]
