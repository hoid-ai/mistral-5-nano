# Tag resolved on 2026-12-29; amd64 manifest pinned, never follow the mutable tag.
FROM lmsysorg/sglang:mistral5@sha256:ecabd4554328f24f7651a148ef45482c1d63f16ddf07c21cc2ca6a58d4904a2d
USER root
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
RUN mkdir /opt/pin && curl -fsSL https://codeload.github.com/sgl-project/sglang/tar.gz/18d1810b87b183902d357d70e200fa4756aca8c8 | tar xz --strip-components=1 -C /opt/pin
RUN python3 -m pip install --no-deps flashinfer-python==0.7.8 sglang-kernel==0.4.12 && python3 -m pip install --no-deps flashinfer-cubin==0.7.8 --index-url https://flashinfer.ai/whl
RUN for suffix in '' _sm100a _sm103a; do python3 -m pip install --no-deps "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.8/flashinfer_jit_cache${suffix}-0.7.8+cu134-cp39-abi3-manylinux_2_28_x86_64.whl"; done
RUN mkdir /opt/FlashMLA && curl -fsSL https://codeload.github.com/sgl-project/FlashMLA/tar.gz/11b800c5f007bb8a9db222df26c30a821d097746 | tar xz --strip-components=1 -C /opt/FlashMLA
# Fetch the exact CUTLASS submodule recorded by the pinned FlashMLA tree.
RUN git -C /opt/FlashMLA init -q && git -C /opt/FlashMLA fetch -q --depth 1 https://github.com/sgl-project/FlashMLA.git 11b800c5f007bb8a9db222df26c30a821d097746 && sub=$(git -C /opt/FlashMLA rev-parse FETCH_HEAD:csrc/3rdparty/cutlass) && curl -fsSL "https://codeload.github.com/NVIDIA/cutlass/tar.gz/$sub" | tar xz --strip-components=1 -C /opt/FlashMLA/csrc/3rdparty/cutlass
RUN (cd /opt/FlashMLA && MAX_JOBS=12 NVCC_THREADS=2 FLASH_MLA_BUILD_LEGACY=0 python3 setup.py bdist_wheel) && python3 -m pip install --no-deps --force-reinstall /opt/FlashMLA/dist/sgl_flash_mla-*.whl
WORKDIR /opt/release
COPY . .
RUN bash build.sh
ENTRYPOINT ["bash", "/opt/release/run.sh"]
CMD ["4"]
