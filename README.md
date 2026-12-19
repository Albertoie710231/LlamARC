# LlamARC

**An unofficial fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with SYCL changes for Intel Arc GPUs.**
It is not affiliated with ggml-org. Everything below the line is the upstream README, unchanged.

The changes are three commits on top of upstream `26c4f74c7`, aimed at running large models that do not fit in VRAM
(partial offload) on a 12 GB Arc B580. They are generic: no model is hard-coded.

| Commit | What it does |
|---|---|
| `sycl: packed DP4A, 8-code FP4 decode, NVFP4 mat-vec up to 16 columns` | int8 dot products as the SPIR-V `SDotKHR` builtin instead of byte-wise C++ (`GGML_SYCL_SPV_DOT`, on by default); FP4 (NVFP4/MXFP4) decoded 8 codes per word; NVFP4 mat-vec kernel taken up to 16 columns, so speculative-decoding checks stay on it |
| `sycl: let BF16/F16 accumulation requests use the f16 GEMM route` | llama-graph tags NVFP4 mat-muls "accumulate in BF16 or better"; the SYCL f16 GEMM route (f32 accumulation) only took untagged ones, so NVFP4 prompt GEMMs fell back to dequantize-to-f32 + f32 GEMM |
| `llama: --kv-full-attn-gpu keeps full-attention KV + attention on the GPU` | new flag: the KV cache and attention of full-attention (non-sliding-window) layers stay on the GPU even when the layer's weights run on the CPU |

### Measured: Muse-Glimmer-1.5-30B NVFP4 on one Arc B580 (12 GB) + Ryzen 9 9950X3D

Model: [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`Muse-Glimmer-1.5-30B-NVFP4.gguf`
with the `dflash` NVFP4 drafter). A dense 30B model, so most layers run on the CPU.

| | upstream | LlamARC |
|---|---|---|
| Prompt, 2048 tokens (`-ub 2048`, llama-bench, 14 GPU layers) | 214.6 tok/s | 640 tok/s |
| Prompt, 512 tokens (`-ub 512`, llama-bench, 14 GPU layers) | 146.6 tok/s | 307 tok/s |
| Decode, short context, no drafter (llama-bench, 25 GPU layers) | 6.96 tok/s | 7.24 tok/s |
| Decode, short context, with the DFlash2 drafter (llama-server, 14 GPU layers) | not measured; 8+ token drafts crash (fp32 temp of the drafter's 202k-vocab head) | ~14 tok/s (5.7 without the drafter) |
| Decode at 128k depth, no drafter (12 GPU layers) | 2.3 tok/s | 5.0 tok/s |

Perplexity (wikitext) is unchanged within noise: 8.2574 = 8.2574 for the GEMM change; 6.9114 vs 6.9173 (+0.09%,
inside +/-0.28) for `--kv-full-attn-gpu`, whose attention now runs in the SYCL kernel instead of the CPU one.
`test-backend-ops` MUL_MAT (2802) and MUL_MAT_ID (1667) pass on the B580.

Settings that keep at least 2 GB of VRAM free with the drafter loaded
(`-fa on -b 2048 -ub 2048 -np 1 --kv-full-attn-gpu -md <dflash drafter> -ngld 99 --spec-type draft-dflash2`):

| Context | `-ngl` | Prompt | Decode at that depth | Decode, short context |
|---|---|---|---|---|
| 32k (`-c 32768`) | 10 | 546 tok/s | 10.5 tok/s | 13.3-14.6 tok/s |
| 64k (`-c 65536`) | 8 | 519 tok/s | 9.9 tok/s | 12.8-13.0 tok/s |
| 128k (`-c 131072`) | 4 | 472 tok/s | 8.7 tok/s | 11.9-12.1 tok/s |
| 128k, 8-bit KV (`-c 131072 -ctk q8_0 -ctv q8_0`) | 8 | 482.5 tok/s | 9.55 tok/s | 11.3-14.0 tok/s |

The 8-bit KV cache (upstream `-ctk q8_0 -ctv q8_0`, no code change here) halves the full-attention caches, which frees
room for 4 more GPU layers at 128k. Perplexity (wikitext, `-c 4096`, 2 chunks): 6.9173 with f16, 6.9189 with q8_0
(+0.02%, inside +/-0.28); the 128k answer was the same text. The 32k and 64k rows above use the f16 cache and were not
re-measured with it. Decode-at-depth numbers are single runs; drafter acceptance varies between runs.

Build (oneAPI): `cmake -B build -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL=ON
-DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_DEVICE_ARCH=bmg-g21 -DGGML_SYCL_F16=ON && cmake --build build`

The 8-code FP4 decode and the packed DP4A follow ideas from [ArcAngel](https://github.com/itstxl/arcangel), an inference
engine for Intel Arc, which documents both in its PERF.md.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
