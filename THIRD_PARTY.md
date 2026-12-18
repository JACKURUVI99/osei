# Third-party software and data

OSEI's own code is under the Apache License 2.0 (see [LICENSE](LICENSE)).
It uses the software below. None of it is copied into this repository. Each part keeps its own license.

| What | Used for | License |
|---|---|---|
| [libtorch](https://pytorch.org) (from PyTorch 2.6) | GPU and CPU maths | BSD-3-Clause |
| [OpenSSL](https://www.openssl.org) 3.5 or newer | ML-DSA, Ed25519, SHA-384, Keccak, secp256k1 | Apache-2.0 |
| [nlohmann/json](https://github.com/nlohmann/json) | JSON | MIT |

If you ship a built `osei` program together with libtorch, include libtorch's license and notice files. They come with PyTorch, in its `torch-*.dist-info` folder.

## Data

`osei init` downloads a small text sample to train on: the validation part of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), under the [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) license.
The sample is fetched from its source when you run the command. It is not part of this repository.
Use `--text FILE` to train on your own text instead.
