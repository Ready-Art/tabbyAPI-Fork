# License & Credits

## License

All code in this repository is licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See [`LICENSE`](../LICENSE) for the full text. The AGPL's network clause applies: if you run a modified version as a public service, you must offer your users the corresponding source.

## Upstream TabbyAPI

This fork builds on [TabbyAPI](https://github.com/theroyallab/tabbyAPI), the official API backend server for ExLlamaV2 and V3. TabbyAPI would not exist without its creators and developers:

- [kingbri](https://github.com/bdashore3)
- [Splice86](https://github.com/Splice86)
- [turboderp](https://github.com/turboderp)

The upstream README's acknowledgements carry forward here — TabbyAPI would not exist without the work of these contributors and the FOSS projects below.

## Third-party projects

- [ExLlamaV2](https://github.com/turboderp-org/exllamav2) — the inference backend this fork extends.
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) — the second supported backend.
- [Aphrodite Engine](https://github.com/PygmalionAI/Aphrodite-engine)
- [infinity-emb](https://github.com/michaelfeil/infinity) — the embeddings backend for non-native models.
- [FastAPI](https://github.com/fastapi/fastapi) — the web framework.
- [Text Generation WebUI](https://github.com/oobabooga/text-generation-webui)
- [SillyTavern](https://github.com/SillyTavern/SillyTavern)

## The ReadyArt fork

The `ReadyArt` branch of [Ready-Art/tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork) integrates the [ReadyArt ExLlamaV2 fork](https://github.com/Ready-Art/exllamav2-Fork): multiprocess tensor parallelism, MTP/DFlash/EAGLE speculative decoding, EXL2.5, quantized KV, the multi-tier prompt cache, the priority scheduler, reasoning/tool parsing, the web surface and the service proxies. Fork-side kernel and driver documentation lives in the [exllamav2-Fork docs](https://github.com/Ready-Art/exllamav2-Fork/tree/ReadyArt/docs). The `/chat` frontend source lives in [Ready-Art/Chat-Frontend](https://github.com/Ready-Art/Chat-Frontend).

Issues and pull requests are welcome on either repo, against the `ReadyArt` branch.

## Related

[README](../README.md) · [Contributing (AGENTS.md)](../AGENTS.md) · [Installation](installation.md)
