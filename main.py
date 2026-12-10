"""The main tabbyAPI module. Contains the FastAPI server and endpoints."""

# Set this env var for cuda malloc async before torch is initalized
import os

import argparse
import asyncio
import pathlib
import platform
import signal
from loguru import logger
from typing import Optional

from common import gen_logging, sampling
from common.args import convert_args_to_dict, init_argparser
from common.auth import load_auth_keys
from common.actions import run_subcommand
from common.logger import setup_logger, xlogger
from common.networking import is_port_in_use
from common.optional_dependencies import dependencies
from common.signals import signal_handler
from common.tabby_config import config


async def entrypoint_async():
    from common import model
    from endpoints.server import start_api

    """Async entry function for program startup"""

    host = config.network.host
    port = config.network.port

    # Check if the port is available and attempt to bind a fallback
    if is_port_in_use(port):
        fallback_port = port + 1

        if is_port_in_use(fallback_port):
            logger.error(
                f"Ports {port} and {fallback_port} are in use by different services.\n"
                "Please free up those ports or specify a different one.\n"
                "Exiting."
            )

            return
        else:
            logger.warning(f"Port {port} is currently in use. Switching to {fallback_port}.")

            port = fallback_port

    # If an initial model name is specified, create a container
    # and load the model
    model_name = config.model.model_name
    if model_name:
        model_path = pathlib.Path(config.model.model_dir)
        model_path = model_path / model_name

        # TODO: remove model_dump()
        await model.load_model(
            model_path.resolve(),
            **config.model.model_dump(exclude_none=True),
            draft_model=config.draft_model.model_dump(exclude_none=True),
        )

        # Load loras after loading the model
        if config.lora.loras:
            lora_dir = pathlib.Path(config.lora.lora_dir)
            # TODO: remove model_dump()
            await model.container.load_loras(lora_dir.resolve(), **config.lora.model_dump())

    # If an initial embedding model name is specified, create a separate container
    # and load the model
    embedding_model_name = config.embeddings.embedding_model_name
    if embedding_model_name:
        embedding_model_path = pathlib.Path(config.embeddings.embedding_model_dir)
        embedding_model_path = embedding_model_path / embedding_model_name

        try:
            # TODO: remove model_dump()
            await model.load_embedding_model(embedding_model_path, **config.embeddings.model_dump())
        except (ImportError, ValueError, OSError) as ex:
            # A bad embedding path/dependency must not hang or kill startup;
            # the main model keeps serving and /v1/embeddings answers 503
            # until an embedding model is loaded.
            logger.error(f"Embedding model load failed: {ex}")

    # If an initial rerank model name is specified, create a separate container
    # and load the model (runs concurrently with the main + embedding models)
    rerank_model_name = config.rerank.rerank_model_name
    if rerank_model_name:
        rerank_model_path = pathlib.Path(config.rerank.rerank_model_dir)
        rerank_model_path = rerank_model_path / rerank_model_name

        try:
            await model.load_rerank_model(rerank_model_path, **config.rerank.model_dump())
        except (ImportError, ValueError, OSError) as ex:
            # Same contract as embeddings: a bad rerank path must not hang or
            # kill startup; /rerank answers 503 until a model is loaded.
            logger.error(f"Rerank model load failed: {ex}")

    # If an initial vision mmproj is specified, load the native vision tower
    # (runs concurrently with the main model; image-only). Enables image input
    # on chat completions for keys with allow_vision.
    vision_model_name = config.vision.vision_model_name
    if vision_model_name:
        vision_model_path = pathlib.Path(config.vision.vision_model_dir)
        vision_model_path = vision_model_path / vision_model_name

        try:
            await model.load_vision_model(vision_model_path, **config.vision.model_dump())
            if model.container is not None:
                model.container.use_vision = True
        except (ImportError, ValueError, OSError) as ex:
            # Same contract as embeddings/rerank: a bad vision path must not hang
            # or kill startup; image input stays disabled until a model is loaded.
            logger.error(f"Vision model load failed: {ex}")

    # Initialize auth keys
    await load_auth_keys(config.network.disable_auth)

    gen_logging.broadcast_status()

    # Set sampler parameter overrides if provided
    sampling_override_preset = config.sampling.override_preset
    if sampling_override_preset:
        try:
            await sampling.overrides_from_file(sampling_override_preset)
        except FileNotFoundError as e:
            logger.warning(str(e))

    await start_api(host, port)


def entrypoint(
    args: Optional[argparse.Namespace] = None,
    parser: Optional[argparse.ArgumentParser] = None,
):
    setup_logger()

    # Set up signal aborting
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if platform.system() == "Windows":
        from winloop import install
    else:
        from uvloop import install

    # Set loop event policy
    install()

    # Parse and override config from args
    if args is None:
        parser = init_argparser()
        args = parser.parse_args()

    dict_args = convert_args_to_dict(args, parser)

    # load config
    config.load(dict_args)

    # Optional full console capture (stdout+stderr, including spawned TP workers
    # and native CUDA/NCCL messages). Installed before model load / worker spawn.
    if config.logging.log_file:
        from common.logger import setup_console_tee

        setup_console_tee(config.logging.log_file)

    # optionally enable seqlog logging
    if config.developer.seqlog:
        xlogger.setup(
            seqlog_url=config.developer.seqlog_server_url,
            api_key=config.developer.seqlog_api_key,
        )

    # We need to configure the allocator before importing Torch
    # The exllamav2 fork's MP backend ships rank-local CUDA tensors through
    # worker pipes (torch IPC reduction); cudaMallocAsync does not support
    # shareIpcHandle, so keep the existing allocator for that backend.
    _tp_backend = config.model.tensor_parallel_backend
    _fork_tp = _tp_backend in ("sp", "mp") or (
        _tp_backend == "nccl" and config.model.backend == "exllamav2"
    )
    env_key1 = "PYTORCH_ALLOC_CONF"
    env_key2 = "PYTORCH_CUDA_ALLOC_CONF"
    if _fork_tp:
        # BUG 102: the ReadyArt exllamav2 fork TP path requires the NATIVE caching
        # allocator, and we must force it explicitly (a preset PYTORCH_CUDA_ALLOC_CONF
        # in the environment would otherwise override the choice):
        #  - MP ships rank-local CUDA tensors through worker pipes (torch IPC
        #    reduction); cudaMallocAsync does not support shareIpcHandle.
        #  - SP/MP capture whole-step CUDA graphs. Under cudaMallocAsync, freeing a
        #    pre-capture allocation during capture ("freeAsync() was called on an
        #    uncaptured allocation") corrupts graph replay, producing token-level
        #    garbage (repeated/punctuation/multilingual salad) under sampling. The
        #    native allocator's graph memory pool handles this correctly.
        new_alloc_config = "backend:native"
        prev_alloc_config = os.environ.get(env_key1, os.environ.get(env_key2))
        os.environ[env_key1] = new_alloc_config
        os.environ[env_key2] = new_alloc_config
        import sys

        if "torch" in sys.modules and prev_alloc_config != new_alloc_config:
            xlogger.warning(
                "`torch` was imported before config could be loaded. Unable to force the "
                "native allocator required by the exllamav2 fork TP backend; using existing "
                "env setting: " + (prev_alloc_config or "(Torch default)")
            )
        elif prev_alloc_config and prev_alloc_config != new_alloc_config:
            xlogger.warning(
                "Forcing native CUDA allocator for the exllamav2 fork TP backend "
                "(cudaMallocAsync corrupts fork CUDA-graph replay / breaks MP IPC)."
            )
        else:
            xlogger.info("Configured backend: native (exllamav2 fork TP)")
    elif config.memory.cuda_malloc_async:
        new_alloc_config = "backend:cudaMallocAsync"
        prev_alloc_config = os.environ.get(env_key1, os.environ.get(env_key2))
        os.environ[env_key1] = new_alloc_config
        os.environ[env_key2] = new_alloc_config
        import sys

        if "torch" in sys.modules and prev_alloc_config != new_alloc_config:
            xlogger.warning(
                "`torch` was imported before config could be loaded. Unable to configure "
                "allocator backend, using existing env setting: "
                + (prev_alloc_config or "(Torch default)")
            )
        else:
            xlogger.info("Configured backend: cudaMallocAsync")

    # branch to default paths if required
    if run_subcommand(args):
        return

    # Check inference dependencies and give a descriptive error if they are missing
    # Skip if launching unsafely
    if config.developer.unsafe_launch:
        logger.warning(
            "UNSAFE: Skipping ExllamaV2 version check.\n"
            "If you aren't a developer, please keep this off!"
        )
    elif not dependencies.inference:
        install_message = (
            f"ERROR: Inference dependencies for TabbyAPI are not installed.\n"
            "Please update your environment by running an update script "
            "(update_scripts/"
            f"update_deps.{'bat' if platform.system() == 'Windows' else 'sh'})\n\n"
            "Or you can manually run a requirements update "
            "using the following command:\n\n"
            "For CUDA 12.1:\n"
            "pip install --upgrade .[cu12]\n\n"
            "For CUDA 13.x:\n"
            "pip install --upgrade .[cu13]\n\n"
            "For ROCm:\n"
            "pip install --upgrade .[amd]\n\n"
        )

        raise SystemExit(install_message)

    # Set the process priority
    if config.developer.realtime_process_priority:
        import psutil

        current_process = psutil.Process(os.getpid())
        if platform.system() == "Windows":
            current_process.nice(psutil.REALTIME_PRIORITY_CLASS)
        else:
            current_process.nice(psutil.IOPRIO_CLASS_RT)

        logger.warning(
            "EXPERIMENTAL: Process priority set to Realtime. \n"
            "If you're not running on administrator/sudo, the priority is set to high."
        )

    # Enter into the async event loop
    asyncio.run(entrypoint_async())


if __name__ == "__main__":
    entrypoint()
