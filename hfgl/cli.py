import sys
from pathlib import Path
from typing import Annotated

import typer
from everyvoice import logger
from everyvoice.base_cli import command, default_typer_args, make_enum
from everyvoice.base_cli.interfaces import (
    preprocess_base_command_interface,
    train_base_command_interface,
    typer_file_argument,
    typer_file_option,
)
from everyvoice.utils import spinner
from merge_args import merge_args

from . import core

app = typer.Typer(
    **default_typer_args,
    help="A PyTorch Lightning implementation of the HiFiGAN and iSTFT-Net vocoders, i.e., spec-to-wav models.",
)


@command(app)
@merge_args(preprocess_base_command_interface)
def preprocess(
    steps: Annotated[  # type: ignore[valid-type]
        list[make_enum(core.PREPROCESS_CATEGORIES)],  # type: ignore[valid-type]
        typer.Option(
            "-s",
            "--steps",
            help="Which steps of the preprocessor to use. If none are provided, all steps will be performed.",
        ),
    ] = core.PREPROCESS_CATEGORIES,
    **kwargs,
):
    """Preprocess data for spec-to-wav (HiFiGAN) training

    **hfgl preprocess config/everyvoice-spec-to-wav.yaml**
    """

    try:
        config = core.load_config(
            config_file=kwargs.pop("config_file"), config_args=kwargs.pop("config_args")
        )
        core.preprocess(config=config, steps=[step.name for step in steps], **kwargs)
    except typer.BadParameter as e:
        raise e
    except Exception as e:
        logger.error(f"{e.__class__.__name__}: {e}")
        if kwargs.get("debug", False):
            raise e
        else:
            logger.info("Rerun with --debug to see the full stack trace.")
            sys.exit(1)


@command(app)
@merge_args(train_base_command_interface)
def train(**kwargs):
    """Train your spec-to-wav (HiFiGAN) model

    For example:

    **hfgl train config/everyvoice-spec-to-wav.yaml**"""

    debug = kwargs.pop("debug")
    try:
        config = core.load_config(
            config_file=kwargs.pop("config_file"),
            config_args=kwargs.pop("config_args"),
        )
        core.train(config=config, **kwargs)
    except typer.BadParameter as e:
        raise e
    except Exception as e:
        logger.error(f"{e.__class__.__name__}: {e}")
        if debug:
            raise e
        else:
            logger.info("Rerun with --debug to see the full stack trace.")
            sys.exit(1)


@command(app)
def export(
    model_path: Annotated[
        Path,
        typer_file_argument(help="The path to a trained EveryVoice spec-to-wav model"),
    ],
    output_path: Annotated[
        Path,
        typer_file_option(
            "--output",
            "-o",
            help="The path to a trained EveryVoice spec-to-wav model",
            exists=False,
        ),
    ] = Path("exported.ckpt"),
):
    """Export and optimize a spec-to-wav model checkpoint for inference

    # Important!

    This will reduce the size of your checkpoint but it means that the exported checkpoint cannot be resumed for training, it can only be used for inference/synthesis.

    For example:

    **hfgl export <path_to_ckpt> <output_path>**
    """
    import os

    with spinner():
        import torch

        from .model import HiFiGAN
        from .utils import sizeof_fmt

    orig_size = sizeof_fmt(os.path.getsize(model_path))
    vocoder_ckpt = torch.load(
        model_path, map_location=torch.device("cpu"), weights_only=True
    )
    HiFiGAN.convert_ckpt_to_generator(vocoder_ckpt)
    torch.save(vocoder_ckpt, output_path)
    new_size = sizeof_fmt(os.path.getsize(output_path))
    logger.info(
        f"Checkpoint saved at '{output_path}'. Reduced size from {orig_size} to {new_size}. This checkpoint will only be usable for inference/synthesis, and not for training."
    )


@command(app)
def synthesize(
    data_path: Annotated[
        Path,
        typer_file_option(
            "--input",
            "-i",
            help="The path to a torch file containing Mel band-oriented spectral features [K (Mel bands), T (frames)]",
        ),
    ],
    generator_path: Annotated[
        Path,
        typer_file_option(
            "--vocoder",
            "--model",
            "-V",
            "-m",
            help="The path to a trained EveryVoice spec-to-wav model (i.e., a vocoder)",
        ),
    ],
    time_oriented: Annotated[
        bool,
        typer.Option(
            help="By default, EveryVoice assumes your spectrograms are of the shape [K (Mel bands), T (frames)]. If instead your spectrograms are of shape [T (frames), K (Mel bands)] then please add this flag to transpose the dimensions.",
        ),
    ] = False,
):
    """Given some Mel spectrograms and a trained model, generate some audio. i.e. perform *copy synthesis*"""
    import sys

    with spinner():
        import torch
        from pydantic import ValidationError

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        with spinner():
            vocoder = core.load_model(generator_path, device)
    except (TypeError, ValidationError) as e:
        logger.error(f"Unable to load {generator_path}: {e}")
        sys.exit(1)
    core.synthesize_file(data_path, vocoder, time_oriented=time_oriented)


if __name__ == "__main__":
    app()
