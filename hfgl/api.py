import multiprocessing as mp
from pathlib import Path
from typing import TYPE_CHECKING

from . import core
from .config import HiFiGANConfig

if TYPE_CHECKING:
    import torch

    from .model import HiFiGAN, HiFiGANGenerator

__all__ = [
    "load_config",
    "preprocess",
    "train",
    "load_model",
    "load_spec",
    "synthesize",
    "synthesize_file",
]


def load_config(
    config_file: Path | str,
) -> HiFiGANConfig:
    """Load a HiFiGAN configuration from config_file.

    Your hfgl config file is called "config/everyvoice-spec-to-wav.yaml" if it
    was created using the "everyvoice new-project" wizard.

    If you need to override any values, change them in the returned config object.

    Args:
        config_file (Path|str): HiFiGAN configuration filename
    """
    return core.load_config(config_file=Path(config_file))


def preprocess(
    config: HiFiGANConfig,
    steps: list[str] = core.PREPROCESS_CATEGORIES,
    cpus: int = min(4, mp.cpu_count()),
    overwrite: bool = False,
    debug: bool = False,
) -> None:
    """Preprocess data for spec-to-wav (HiFiGAN) training.

    The datasets to process are described in config.

    Redundant if you already ran fs2.preprocess() in the same project.

    Args:
        config (HiFiGANConfig): your HiFiGAN configuration
        steps (list[str]): steps to process, one or more of "audio", "spec"
        cpus (int): how many CPUs to use for preprocessing
        overwrite (bool): if false, existing files will be kept and only new files will be generated;
                   if true, redo all preprocessing, even if files already exist
        debug (bool): enable debugging
    """
    core.preprocess(
        config=config,
        steps=steps,
        cpus=cpus,
        overwrite=overwrite,
        debug=debug,
    )


def train(
    config: HiFiGANConfig,
    accelerator: str = "auto",
    devices: str | int = "auto",
    nodes: int = 1,
    strategy: str = "auto",
    auto_resume: bool = False,
):
    """Train your Spec-to-Wav (HiFiGAN) model

    Args:
        config (HiFiGANConfig): your HiFiGAN configuration
        accelerator (str): PyTorch Lightning Accelerator to use: https://pytorch-lightning.readthedocs.io/en/stable/extensions/accelerator.html
        devices ("auto" | str | int): the number of GPUs to use on each node as a str or int; use "auto" to let PyTorch Lightning decide
        nodes (int): the number of nodes to use
        strategy (str): the strategy for data parallelization: https://pytorch-lightning.readthedocs.io/en/stable/accelerators/gpu_intermediate.html"
        auto_resume (bool): Continue this experiment from its last checkpoint if it has one; otherwise start a new run. Enabled automatically when Slurm requeues the job.
    """
    core.train(
        config=config,
        accelerator=accelerator,
        devices=str(devices),
        nodes=nodes,
        strategy=strategy,
        auto_resume=auto_resume,
    )


def load_model(
    model_path: Path | str,
    accelerator: str = "auto",
) -> "HiFiGAN | HiFiGANGenerator":
    """Load a HiFiGAN vocoder from a checkpoint, ready for synthesis.

    Its configuration is available as model.config, and the training step the
    checkpoint was saved at as model.global_step_at_load.

    Args:
        model_path (Path|str): the vocoder checkpoint, e.g. the "last.ckpt" saved by
            train(), or a pretrained universal vocoder
        accelerator (str): determines the device the model is loaded on, one of
            "auto", "cpu", "gpu" or "mps"; see train()
    """
    from everyvoice.utils.heavy import get_device_from_accelerator

    return core.load_model(
        Path(model_path), device=get_device_from_accelerator(accelerator)
    )


def load_spec(
    spec_path: Path | str, device: "torch.device | str" = "cpu"
) -> "torch.Tensor":
    """Load a Mel spectrogram from disk.

    use device=vocoder.device if you're going pass this spec to synthesize()"""
    return core.load_spec(Path(spec_path), device)


def synthesize(
    vocoder: "HiFiGAN | HiFiGANGenerator",
    spec: "torch.Tensor",
    time_oriented: bool = False,
) -> "tuple[torch.Tensor, int]":
    """Generate the waveform of one Mel spectrogram, i.e., perform copy synthesis.

    To vocode the output of a text-to-spec model, use
    everyvoice.api.fs2.spec_to_wav() instead, which works on batches.

    Args:
        vocoder (HiFiGAN | HiFiGANGenerator): the vocoder, see load_model()
        spec (Tensor): the Mel spectrogram, [K (Mel bands), T (frames)]
        time_oriented (bool): set if spec is time-oriented ([T, K]) instead band oriented ([K, T])

    Returns:
        (wav, sample_rate), where
            wav (torch.Tensor): [1, samples], on the CPU, ready for
        torchaudio.save()
            sample_rate (int): number of samples per seconds of audio
    """
    return core.synthesize(spec, vocoder, time_oriented=time_oriented)


def synthesize_file(
    vocoder: "HiFiGAN | HiFiGANGenerator",
    input_path: Path | str,
    output_path: Path | str | None = None,
    time_oriented: bool = False,
) -> Path:
    """Generate a wav file from a torch file containing one Mel spectrogram.

    Args:
        vocoder (HiFiGAN | HiFiGANGenerator): the vocoder, see load_model()
        input_path (Path|str): a file saved with torch.save(), containing a Mel
            spectrogram as in synthesize()
        output_path (Path|str|None): the wav file to write; by default, input_path
            with ".wav" appended
        time_oriented (bool): set if the spectrogram is time-oriented ([T (frames),
            K (Mel bands)]) instead of band oriented ([K, T])

    Returns:
        the path of the wav file written
    """
    return core.synthesize_file(
        Path(input_path),
        vocoder,
        time_oriented=time_oriented,
        output_path=None if output_path is None else Path(output_path),
    )
