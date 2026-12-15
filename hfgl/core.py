from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .config import HiFiGANConfig
    from .model import HiFiGAN, HiFiGANGenerator


def load_config(
    config_file: Path,
    config_args: list[str] = [],
) -> "HiFiGANConfig":
    """Load HiFiGAN configuration from config_file, possibly overriding some parameters"""
    from everyvoice.utils import spinner

    with spinner():
        from everyvoice.base_cli.helpers import load_config_base_command

        from .config import HiFiGANConfig

    config = load_config_base_command(
        model_config=HiFiGANConfig,
        config_file=config_file,
        config_args=config_args,
    )
    assert isinstance(config, HiFiGANConfig)
    return config


def load_model(
    model_path: Path, device: "torch.device"
) -> "HiFiGAN | HiFiGANGenerator":
    """Load a HiFiGAN vocoder checkpoint on device, ready for synthesis.

    Returns a HiFiGANGenerator if the checkpoint only has the generator, or a full
    HiFiGAN (generator and discriminators) otherwise. Either way, the generator
    is in eval mode, without weight norm, and its config is model.config.
    model.global_step_at_load is the training step the checkpoint was saved at.
    """
    from everyvoice.base_cli.checkpoint import load_checkpoint

    from .utils import load_hifigan_from_checkpoint

    checkpoint = load_checkpoint(model_path, minimal=False, device=device)
    return load_hifigan_from_checkpoint(checkpoint, device)


PREPROCESS_CATEGORIES = ["audio", "spec"]


def preprocess(
    config: "HiFiGANConfig",
    steps: list[str],
    cpus: int,
    overwrite: bool,
    debug: bool,
):
    """Preprocess audio and text data for HiFiGAN training."""
    from everyvoice.base_cli.helpers import preprocess_base_command

    for step in steps:
        if step not in PREPROCESS_CATEGORIES:
            raise ValueError(f"Unknown step '{step}'")

    preprocessor, _ = preprocess_base_command(
        config=config, steps=steps, cpus=cpus, overwrite=overwrite, debug=debug
    )


def train(
    config: "HiFiGANConfig",
    accelerator: str,
    devices: str,
    nodes: int,
    strategy: str,
    auto_resume: bool = False,
):
    """Train a HiFiGAN model"""
    from everyvoice.utils import spinner

    with spinner():
        from everyvoice.base_cli.helpers import train_base_command

        from .dataset import HiFiGANDataModule
        from .model import HiFiGAN

    train_base_command(
        config=config,
        model=HiFiGAN,
        data_module=HiFiGANDataModule,
        monitor="validation/mel_spec_error",
        # We can't do this automatically with Lightning, so we do it manually in model.py
        gradient_clip_val=None,
        accelerator=accelerator,
        devices=devices,
        nodes=nodes,
        strategy=strategy,
        auto_resume=auto_resume,
    )


def load_spec(
    spec_path: Path,
    device: "torch.device | str",
) -> "torch.Tensor":
    import torch

    return torch.load(spec_path, map_location=device, weights_only=False)


def synthesize(
    spec: "torch.Tensor",
    vocoder: "HiFiGAN | HiFiGANGenerator",
    time_oriented: bool = False,
) -> tuple["torch.Tensor", int]:
    """Generate the waveform of one Mel spectrogram with vocoder, i.e., copy synthesis.

    spec is [K (Mel bands), T (frames)], or [T, K] if time_oriented.
    Returns (wav, sample_rate), where:
        wav is [1, samples], on the CPU.
        sample_rate (int): number of samples per seconds of audio, i.e., the rate in Hz
    """
    from .utils import synthesize_data

    spec_shape = tuple(spec.shape)  # as passed in, before any transpose
    expected_shape = (
        "[T (frames), K (Mel bands)]"
        if time_oriented
        else "[K (Mel bands), T (frames)]"
    )
    config_n_mels = vocoder.config.preprocessing.audio.n_mels
    if spec.ndim != 2 or config_n_mels not in spec_shape:
        raise ValueError(
            f"Your model expects a Mel spectrogram of shape {expected_shape} where K == {config_n_mels}, "
            f"but your spectrogram has shape {spec_shape}."
        )
    if time_oriented:
        spec = spec.transpose(0, 1)
    if spec.size(0) != config_n_mels:
        drop_or_pass = "drop" if time_oriented else "pass"
        expected_orientation = "time" if time_oriented else "band"
        other_orientation = "band" if time_oriented else "time"
        raise ValueError(
            f"Your model expects a {expected_orientation}-oriented Mel spectrogram of shape {expected_shape} where K == {config_n_mels}, "
            f"but your spectrogram has shape {spec_shape}. If it is {other_orientation} oriented, "
            f"{drop_or_pass} '--time-oriented' (CLI) or time_oriented=True (API)."
        )
    # Batch of one: the iSTFT generator requires a batch dimension
    wavs, sample_rate = synthesize_data(spec.unsqueeze(0).to(vocoder.device), vocoder)
    return wavs[0], sample_rate


def synthesize_file(
    input_path: Path,
    vocoder: "HiFiGAN | HiFiGANGenerator",
    time_oriented: bool = False,
    output_path: Path | None = None,
) -> Path:
    """Generate a wav file from a torch file containing one Mel spectrogram.

    See synthesize(). Writes to output_path, by default input_path with ".wav"
    appended, and returns it.
    """
    import torchaudio
    from everyvoice import logger

    # TODO figure out if we can convert our prepared data format to use weights only
    spec = load_spec(input_path, vocoder.device)
    wav, sr = synthesize(spec, vocoder, time_oriented=time_oriented)
    if output_path is None:
        output_path = Path(f"{input_path}.wav")
    logger.info(f"Writing file {output_path}")
    torchaudio.save(
        output_path, wav, sr, format="wav", encoding="PCM_S", bits_per_sample=16
    )
    return output_path
