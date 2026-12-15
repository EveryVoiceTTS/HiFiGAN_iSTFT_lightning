"""Tests for copy synthesis with HiFiGAN."""

import pytest
import torch
import torchaudio
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl import api, core
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.cli import app
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.config import HiFiGANConfig
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.model import HiFiGAN
from everyvoice.tests.stubs import TEST_CONTACT
from typer.testing import CliRunner


@pytest.mark.parametrize(
    "model_config",
    [
        pytest.param({}, id="waveform"),
        pytest.param(
            {
                "istft_layer": True,
                "upsample_rates": [8, 8],
                "upsample_kernel_sizes": [16, 16],
            },
            id="istft",
        ),
    ],
)
def test_synthesize(model_config):
    vocoder = HiFiGAN(HiFiGANConfig(contact=TEST_CONTACT, model=model_config))
    vocoder.generator.eval()
    vocoder.generator.remove_weight_norm()
    n_mels = vocoder.config.preprocessing.audio.n_mels
    spec = torch.rand(n_mels, 10)

    wav, sample_rate = core.synthesize(spec, vocoder)
    assert wav.shape[0] == 1 and wav.ndim == 2
    assert sample_rate == vocoder.config.preprocessing.audio.output_sampling_rate

    wav_t, _ = core.synthesize(spec.transpose(0, 1), vocoder, time_oriented=True)
    assert torch.equal(wav, wav_t)


@pytest.fixture(scope="module")
def vocoder(stubbed_vocoder):
    """The stubbed vocoder, an iSTFT one, loaded for synthesis."""
    _stub, vocoder_path = stubbed_vocoder
    return api.load_model(vocoder_path, accelerator="cpu")


@pytest.mark.parametrize("time_oriented", [False, True])
def test_synthesize_wrong_n_mels(vocoder, time_oriented):
    spec = torch.rand(vocoder.config.preprocessing.audio.n_mels + 1, 10)
    with pytest.raises(ValueError, match="where K =="):
        api.synthesize(vocoder, spec, time_oriented=time_oriented)


@pytest.mark.parametrize("time_oriented, fix", [(False, "pass"), (True, "drop")])
def test_synthesize_time_oriented_mismatch(vocoder, time_oriented, fix):
    """The spectrogram is the other way around from what time_oriented says."""
    n_mels = vocoder.config.preprocessing.audio.n_mels
    spec = torch.rand(n_mels, 10) if time_oriented else torch.rand(10, n_mels)
    with pytest.raises(ValueError) as e:
        api.synthesize(vocoder, spec, time_oriented=time_oriented)
    assert f"has shape {tuple(spec.shape)}" in str(e.value)  # as passed in
    assert f"{fix} '--time-oriented'" in str(e.value)


def test_synthesize_not_2d(vocoder):
    spec = torch.rand(1, vocoder.config.preprocessing.audio.n_mels, 10)
    with pytest.raises(ValueError, match=r"has shape \(1, "):
        api.synthesize(vocoder, spec)


def test_synthesize_file(vocoder, tmp_path):
    spec = torch.rand(vocoder.config.preprocessing.audio.n_mels, 10)
    input_path = tmp_path / "spec.pt"
    torch.save(spec, input_path)
    expected_wav, sample_rate = api.synthesize(vocoder, spec)

    default_path = api.synthesize_file(vocoder, str(input_path))
    assert default_path == tmp_path / "spec.pt.wav"
    output_path = tmp_path / "out.wav"
    assert api.synthesize_file(vocoder, input_path, output_path) == output_path

    for path in default_path, output_path:
        wav, file_sample_rate = torchaudio.load(path)
        assert file_sample_rate == sample_rate
        assert wav.shape == expected_wav.shape


@pytest.mark.parametrize("time_oriented", [False, True])
def test_synthesize_cli(stubbed_vocoder, tmp_path, time_oriented):
    _stub, vocoder_path = stubbed_vocoder
    spec = torch.rand(_stub.config.preprocessing.audio.n_mels, 10)
    input_path = tmp_path / "spec.pt"
    torch.save(spec.transpose(0, 1) if time_oriented else spec, input_path)
    args = ["synthesize", "-i", str(input_path), "-m", str(vocoder_path)]
    if time_oriented:
        args.append("--time-oriented")

    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "spec.pt.wav").exists()
