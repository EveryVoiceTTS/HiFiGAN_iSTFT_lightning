"""Tests for copy synthesis with HiFiGAN."""

import pytest
import torch
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl import core
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.config import HiFiGANConfig
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.model import HiFiGAN
from everyvoice.tests.stubs import TEST_CONTACT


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
