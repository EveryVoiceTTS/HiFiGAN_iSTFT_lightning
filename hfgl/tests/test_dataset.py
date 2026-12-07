"""Tests for the HiFiGAN datasets."""

from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.config import (
    HiFiGANConfig,
    HiFiGANTrainingConfig,
    PreprocessingConfig,
)
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.dataset import (
    HiFiGANDataModule,
    SpecDataset,
)
from everyvoice.tests.preprocessed_audio_fixture import PreprocessedAudioFixture
from everyvoice.tests.stubs import TEST_CONTACT
from pytest import fixture


@fixture
def config() -> HiFiGANConfig:
    return HiFiGANConfig(
        contact=TEST_CONTACT,
        training=HiFiGANTrainingConfig(
            training_filelist=PreprocessedAudioFixture.lj_preprocessed
            / "preprocessed_filelist.psv",
            validation_filelist=PreprocessedAudioFixture.lj_preprocessed
            / "validation_preprocessed_filelist.psv",
        ),
        preprocessing=PreprocessingConfig(
            save_dir=PreprocessedAudioFixture.lj_preprocessed,
        ),
    )


class TestDataset(PreprocessedAudioFixture):
    def test_spec_dataset(self, config):
        dataset = SpecDataset(
            config.training.filelist_loader(config.training.training_filelist),
            config,
            use_segments=True,
        )
        for sample in dataset:
            spec, audio, basename, spec_from_audio = sample
            assert isinstance(basename, str)
            assert spec.size() == spec_from_audio.size()
            assert spec.size(0) == config.preprocessing.audio.n_mels
            assert spec.size(1) == config.preprocessing.audio.vocoder_segment_size / (
                config.preprocessing.audio.fft_hop_size
                * (
                    config.preprocessing.audio.output_sampling_rate
                    // config.preprocessing.audio.input_sampling_rate
                )
            )

    def test_hifi_data_loader(self, config):
        hfgdm = HiFiGANDataModule(config)
        hfgdm.load_dataset()
        assert len(hfgdm.train_dataset) == 5
