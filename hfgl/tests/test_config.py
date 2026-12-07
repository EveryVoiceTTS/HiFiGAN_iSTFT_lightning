"""Tests for the HiFiGAN configuration."""

import pytest
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.config import (
    HiFiGANConfig,
    HiFiGANModelConfig,
    HiFiGANTrainingConfig,
)
from everyvoice.tests.stubs import TEST_CONTACT, capture_logs, flatten_log
from everyvoice.utils import update_config_from_cli_args
from pydantic import ValidationError


class TestHiFiGANModelConfig:
    def test_invalide_resblock(self):
        """
        Validate that we get a nice error message when the user provides a
        resblock that is not part of the enum's values.
        """
        from pydantic_core._pydantic_core import ValidationError

        with pytest.raises(
            ValidationError,
            match=r"Input should be '1' or '2' \[type=enum, input_value='BAD', input_type=str\]",
        ):
            HiFiGANModelConfig(resblock="BAD")


class TestHiFiGANTrainingConfig:
    def test_invalid_gan_type(self):
        """
        Validate that we get a nice error message when the user provides a
        gan_type that is not part of the enum's values.
        """
        from pydantic_core._pydantic_core import ValidationError

        with pytest.raises(
            ValidationError,
            match=r"Input should be 'original' or 'wgan' \[type=enum, input_value='BAD', input_type=str\]",
        ):
            HiFiGANTrainingConfig(gan_type="BAD")

    def test_finetune_true_is_vocoder_matching(self):
        """The deprecated finetune: true is converted, with a warning."""
        with capture_logs() as logs:
            config = HiFiGANTrainingConfig(finetune=True)
        assert config.finetune_mode == "vocoder-matching"
        assert "finetune_mode: vocoder-matching" in flatten_log("".join(logs))

    def test_finetune_false_is_dropped(self):
        with capture_logs() as logs:
            config = HiFiGANTrainingConfig(finetune=False)
        assert config.finetune_mode == "weights-only"
        assert "deprecated" in flatten_log("".join(logs))

    def test_finetune_true_conflicts_with_full_state(self):
        with pytest.raises(ValidationError, match="conflicts"):
            HiFiGANTrainingConfig(finetune=True, finetune_mode="full-state")

    def test_cli_finetune_true_is_vocoder_matching(self):
        """-c training.finetune=True is combined with a config that has the
        default finetune_mode."""
        config = HiFiGANConfig(contact=TEST_CONTACT)
        update_config_from_cli_args(["training.finetune=True"], config)
        assert config.training.finetune_mode == "vocoder-matching"

    def test_checkpoint_with_finetune_loads(self):
        """Checkpoints saved before finetune_mode existed hold training.finetune."""
        dumped = HiFiGANConfig(contact=TEST_CONTACT).model_checkpoint_dump()
        del dumped["training"]["finetune_mode"]
        dumped["training"]["finetune"] = True
        with capture_logs() as logs:
            config = HiFiGANConfig.from_checkpoint_dump(dumped)
        assert config.training.finetune_mode == "vocoder-matching"
        assert "deprecated" not in flatten_log("".join(logs))
