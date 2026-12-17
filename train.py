import hydra
import lightning as L
from lightning.pytorch.callbacks import TQDMProgressBar
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed)
    dm: L.LightningDataModule = hydra.utils.instantiate(cfg.data)
    model: L.LightningModule = hydra.utils.instantiate(cfg.model, cfg=cfg.net)
    trainer = L.Trainer(
        check_val_every_n_epoch=None,
        callbacks=[TQDMProgressBar(refresh_rate=50)],
        **cfg.trainer,
    )
    trainer.fit(model, dm)


if __name__ == "__main__":
    main()
