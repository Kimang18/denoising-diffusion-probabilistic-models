import hydra
import lightning as L
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed)
    dm: L.LightningDataModule = hydra.utils.instantiate(cfg.data)
    model: L.LightningModule = hydra.utils.instantiate(cfg.model, cfg=cfg.net)

    callbacks = []
    callback_cfgs = cfg.get("callbacks")
    if callback_cfgs is not None:
        callbacks = [
            hydra.utils.instantiate(cb_cfg) for cb_cfg in callback_cfgs.values()
        ]

    trainer: L.Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        check_val_every_n_epoch=None,
    )
    trainer.fit(model, dm)


if __name__ == "__main__":
    main()
