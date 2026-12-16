"""Lightning callback for the progressive NCSN++ depth schedule."""
import os

from lightning.pytorch.callbacks import Callback

from .model_curriculum import install_model_curriculum, set_active_res_blocks


class ModelCurriculumCallback(Callback):
    """Increase active residual blocks by one every ``stage_epochs`` epochs.
    We call the number of active blocks K.

    Example with num_res_blocks=3 and stage_epochs=10:
        epochs 0-9:   1 active block per resolution
        epochs 10-19: 2 active blocks per resolution
        epochs 20+:   3 active blocks per resolution
    """

    def __init__(self, stage_epochs: int = 10, start_blocks: int = 1):
        super().__init__()
        if stage_epochs < 1:
            raise ValueError("stage_epochs must be >= 1")
        if start_blocks < 1:
            raise ValueError("start_blocks must be >= 1")
        # how many epochs to stay at each depth.
        self.stage_epochs = int(stage_epochs)
        # how many blocks we start with (i.e. K at epoch 0)
        self.start_blocks = int(start_blocks)
        # remembers the last printed state
        self._last_logged = None

    def _apply_schedule(self, trainer, pl_module):
        # pl_model is the whole NeMo model and we are interested to modify only the estimator part which is a U-Net architecture (NCSN++)
        estimator = getattr(pl_module, "estimator", None)
        if estimator is None:
            raise AttributeError(
                "Could not find pl_module.estimator. Check the model class hierarchy."
            )
        # Makes sure the patched forward pass is installed on the network and return inner object core of estimator 
        core = install_model_curriculum(estimator) # function come from model_curriculum.py
        
        # Schedule K depending on current epoch
        epoch = int(trainer.current_epoch)
        requested = self.start_blocks + epoch // self.stage_epochs
        active = min(requested, int(core.num_res_blocks))
        # Set the K active blocks
        set_active_res_blocks(estimator, active) # function come from model_curriculum.py

        # Logging in terminal
        marker = (epoch, active)
        if trainer.is_global_zero and marker != self._last_logged:
            print(
                "[model-curriculum] "
                f"epoch={epoch}: active_res_blocks={active}/{core.num_res_blocks}"
            )
            self._last_logged = marker

    ## The 3 Hooks call _apply_schedule method.
    
    #@override
    # once, when training begins
    def on_fit_start(self, trainer, pl_module):
        self._apply_schedule(trainer, pl_module)
        
    #override
    # at the start of every training epoch
    def on_train_epoch_start(self, trainer, pl_module):
        self._apply_schedule(trainer, pl_module)
    
    #override
    # before every validation run
    def on_validation_start(self, trainer, pl_module):
        # Also sets the intended stage during Lightning's initial sanity check.
        self._apply_schedule(trainer, pl_module)


def callback_from_environment():
    """Return a callback when MODEL_CURRICULUM=progressive; otherwise None.
        appended to trainer callbacks in main() and Lightning calls the hooks that we defined
    """
    mode = os.getenv("MODEL_CURRICULUM", "").strip().lower()
    if mode not in ("progressive", "1", "true", "yes"):
        return None

    stage_epochs = int(os.getenv("MODEL_CURRICULUM_STAGE_EPOCHS", "10"))
    start_blocks = int(os.getenv("MODEL_CURRICULUM_START_BLOCKS", "1"))
    return ModelCurriculumCallback(
        stage_epochs=stage_epochs,
        start_blocks=start_blocks,
    )
