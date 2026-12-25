"""Stand-in for wandb, which picotron imports but only uses when logging is on."""

from _unavailable import unavailable

init = unavailable("wandb.init")
log = unavailable("wandb.log")
finish = unavailable("wandb.finish")
