# Stand-ins for two packages picotron imports

picotron imports `flash_attn` and `wandb` at the top of its files, even on its CPU
path, which never calls them. flash-attn only builds with CUDA, so it can't be
installed on a Mac, and wandb is only used when a config turns logging on.

`solution/picotron_launch.py` puts this folder at the front of `sys.path` before it runs picotron, so those imports succeed. Every function
here raises an error if it is called, so a code path that really needs one of them
fails loudly instead of running something else.
