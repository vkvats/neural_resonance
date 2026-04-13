from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

# import os.path as op
import yaml
from yacs.config import CfgNode as CN

# from lib.utils.comm import comm
_C = CN()

_C.Inf = CN(new_allowed=True)
_C.Defaults = CN(new_allowed=True)
_C.Unet = CN(new_allowed=True)
_C.Diffusion = CN(new_allowed=True)
_C.Dataset = CN(new_allowed=True)


def get_cfg_defaults():
  """Get a yacs CfgNode object with default values for my_project."""
  # Return a clone so that the defaults will not be altered
  # This is for the "local variable" use pattern
  return _C.clone()