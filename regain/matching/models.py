"""Locate the LightGlue sources and the pretrained weights.

``configs/regain/matchers.json`` names a LightGlue source tree and a torch
home whose ``hub/checkpoints`` holds the weights (paths relative to
``REGAIN_DATA``). Nothing is downloaded: missing files are errors.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

from .. import paths

ALIKED_WEIGHTS = ('aliked-n16.pth', 'aliked_lightglue_v0-1_arxiv.pth')
SUPERPOINT_WEIGHTS = ('superpoint_v1.pth', 'superpoint_lightglue_v0-1_arxiv.pth')
DEFAULT_SETTINGS = 'regain/matchers.json'


def load_settings(path=None):
    """Resolved ``lightglue_source`` and ``torch_home`` (optionally ``deform_conv_cuda_library``)."""
    data = json.loads(paths.config_path(path or DEFAULT_SETTINGS).read_text())
    settings = dict(lightglue_source=str(paths.data_path(data['lightglue_source'])),
                    torch_home=str(paths.data_path(data['torch_home'])))
    if data.get('deform_conv_cuda_library'):
        settings['deform_conv_cuda_library'] = str(paths.data_path(data['deform_conv_cuda_library']))
    return settings


def use_lightglue(source):
    directory = Path(source).expanduser().resolve()
    if not (directory / 'lightglue').is_dir():
        raise FileNotFoundError('Missing lightglue source in {}'.format(directory))
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


@contextmanager
def weights(torch_home, filenames):
    """Point torch.hub at ``torch_home/hub`` while the models are constructed."""
    import torch
    checkpoints = Path(torch_home).expanduser().resolve() / 'hub' / 'checkpoints'
    missing = [str(checkpoints / name) for name in filenames if not (checkpoints / name).is_file()]
    if missing:
        raise FileNotFoundError('Missing pretrained model assets: {}'.format(', '.join(missing)))
    shared_hub = torch.hub.get_dir()
    shared_home = os.environ.get('TORCH_HOME')
    os.environ['TORCH_HOME'] = str(checkpoints.parent.parent)
    torch.hub.set_dir(str(checkpoints.parent))
    try:
        yield
    finally:
        if shared_home is None:
            os.environ.pop('TORCH_HOME', None)
        else:
            os.environ['TORCH_HOME'] = shared_home
        torch.hub.set_dir(shared_hub)
