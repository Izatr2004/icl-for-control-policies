"""Restore only the camera and direct-script train/validation episodes."""
import sys
from types import SimpleNamespace
from design_spec import ROOT, RUN

sys.path.insert(0, str(ROOT/'snapshots/pusht-20261213'))
import restore


def main():
    restore.ROOT = RUN/'inputs'
    prefixes = ('runs/maniskill-context20/direct-script-repair/gpu-feedback/data/train/',
                'runs/maniskill-fair-curve20/query/camera/train/',
                'runs/maniskill-fair-curve20/query/camera/val/',
                'runs/maniskill-fair-curve20/query/script/val/')
    index = restore.index(['training'], 'resume')['training']
    selected = {k:v for k,v in index.items() if k.startswith(prefixes)}
    if len(selected) != 138:
        raise ValueError('Expected 69 banks per source')
    args = SimpleNamespace(cache=ROOT/'.local/pusht-release', offline=False, verify=False)
    restore.restore('training', selected, args)


if __name__ == '__main__':
    main()
