"""Replay a frozen camera selector with simulator pose on precisely its RGB test seeds."""
import argparse

import torch

from benchmark import write
from camera_scratch import ROOT, METRIC, TEST_BASE, TEST_EPISODES
from control import SharedXY
from train_strokes import Selector, score

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    model = Selector(METRIC)
    model.load_state_dict(torch.load(ROOT/'selected.pt',map_location='cpu',weights_only=True))
    model.eval()
    env = SharedXY(True,'state')
    try:
        report = score(env, model, TEST_BASE, TEST_EPISODES)
    finally:
        env.close()
    write(ROOT/'sim-pose-ablation.json', report)
