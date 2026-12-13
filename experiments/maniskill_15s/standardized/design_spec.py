"""Public schema and prompt mapping. No simulator imports."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PUBLISHED = ROOT / 'results' / 'standardized'
RUN = ROOT / 'runs' / 'standardized'
SOURCES = ('jimmy-15s-b', 'camera', 'script')
LABELS = ('State PPO', 'Camera PPO', 'Direct script')
SEEDS = (11, 29, 47)
SPLITS = ('id', 'q4')
TICKS = (0, 27, 54, 82, 109, 136, 163, 190, 217, 245, 272, 299)
QUERIES = 20
TARGETS = 12
SCHEMES = ('clock', 'prefix', 'fixed', 'nudges')


def visible(k):
    if k not in range(21):
        raise ValueError(k)
    return tuple(t for t in TICKS if t < 15*k)


def condition(scheme, k):
    if scheme not in SCHEMES or k not in range(21):
        raise ValueError((scheme, k))
    if not k:
        return 'zero'
    if scheme == 'clock':
        n = len(visible(k))
        return 'original' if n == len(TICKS) else f'clock-{n:02d}'
    return f'{"matched" if scheme == "nudges" else scheme}-{k:02d}'


def conditions(nudges=True):
    return list(dict.fromkeys(condition(s, k) for s in SCHEMES
                              if nudges or s != 'nudges' for k in range(21)))


def panels(stage):
    """Explicit cohorts prevent silently averaging different seeds across sources."""
    if stage == 'complete':
        return [('three_seeds', SOURCES, SEEDS, True)]
    if stage == 'interim':
        return [('matched_11', SOURCES, (11,), True),
                ('state_three_seeds', SOURCES[:1], SEEDS, False)]
    raise ValueError(stage)
