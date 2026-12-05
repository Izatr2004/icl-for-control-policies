"""Development-only factorial replay of the frozen state students' two learned outputs."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import ROOT, STATE_CHECKPOINTS, episode_seed, student_state
from state_student import SUPPORT, records
from stroke_student import StrokeStudent


@torch.inference_mode()
def diagnose(source):
    from benchmark import write
    from control import SharedXY
    from env import CENTER
    from goal_baseline import query
    from strokes import Selector

    folder = ROOT / 'stroke-student' / source
    selection = json.loads((folder / 'selection.json').read_text())
    chosen = folder / selection['checkpoint']
    checkpoint = torch.load(chosen, map_location='cpu', weights_only=True)
    teacher_path = STATE_CHECKPOINTS[source]
    teacher_digest = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    if checkpoint['teacher_sha256'] != teacher_digest:
        raise ValueError('The frozen student and teacher digests differ')
    student = StrokeStudent().eval()
    student.load_state_dict(checkpoint['model'])
    teacher = Selector(use_metric=True).eval()
    teacher.load_state_dict(torch.load(teacher_path, map_location='cpu', weights_only=True))
    student_selector = Selector(use_metric=True).eval()
    reference = json.loads((folder / f'validation-{chosen.stem}.json').read_text())
    digest = hashlib.sha256(chosen.read_bytes()).hexdigest()
    if reference['checkpoint_sha256'] != digest:
        raise ValueError('The original validation report used a different student')
    originals = {row['seed']: row for row in reference['rows'] if row['condition'] == 'correct'}
    env = SharedXY(True, 'state')
    output = []
    try:
        for row in records(source, 'validation', 2):
            q,i = int(row['quadrant']), int(row['index'])
            seed = episode_seed('validation', q, i, 3)
            env.unwrapped.quadrants = (q,)
            env.reset(seed=seed, options={'goal_xy': row['goal_xy']})
            states = torch.from_numpy(row['state'][:2, SUPPORT][None])
            actions = torch.from_numpy(row['action'][:2, SUPPORT][None])
            goal_offset, weights = student(states, actions, torch.from_numpy(student_state(env.unwrapped)[None]))
            student_selector.actor.weight.copy_(weights)
            # CPU vectorization may change the last float bit. Reuse the frozen
            # development prediction after confirming our recomputation agrees.
            estimated = np.asarray(originals[seed]['inferred_goal_xy'])
            np.testing.assert_allclose(estimated, CENTER + goal_offset[0].numpy(), atol=1e-7, rtol=0)
            for goal_name,goal in [('estimated', estimated), ('true', row['goal_xy'])]:
                for who,policy in [('student', student_selector), ('teacher', teacher)]:
                    measured = query(env, policy, 'validation', q, i, goal)
                    if who == 'student' and goal_name == 'estimated':
                        old=originals[seed]
                        if not (old['finished'] == measured['finished'] and
                                old['reached'] == measured['reached'] and
                                np.isclose(old['final'], measured['final_overlap'],atol=1e-7,rtol=0)):
                            raise RuntimeError(f'Validation seed {seed}: expected {old}, got {measured}')
                    output.append(dict(selector=who, target=goal_name, **measured))
            print(source, 'paired validation seed complete', seed, flush=True)
    finally:
        env.close()
    table={}
    for target in ('estimated','true'):
        for who in ('student','teacher'):
            rows=[r for r in output if r['selector']==who and r['target']==target]
            if len(rows) != 6:
                raise ValueError('A validation cell is incomplete')
            table[f'{target}-{who}']=dict(n=len(rows),reached=sum(r['reached'] for r in rows),
                finished=sum(r['finished'] for r in rows),near_miss_85_to_90=sum(.85<=r['final_overlap']<.90 for r in rows),
                mean_final_overlap=float(np.mean([r['final_overlap'] for r in rows])),
                mean_peak_overlap=float(np.mean([r['peak_overlap'] for r in rows])),
                median_target_error_mm=float(1000*np.median([r['goal_error_m'] for r in rows])))
    path=ROOT/'diagnostics'/f'{source}-development-goal-selector.json'
    write(path,dict(split='validation',source=source,checkpoint=chosen.name,student_sha256=digest,
          teacher_sha256=teacher_digest,matched_support_slots=[0,1],query_slot=3,conditions=table,rows=output))
    print(source, table, flush=True)


if __name__=='__main__':
    sys.path.append(str(Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()))
    torch.set_num_threads(1)
    for source in ('state-ppo','state-bc'):
        diagnose(source)
