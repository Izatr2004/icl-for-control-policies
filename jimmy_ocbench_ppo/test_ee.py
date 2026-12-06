import numpy as np, ocbench, time, sys
from ee_warp import EEConverter
N = 8; env = ocbench.make('block-lite-single-task1-v0', nworld=N)
ob, info = env.reset(seeds=np.arange(N, dtype=np.uint32)); ee = EEConverter(env)
print("gripper reading vs CPU-style opening:", np.round(ee.current(info)[2], 3), "yaw", np.round(ee.current(info)[1], 2))
# 1) commanded vs achieved displacement
rng = np.random.default_rng(0); err = []; cmd = []
for t in range(10):
    a = rng.uniform(-.3, .3, (N, 5)); a[:, 4] = 0
    p0, y0, _ = ee.current(info)
    ob, r, te, tr, info = env.step(ee.to_joint(a, info))
    p1, y1, _ = ee.current(info)
    want = a[:, :3] * ee.scale[:3]; err.append(np.linalg.norm(p1 - p0 - want, axis=1)); cmd.append(np.linalg.norm(want, axis=1))
print(f"displacement: commanded {np.mean(cmd)*100:.2f} cm, error {np.mean(err)*100:.2f} cm (per 0.1 s step)")
# 2) hand-written pick-and-place through the ee path
ob, info = env.reset(seeds=np.arange(100, 100 + N, dtype=np.uint32))
goal = info['mocap_pos'][:, 0, :2] if 'mocap_pos' in info else None
cube = np.asarray(info['privileged/block_0_pos']); tgt = np.asarray(env._cpu_env._cube_target_mocap_ids) if False else None
gx = np.asarray(info['mocap_pos'])[:, int(env._cube_target_mocap_ids[0]), :2]
phase = np.zeros(N, int); k = np.zeros(N, int); succ = np.zeros(N, bool)
for t in range(200):
    pos, yaw, grip = ee.current(info); b = np.asarray(info['privileged/block_0_pos']); byaw = np.asarray(info['privileged/block_0_yaw']).reshape(-1)
    tgt = b.copy(); tz = np.full(N, .12); g = np.zeros(N); dyaw = np.zeros(N)
    dy = ((byaw - yaw + np.pi / 4) % (np.pi / 2)) - np.pi / 4
    for i in range(N):
        if phase[i] == 0: tgt[i, 2] = b[i, 2] + .10; dyaw[i] = dy[i]; g[i] = 0
        if phase[i] == 1: tgt[i, 2] = b[i, 2] - .005; g[i] = 0
        if phase[i] == 2: tgt[i, 2] = b[i, 2] - .005; g[i] = 1
        if phase[i] == 3: tgt[i] = [pos[i, 0], pos[i, 1], .15]; g[i] = 1
        if phase[i] == 4: tgt[i] = [gx[i, 0], gx[i, 1], .15]; g[i] = 1
        if phase[i] == 5: tgt[i] = [gx[i, 0], gx[i, 1], .04]; g[i] = 1
        if phase[i] == 6: tgt[i] = [gx[i, 0], gx[i, 1], .04]; g[i] = 0
        dist = np.linalg.norm(tgt[i] - pos[i])
        k[i] += 1
        if (phase[i] in (0, 1, 3, 4, 5) and dist < .01) or (phase[i] == 2 and k[i] > 8) or k[i] > 40: phase[i] = min(phase[i] + 1, 6); k[i] = 0
    a = np.zeros((N, 5)); a[:, :3] = (tgt - pos) / ee.scale[:3]; a[:, 3] = dyaw / ee.scale[3]; a[:, 4] = (g - grip) / ee.scale[4]
    ob, r, te, tr, info = env.step(ee.to_joint(np.clip(a, -1, 1), info)); succ |= np.asarray(info['success'], bool)
print("hand-written ee pick-and-place success:", succ.sum(), "/", N, " phases:", phase)
b = np.asarray(info['privileged/block_0_pos']); print("final cube-goal cm:", np.round(np.linalg.norm(b[:, :2] - gx, axis=1) * 100, 1), "cube z:", np.round(b[:, 2], 3))
