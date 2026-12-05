"""Render scripted Push-T episodes to mp4. usage: render.py CLASS HORIZON Q SEED OUT"""
import sys, os
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("MJ_ENV_DIR", "../../experiments/mujoco_push_t")); sys.path.insert(0, "..")
import numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from env import PushT
import scripted_fast

cls, horizon, q, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
env = PushT(horizon=horizon); env.quadrants = (q,)
obs, info = env.reset(seed=seed); ctl = getattr(scripted_fast, cls)(env, seed + 1)
W, H = 960, 472
FW, FH, OW = 560, 412, 400
env.model.vis.global_.offwidth = W; env.model.vis.global_.offheight = H
r = mujoco.Renderer(env.model, FH, FW); r2 = mujoco.Renderer(env.model, FH, OW)
opt = mujoco.MjvOption(); opt.geomgroup[3] = 1   # show green goal T
try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except Exception: font = ImageFont.load_default()
def frame(t, ov, first):
    r.update_scene(env.data, camera="front", scene_option=opt); r2.update_scene(env.data, camera="overhead", scene_option=opt)
    im = Image.new("RGB", (W, H), (25, 25, 28)); im.paste(Image.fromarray(r.render()), (0, 0)); im.paste(Image.fromarray(r2.render()), (FW, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, H-58, W, H], fill=(25, 25, 28))
    d.text((12, H-54), f"Q{q}  |  seed {seed}  |  {t*0.02:.1f} s / {horizon*0.02:.0f} s  |  {cls} script", font=font, fill=(235,235,235))
    col = (90, 220, 110) if ov >= .9 else (235, 235, 235)
    s = f"Target overlap {ov*100:.1f}%  /  90% required" + (f"   SUCCESS at {first*0.02:.1f} s" if first else "")
    d.text((12, H-30), s, font=font, fill=col)
    return np.asarray(im)
frames = [frame(0, 0.0, None)]; t = 0; first = None; done = False; ov = 0
while not done:
    a = np.clip(ctl.act(obs, env.get_reset_info()), -1, 1).astype(np.float32)
    obs, _, term, trunc, info = env.step(a); t += 1; ov = info["overlap"]
    if first is None and ov >= .9: first = t
    done = term or trunc
    if t % 2 == 0: frames.append(frame(t, ov, first))      # 25 fps = real time
frames += [frames[-1]] * 25
imageio.mimsave(out, frames, fps=25, codec="libx264", quality=7, macro_block_size=8)
print(out, "once" if first else "fail", f"first={first and first*0.02:.2f}s" if first else "", f"final={ov:.3f}", f"end={info['success']}")
