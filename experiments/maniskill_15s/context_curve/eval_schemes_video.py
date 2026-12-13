"""Make the narrated full-rollout versus waypoint-clip walkthrough from archived evaluations."""
import ctypes as ct
import math
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


RUNS = Path("runs")
OLD = RUNS / "maniskill-context20/matched-context-0-8"
NEW = RUNS / "maniskill-fair-curve20"
OUTPUT = NEW / "maniskill-demo-eval-walkthrough.mp4"
OLD_K = (0, 1, 2, 4, 8)
SEEDS = (11, 29)
FPS = 25
SIZE = (1280, 720)
FONT_DIR = Path("/usr/share/fonts/truetype/lato")
INK, MUTED, PAPER, EDGE = "#182D34", "#485D64", "#F7F8F5", "#D9E1DF"
OLD_COLOR, NEW_COLOR = "#2B5794", "#794984"
TARGET, TEE, TIP = "#187864", "#C45138", "#24353B"
YES, ONCE, MISS = "#147660", "#E2A348", "#D6DDDD"
GOAL_YAW = 5 * np.pi / 3
# The native collision model uses a 20 x 5 cm bar and a 5 x 15 cm stem about the T's COM.
T_SHAPE = np.array([[-.1,-.0625],[.1,-.0625],[.1,-.0125],[.025,-.0125],
                    [.025,.1375],[-.025,.1375],[-.025,-.0125],[-.1,-.0125]])
GOAL_SHAPE = T_SHAPE @ np.array([[np.cos(GOAL_YAW), np.sin(GOAL_YAW)],
                                  [-np.sin(GOAL_YAW), np.cos(GOAL_YAW)]])
TIMES = (np.rint(np.linspace(0, 299, 12)).astype(int), np.rint(np.linspace(0, 19, 12)).astype(int))


def score_file(old, seed, split, k):
    if old:
        name = "none-00" if k == 0 else f"correct-{k:02d}"
        return OLD / "rollouts/matched/jimmy" / f"seed-{seed}" / split / f"{name}.npz"
    return NEW / "evaluation/jimmy" / f"seed-{seed}" / split / f"matched-{k:02d}.npz"


def read_experiment(old):
    counts = OLD_K if old else range(21)
    support_order = []
    reference = {}
    metrics = {"id": {}, "q4": {}}
    examples = {}
    for split in metrics:
        for k in counts:
            finishes = []
            for seed in SEEDS:
                with np.load(score_file(old, seed, split, k)) as data:
                    ids = data["query_seed"]
                    score = data["finished"].astype(bool)
                    overlap = data["overlap" if old else "final_overlap"]
                    if not np.array_equal(overlap >= .90, score):
                        raise ValueError("Archived finish flags disagree with the native overlap threshold")
                    if not np.array_equal(reference.setdefault(split, ids), ids):
                        raise ValueError("Query start IDs changed across doses or training seeds")
                    finishes.append(score)
                    if seed == SEEDS[0] and split == "id":
                        sel = data["goal_index"] == 0
                        examples[k] = dict(reached=data["reached"][sel], finished=score[sel], overlap=overlap[sel],
                                           final_xy=data["final_xy"][sel], goal=data["goal_xy"][sel][0], seeds=ids[sel])
                        if old:
                            order = data["support_episode_order"][sel][0].tolist()
                            if order[:len(support_order)] != support_order:
                                raise ValueError("Original examples do not form nested prefixes")
                            support_order = order
                        elif data["support_waypoints"].tolist() != list(range(k)):
                            raise ValueError("Unexpected waypoint prefix")
            scored = np.concatenate(finishes)
            metrics[split][k] = (int(scored.sum()), len(scored))
    goal = examples[0]["goal"]
    if old:
        with np.load(OLD / "jimmy-demonstrations/new-id/g000.npz") as bank:
            demos = bank["obs"][support_order][:, TIMES[0]]
            matches = np.flatnonzero(bank["seed"] == examples[0]["seeds"][0])
            assert len(matches) == 1
            start = bank["obs"][matches[0], 0]
        curve = None
    else:
        with np.load(NEW / "clips/jimmy/id/g000.npz") as bank, np.load(NEW / "design/id/g000.npz") as design:
            demos = bank["obs"]
            assert np.allclose(demos[:, 0, 24:26], design["waypoints"][0], atol=5e-5)
            assert np.array_equal(design["query_seed"], examples[0]["seeds"])
            start = design["q_obs"][0]
            curve = design["controls"][0] - goal
    assert len(examples[0]["finished"]) == (8 if old else 20)
    assert np.allclose(demos[..., 21:23], goal, atol=2e-5)
    return dict(demos=demos, goal=goal, curve=curve, start=start, scores=examples, metrics=metrics)


@lru_cache(None)
def font(size, weight="Regular"):
    return ImageFont.truetype(str(FONT_DIR / f"Lato-{weight}.ttf"), size)


def txt(draw, xy, words, size=20, color=INK, weight="Regular", anchor="lt"):
    draw.text(xy, str(words), font=font(size, weight), fill=color, anchor=anchor)


def lines(words, size, pixels):
    chunks = [""]
    face = font(size)
    for word in words.split():
        candidate = (chunks[-1] + " " + word).strip()
        if chunks[-1] and face.getlength(candidate) > pixels:
            chunks.append(word)
        else:
            chunks[-1] = candidate
    return chunks


def dot(draw, center, radius, fill, outline=None, width=1):
    x, y = center
    draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=fill, outline=outline, width=width)


def tee_polygon(state, goal):
    w,x,y,z = state[27:31]
    affine = np.array([[1-2*(y*y+z*z),2*(x*y+w*z)], [2*(x*y-w*z),1-2*(x*x+z*z)]])
    return T_SHAPE @ affine + state[24:26] - goal


def plot_frame(draw, bounds, points, padding=17):
    x0,y0,x1,y1 = bounds
    lo, hi = points.min(0), points.max(0)
    span = np.maximum(hi-lo,.10)
    scale = min((x1-x0-2*padding)/span[0], (y1-y0-2*padding)/span[1])
    mid = (lo+hi)/2
    def xy(pt):
        return (round((x0+x1)/2+(pt[0]-mid[0])*scale), round((y0+y1)/2-(pt[1]-mid[1])*scale))
    draw.rounded_rectangle(bounds, radius=10, fill="#F3F6F4", outline=EDGE)
    for axis in (0,1):
        for position in np.arange(-.8,.81,.1):
            p=xy((position,position))
            if axis==0 and x0+7 < p[0] < x1-7:
                draw.line((p[0],y0+5,p[0],y1-5),fill="#E4EAE7")
            if axis==1 and y0+7 < p[1] < y1-7:
                draw.line((x0+5,p[1],x1-5,p[1]),fill="#E4EAE7")
    return xy


def path(draw, xy, points, fill, width=2, closed=False):
    screen=[xy(p) for p in points]
    if closed:
        screen.append(screen[0])
    if len(screen)>1:
        draw.line(screen, fill=fill, width=width, joint="curve")


def target(draw,xy,front=False):
    if not front:
        draw.polygon([xy(p) for p in GOAL_SHAPE],fill="#D9EEE6")
    path(draw,xy,GOAL_SHAPE,TARGET,3,True)


def legend(draw,items):
    x=48
    for color, label in items:
        dot(draw,(x+6,570),6,color)
        txt(draw,(x+19,561),label,17,MUTED)
        x+=round(font(17).getlength(label))+51


def chart(draw, left, split, max_k, datasets):
    lo,hi=left+62,left+548
    top,base=235,438
    ymax=100 if split=="id" else 12
    txt(draw,(left+20,207),f"Final success   •   0–{ymax}% scale",16,MUTED)
    yt=(0,25,50,75,100) if split=="id" else (0,3,6,9,12)
    x=lambda k: lo+(hi-lo)*k/20
    y=lambda v: base-(base-top)*v/ymax
    for v in yt:
        draw.line((lo,y(v),hi,y(v)),fill=EDGE)
        txt(draw,(lo-9,y(v)),f"{v}%",15,MUTED,anchor="rm")
    for k in (0,1,2,4,8,12,16,20):
        txt(draw,(x(k),base+10),k,15,MUTED,anchor="mt")
    for i,(dataset,color) in enumerate(zip(datasets,(OLD_COLOR,NEW_COLOR))):
        marks=[(x(k),y(100*n/den)) for k,(n,den) in dataset["metrics"][split].items() if k<=max_k]
        if len(marks)>1:
            draw.line(marks,fill=color,width=3)
        for px,py in marks:
            if i==0: dot(draw,(px,py),4,color)
            else: draw.rectangle((px-3,py-3,px+3,py+3),fill=color)
    txt(draw,((lo+hi)/2,468),"Number of demonstrations",17,MUTED,anchor="mt")
    key=1 if max_k>=1 else 0
    for i,(dataset,color) in enumerate(zip(datasets,(OLD_COLOR,NEW_COLOR))):
        n,den=dataset["metrics"][split][key]
        txt(draw,(left+20+i*276,505),f"{'Earlier' if i==0 else 'Current'} at {key}   {100*n/den:.1f}%",19,color,"Bold")


TITLES = ("What does one demonstration show?", "What changes when we add a demo?",
          "How does a student trial earn a success?", "How does final success change with demo count?")
SUBTITLES = ("Recorded teacher states viewed from above. Each panel uses the first Q1–Q3 test goal from its own experiment.",
             "The colored starts form the prompt. Faint starts show examples that have not been added yet.",
             "Within a scheme, every count uses the same independent query starts and the same 15-second deadline.",
             "Jimmy’s state-PPO students • two training seeds (11 and 29) • each marker is an evaluated count.")
PANEL_NAMES = ("Earlier  /  full rollouts","Current  /  one-second nudges")
COLORS = (OLD_COLOR,NEW_COLOR)


class Replay:
    def __init__(self, datasets):
        self.data=datasets
        bounds=[[],[],[]]
        for dataset in datasets:
            demo,goal=dataset["demos"],dataset["goal"]
            for state in demo[0]:
                bounds[0].extend((tee_polygon(state,goal), (state[14:16]-goal)[None,:]))
            bounds[1].append((demo[:,:,24:26]-goal).reshape(-1,2))
            if dataset["curve"] is not None:
                bounds[1].append(dataset["curve"])
            bounds[2].append(tee_polygon(dataset["start"],goal))
            bounds[2].append(np.stack([v["final_xy"][0]-goal for v in dataset["scores"].values()]))
        self.bounds=[np.concatenate([GOAL_SHAPE]+p) for p in bounds]

    def draw(self, section, value, caption):
        frame=Image.new("RGB",SIZE,PAPER)
        d=ImageDraw.Draw(frame)
        txt(d,(47,20),"MANISKILL PUSH-T   /   IN-CONTEXT CONTROL",15,MUTED,"Heavy")
        txt(d,(1232,21),("Teacher demonstration","Prompt construction","Closed-loop scoring","Measured results")[section],
            16,MUTED,"Bold","rt")
        txt(d,(45,52),TITLES[section],41,INK,"Heavy")
        txt(d,(47,111),SUBTITLES[section],19,MUTED)
        for i,(left,dataset,color) in enumerate(zip((45,653),self.data,COLORS)):
            d.rounded_rectangle((left,155,left+582,540),radius=15,fill="#FFFFFF",outline=EDGE,width=2)
            panel_title=PANEL_NAMES[i] if section<3 else ("New targets in Q1–Q3","Held-out quadrant Q4")[i]
            txt(d,(left+20,174),panel_title,25,color if section<3 else INK,"Heavy")
            if section==0: self.demo(d,left,i,dataset,value)
            elif section==1: self.prefix(d,left,i,dataset,value)
            elif section==2: self.query(d,left,i,dataset,value)
            else: chart(d,left,("id","q4")[i],value,self.data)
        if section==0:
            legend(d,[(TEE,"T block"),(TIP,"Robot tip"),(TARGET,"Target outline shown to the viewer • hidden from the student")])
        elif section==1:
            legend(d,[("#94A4A3","Available start"),(OLD_COLOR,"Included full rollout"),(NEW_COLOR,"Included nudge"),(TARGET,"Evaluator’s target")])
        elif section==2:
            legend(d,[(YES,"Finished at 15 s"),(ONCE,"Reached earlier only"),(MISS,"Never reached"),(TARGET,"Evaluator’s target")])
        else:
            legend(d,[(OLD_COLOR,"Full rollouts • 0, 1, 2, 4, 8"),(NEW_COLOR,"One-second nudges • every integer from 0 to 20")])
        d.rectangle((0,605,SIZE[0],SIZE[1]),fill="#172C34")
        cap=lines(caption,24,1160)
        if len(cap)>2:
            raise ValueError(f"Caption needs more space: {caption}")
        y=642 if len(cap)==1 else 625
        for line in cap:
            txt(d,(48,y),line,24,"#FFFFFF")
            y+=31
        return frame

    def demo(self,d,left,i,dataset,sample):
        states,goal=dataset["demos"][0],dataset["goal"]
        obs=states[sample]
        txt(d,(left+21,211),f"Demo 1    •    sample {sample+1} of 12",17,MUTED)
        txt(d,(left+562,210),f"{TIMES[i][sample]/20:.2f} s  /  {15 if i==0 else 1} s",18,COLORS[i],"Bold","rt")
        xy=plot_frame(d,(left+18,240,left+564,442),self.bounds[0])
        target(d,xy)
        path(d,xy,states[:sample+1,24:26]-goal,"#D99C8C",3)
        d.polygon([xy(p) for p in tee_polygon(obs,goal)],fill=TEE)
        target(d,xy,True)
        dot(d,xy(obs[14:16]-goal),6,TIP,"white",2)
        txt(d,(left+20,460),"T center to goal",17,MUTED)
        cm=float(np.linalg.norm(obs[24:26]-goal))*100
        txt(d,(left+562,457),f"{cm:.1f} cm",23,INK,"Heavy","rt")
        for j in range(12):
            x=left+21+j*46
            d.rounded_rectangle((x,505,x+37,512),radius=3,fill=COLORS[i] if j<=sample else EDGE)

    def prefix(self,d,left,i,dataset,k):
        demo,goal=dataset["demos"],dataset["goal"]
        count=min(k,len(demo))
        extra="    •    last published count" if i==0 and k>count else ""
        txt(d,(left+20,211),f"{count} demonstration{'s' if count!=1 else ''} in context{extra}",18,COLORS[i],"Bold")
        xy=plot_frame(d,(left+18,240,left+564,454),self.bounds[1])
        target(d,xy)
        if i==1:
            first,bend,last=dataset["curve"]
            t=np.linspace(0,1,65)[:,None]
            path(d,xy,(1-t)**2*first+2*t*(1-t)*bend+t*t*last,"#AAB6B3")
        start=demo[:,0,24:26]-goal
        for pos in start: dot(d,xy(pos),4,"#B9C5C3","white")
        for seq in demo[:count]:
            path(d,xy,seq[:,24:26]-goal,"#8FA6C4" if i==0 else "#BA9FC1",2)
        for idx,pos in enumerate(start[:count]):
            dot(d,xy(pos),5 if idx+1<count else 8,COLORS[i],"white")
        bottom=("New randomized start for each full rollout","Independent reset at each curve waypoint")[i]
        txt(d,(left+20,476),bottom,19,INK,"Bold")
        txt(d,(left+20,507),("Thin lines trace the observed T positions.","The curve connects the starting positions.")[i],16,MUTED)

    def query(self,d,left,i,dataset,k):
        shown=min(k,8) if i==0 else k
        reset=k<0
        result=dataset["scores"][max(0,shown)]
        n=len(result["finished"])
        desc="Query reset" if reset else f"{shown} demo{'s' if shown!=1 else ''}    •    after 15 s"
        if not reset and shown!=k: desc+="    •    last published count"
        txt(d,(left+20,211),desc,17,COLORS[i],"Bold")
        xy=plot_frame(d,(left+18,243,left+315,412),self.bounds[2],12)
        target(d,xy)
        start=tee_polygon(dataset["start"],dataset["goal"])
        path(d,xy,start,"#68777B",3,True)
        if not reset:
            dot(d,xy(result["final_xy"][0]-dataset["goal"]),7,COLORS[i],"white",2)
        txt(d,(left+334,249),"First query start",17,MUTED,"Bold")
        txt(d,(left+334,281),"Ready" if reset else f"{100*result['overlap'][0]:.1f}%",32,INK,"Heavy")
        txt(d,(left+334,326),"15 s to act" if reset else "Final T overlap",18,MUTED)
        txt(d,(left+334,368),"90% needed to finish",16,MUTED)
        txt(d,(left+20,425),"Gray T = start    •    Colored dot = recorded final center",16,MUTED)
        count=int(result["finished"].sum())
        txt(d,(left+20,463),"All starts for this goal",18,INK,"Bold")
        txt(d,(left+562,463),f"{n} starts" if reset else f"{count} / {n} finished",18,INK,"Bold","rt")
        for j in range(n):
            fill=MISS if reset or not result["reached"][j] else YES if result["finished"][j] else ONCE
            x=left+21+j*25
            d.rounded_rectangle((x,501,x+17,517),radius=3,fill=fill)


class Narrator:
    def __init__(self):
        self.engine=ct.CDLL("libespeak-ng.so.1")
        self.rate=self.engine.espeak_Initialize(2,0,None,0)
        self.parts=[]
        @ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_short),ct.c_int,ct.c_void_p)
        def collect(samples,count,_events):
            if count and samples: self.parts.append(ct.string_at(samples,2*count))
            return 0
        self.callback=collect
        self.engine.espeak_SetSynthCallback(collect)
        if self.rate<=0 or self.engine.espeak_SetVoiceByName(b"en-us")!=0:
            raise RuntimeError("English narration voice unavailable")
        self.engine.espeak_SetParameter(1,153,0)
        self.engine.espeak_SetParameter(3,46,0)

    def speak(self,sentence):
        self.parts.clear()
        spoken=(sentence.replace("ICL","I C L").replace("PPO","P P O").replace("Q1–Q3","quadrants one through three")
                .replace("Q4","quadrant four").replace("15-second","fifteen second")
                .replace("90%","ninety percent").replace("0–8","zero through eight").replace("–"," to "))
        utf=spoken.encode()
        if self.engine.espeak_Synth(utf,len(utf)+1,0,1,0,1,None,None)!=0:
            raise RuntimeError("Narration synthesis failed")
        self.engine.espeak_Synchronize()
        audio=np.frombuffer(b"".join(self.parts),np.int16)
        nonzero=np.flatnonzero(abs(audio.astype(np.int32))>45)
        if not len(nonzero): raise ValueError("Silent narration cue")
        return audio[max(0,nonzero[0]-self.rate//14):nonzero[-1]+self.rate//9].copy()


def script(datasets):
    a,na=datasets[0]["metrics"]["id"][1]
    b,nb=datasets[1]["metrics"]["id"][1]
    end_cm=[100*np.linalg.norm(data["demos"][0,-1,24:26]-data["goal"]) for data in datasets]
    return [
        (0,[0],"These two students were trained from Jimmy’s state PPO. A demonstration is an example the student gets before it tries the task."),
        (0,list(range(12)),"Each demonstration contributes twelve observation and action pairs. The two clocks show how much simulated time those samples cover."),
        (0,[11],"The earlier demo spans a full fifteen-second attempt. The current demo shows one second from the farthest waypoint. The target outline is for the viewer."),
        (0,[11],f"In these recorded examples, the full rollout leaves the T center {end_cm[0]:.1f} centimeters from its target. The first nudge leaves it {end_cm[1]:.1f} centimeters away."),
        (1,[0,0,1,2],"At zero demos the student gets no teacher examples. Each additional example gives it evidence about the same hidden target."),
        (1,[2,4,8],"On the left, each example starts a fresh full rollout. On the right, each one-second clip starts at the next waypoint along the curve."),
        (1,list(range(8,21)),"The current sweep continues to twenty. Every new clip begins from a separate reset, progressively closer to the target."),
        (1,[20],"The state PPO, camera PPO and scripted teacher share the same curve and query starts in the current evaluation."),
        (2,[-1],"Now test the student. For every demo count, each student gets the same query starts within its own evaluation, and fifteen seconds to act."),
        (2,[0,1],"The colored dot is the recorded final T center for one query. The simulator scores the full shape. A finish needs 90% overlap on the last step."),
        (2,[1,2,4,8],"Each tile represents one start for this example goal. Green is a finish. Amber means the student reached the target earlier and then moved away."),
        (2,[8,20],"Repeat across all test goals and training seeds. At each demo count, final success is the number of finishes divided by the number of student trials."),
        (3,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],"Each marker is a measured demo count. The published full-rollout comparison goes through eight. The nudge comparison measures every integer through twenty."),
        (3,[20],f"At one demo on new Q1–Q3 targets, the earlier student finished {a} of {na} trials. The current student finished {b} of {nb}."),
        (3,[20],"More nudges give both more examples and a closer waypoint. Training and test starts also changed between the two experiments.")
    ]


def make_video():
    datasets=[read_experiment(old) for old in (True,False)]
    replay=Replay(datasets)
    narrator=Narrator()
    if narrator.rate%FPS: raise ValueError("Audio sample rate must align with the video timebase")
    samples_per_frame=narrator.rate//FPS
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="pusht-demo-video-") as temp:
        folder=Path(temp)
        timeline=["ffconcat version 1.0"]
        frame_index=0
        total_frames=0
        chapter_starts=[]
        audio_path=folder/"narration.wav"
        with wave.open(str(audio_path),"wb") as wav:
            wav.setparams((1,2,narrator.rate,0,"NONE","not compressed"))
            for section,values,caption in script(datasets):
                if len(chapter_starts)==section: chapter_starts.append(total_frames)
                voice=narrator.speak(caption)
                pause_before=round(.24*narrator.rate)
                frames=math.ceil((pause_before+len(voice)+.42*narrator.rate)/samples_per_frame)
                audio=np.zeros(frames*samples_per_frame,dtype="<i2")
                audio[pause_before:pause_before+len(voice)]=voice
                wav.writeframes(audio.tobytes())
                cuts=np.rint(np.linspace(0,frames,len(values)+1)).astype(int)
                for value,length in zip(values,np.diff(cuts)):
                    filename=f"state-{frame_index:03}.png"
                    replay.draw(section,value,caption).save(folder/filename,compress_level=2)
                    timeline.extend([f"file '{filename}'",f"duration {length/FPS:.4f}"])
                    frame_index+=1
                total_frames+=frames
        narrator.engine.espeak_Terminate()
        timeline.append(f"file '{filename}'")
        (folder/"states.ffconcat").write_text("\n".join(timeline)+"\n")
        metadata=[";FFMETADATA1","title=How demonstration count changes Push-T success"]
        for begin,end,title in zip(chapter_starts,chapter_starts[1:]+[total_frames],TITLES):
            metadata.extend(["[CHAPTER]",f"TIMEBASE=1/{FPS}",f"START={begin}",f"END={end}",f"title={title}"])
        (folder/"chapters.ffmeta").write_text("\n".join(metadata)+"\n")
        pending=OUTPUT.with_suffix(".tmp.mp4")
        cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y","-filter_threads","1","-threads","1",
             "-f","concat","-safe","1","-i",str(folder/"states.ffconcat"),"-i",str(audio_path),
             "-f","ffmetadata","-i",str(folder/"chapters.ffmeta"),"-map","0:v","-map","1:a","-map_metadata","2",
             "-map_chapters","2","-vf",f"fps={FPS}","-t",f"{total_frames/FPS:.4f}","-c:v","libx264",
             "-preset","veryfast","-crf","20","-threads:v","1","-pix_fmt","yuv420p","-c:a","aac",
             "-b:a","80k","-threads:a","1","-movflags","+faststart",str(pending)]
        subprocess.run(cmd,check=True)
        pending.replace(OUTPUT)
        print(f"{OUTPUT}   {total_frames/FPS:.2f} s   {frame_index} archived-data views",flush=True)
        print("Chapter starts (seconds)",[n/FPS for n in chapter_starts],flush=True)


if __name__=="__main__":
    make_video()
