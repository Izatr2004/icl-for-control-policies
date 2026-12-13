"""Build the frozen evaluation code and its small Colab notebook."""
from pathlib import Path
import hashlib
import json
import zipfile
from continuous_weights import ARMS, SEEDS, OUT, sha

NB=Path(__file__).resolve().parent
EXP=NB.parent
LIB=EXP/"context_curve"
BUNDLE=OUT/"three-student-code.zip"
NOTEBOOK=OUT/"PushT_Jimmy_Camera_Script.ipynb"
FOLDER="ICL PushT continuous evaluation 2026-12-13"


def part(s,start,end):
    return s[:s.index(start)]+s[s.index(end,s.index(start)):]


def transform(name):
    src=(LIB/f"{name}.py").read_text()
    def replace(old,new):
        nonlocal src
        assert old in src, old
        src=src.replace(old,new)
    if name=="model_training":
        src=part(src,"class Bank:", "class CameraEncoder")
        src=src[:src.index("@torch.inference_mode()\ndef validation")]
    if name=="fair_train":
        src=part(src,"class PairedBank:", "def make_model(")
        src=part(src,"def shared_hash(", "def load_model(")
        src=src[:src.index('if __name__')]
    if name=="collect":
        src=part(src,"def headless_env(", "def sim_env(")
        src=src[:src.index('def read_rows(')]
    if name=="approach_data":
        src=src[:src.index('def extra_groups()')]+'''
def matched_demos(source,split):
    assert source in ("jimmy","camera","script") and split in SPLITS
    with np.load(f"support/{source}-{split}.npz", allow_pickle=False) as f:
        rows={key:f[key] for key in f.files}
    selected=json.loads((ROOT/"selected.json").read_text())
    keys=[g.key for g in test_groups() if g.split==split]
    assert rows["seed"].tolist()==[selected[k]["seed"] for k in keys]
    assert ((rows["overlap"] >= .90).argmax(1)+1).tolist()==[selected[k]["hit"][source] for k in keys]
    return rows
'''
    if name=="approach_eval":
        src=src[:src.index("def historical_data(")]+"""
def historical_bank(split):
    with np.load(f"support/historical-{split}.npz",allow_pickle=False) as d:
        demo={k:d[k] for k in ("obs","action","overlap","seed")}
        rows={k[6:]:d[k] for k in d.files if k.startswith("reset_")}
        return demo,rows,d["goal_xy"],d["query_seed"]


def historical_data(seed,split):
    from model_training import IndependentQueries, experiment_dir
    w=experiment_dir("jimmy",seed)/"best.pt"
    ck=torch.load(w,map_location="cpu",weights_only=True)["model"]
    model=IndependentQueries(ck["mean"],ck["scale"])
    model.load_state_dict(ck,strict=True)
    demo,rows,xy,ids=historical_bank(split)
    gid=np.repeat(np.arange(24),8)
    assert len(ids)==len(gid)
    return (model.cuda().eval(),hashlib.sha256(w.read_bytes()).hexdigest(),demo,
            np.arange(len(ids)),rows,xy,gid,ids)


"""+src[src.index("def standard_data("):]
        replace('from model_training import load_student','import os\nimport shutil')
        replace('choices=("historical", *SOURCES, *STATE_15S)','choices=("jimmy","camera","script","historical")')
        replace('with torch.autocast("cuda", dtype=torch.bfloat16):','with torch.autocast("cuda", dtype=torch.bfloat16, enabled=os.environ["ICL_PRECISION"]=="BF16"):')
        replace('            for i, name in enumerate(keys):\n                sl = slice(i*n, (i+1)*n)',
                '            for i, name in enumerate(keys):\n                if path(name).exists():\n                    continue\n                sl = slice(i*n, (i+1)*n)')
        replace('zero_action_placeholder=masked_actions(name))','''zero_action_placeholder=masked_actions(name),
                          inference_gpu=torch.cuda.get_device_name(0), inference_precision=os.environ["ICL_PRECISION"])
                snapshot = Path(os.environ["ICL_TRIAL_DIR"]) / path(name).relative_to(ROOT/"evaluation")
                snapshot.parent.mkdir(parents=True,exist_ok=True)
                tmp=snapshot.with_suffix(".tmp")
                shutil.copyfile(path(name),tmp)
                tmp.replace(snapshot)''')
    if name=="approach_report":
        replace('"jimmy": "State PPO"', '"jimmy": "Jimmy state PPO (5 s teacher)"')
        replace('title = "Stopping at first alignment changes the result"', 'title = "Earlier state student · One demonstration in 20 parts"')
        replace('Each point uses {counts[0]} runs on Q1–Q3 and {counts[1]} runs on Q4. The original 15 s demo gave {full:.1f}% final success on this same Q1–Q3 subset.', 'Trials per point · Q1–Q3 {counts[0]} · Q4 {counts[1]}. Full-episode success on the Q1–Q3 subset was {full:.1f}%.')
        replace('Only assignments with a visible first alignment are included. Each fraction covers part of the teacher’s approach, typically about 2 s in total.', 'This student trained on full episodes. The curves use only demos with an observed first alignment.')
        replace('Both curves stop at first alignment. The growing prompt adds a pair at each step. The fixed prompt resamples the same time span.', 'Each step adds a pair to the growing prompt. The fixed version resamples the same time span.')
        src=part(src,"def exposure(","def source_pairs(")
        src=part(src,"def controls_page(","def curves_page(")
        src=src[:src.index("def twelve_slots(")]
        replace('tag = "15 s PPO follow-up"','tag = "Three matched students" if counts[0]==720 else "Preliminary · seed 11"')
        replace('note = f"Each student has {counts[0]} trials per point on Q1–Q3 and {counts[1]} on Q4, with 20 independent starts per target across 3 model seeds."',
                'note = f"Each student has {counts[0]} trials per point on Q1–Q3 and {counts[1]} on Q4. Each target has 20 independent starts per seed."')
        replace('Each teacher starts from the same demo reset and follows its own path. These frozen students trained on separate one-second nudges.',
                'Teachers start at the same pose. Students trained on one-second nudges.')
        replace('Each step appends one observation and action pair. At 20/20 the student sees the reset and all 20 samples through first alignment.',
                'Each step adds one observation and action pair. At 20/20 the student sees the full approach to first alignment.')
        replace('Every nonempty prompt uses 12 pairs sampled evenly over the visible portion. Short prefixes can repeat observations.',
                'Each prompt uses 12 pairs sampled evenly over the visible portion. Short prefixes can repeat observations.')
    return src

def bundle():
    def code(z,name,source):
        compile(source,name,'exec')
        assert "/clifford-data/home" not in source
        z.writestr("lib/"+name+".py",source)
    with zipfile.ZipFile(BUNDLE,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for n in ("model_training","fair_train","collect","protocol","fair_design","approach_data","approach_eval","approach_report"):
            code(z,n,transform(n))
        code(z,"continuous_run",(NB/"continuous_run.py").read_text())
        code(z,"task",(EXP/"task.py").read_text())
        code(z,"icl_model",(EXP.parent/"icl_model.py").read_text())
        state=Path(".local/vargoal/state_rl")
        code(z,"pusht_vargoal",(state/"pusht_vargoal.py").read_text())
        z.write(state/"assets/tip_start_qpos.npz","lib/assets/tip_start_qpos.npz")
        z.write(OUT/"three-student-manifest.json","manifest.json")
        hosted=(NB/"hosted.py").read_text().split("class Experiment:")[0]
        hosted=part(hosted,'    dest = root / FAIR / LOCAL / "ppo.py"', '    for file, lib, vk in')
        code(z,"hosted",hosted)
    print(BUNDLE,sha(BUNDLE))

def notebook():
    path=NOTEBOOK
    files=[BUNDLE,OUT/"three-student-inputs.zip"]+[OUT/f"{src}-{seed}.zip" for src in (*ARMS,"historical") for seed in SEEDS]
    sums=json.dumps({p.name:sha(p) for p in files},indent=4)
    template=(NB/"three_students.txt").read_text()
    cells=[]
    for i,part in enumerate(template.strip().split("\n%%\n")):
        md=part.startswith("#MD\n")
        src=part.removeprefix("#MD\n").replace("ZIP_HASHES",sums).replace("INPUT_FOLDER",FOLDER).strip()+"\n"
        obj=dict(id=f"continuous-{i:02d}",cell_type="markdown" if md else "code",metadata={},source=src.splitlines(True))
        if not md:
            compile(src,obj["id"],"exec")
            obj.update(execution_count=None,outputs=[])
        cells.append(obj)
    package=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={
        "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
        "language_info":{"name":"python"},"accelerator":"GPU","colab":{"name":path.name,"gpuType":"L4","provenance":[]}})
    path.write_text(json.dumps(package,indent=1,ensure_ascii=False)+"\n")
    print(path,sha(path))

if __name__=="__main__":
    bundle()
    notebook()
