"""Portable Run B notebook with exact paired resets and archived comparison results."""
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import tarfile
import numpy as np

EXP = Path("experiments/maniskill_15s")
LIB = EXP/"context_curve"
NB = EXP/"notebook"
D = Path("runs/maniskill-fair-curve20")
A = Path("runs/maniskill-continuous-approach")
LOCAL = D/"jimmy-15s-b-reproduction"
OUT = Path("runs/maniskill-run-b-notebook/PushT_RunB_15s.ipynb")
ACTOR_HASH = "c2cbb74298005a8d401ad962abc401faa0e7bd73e22b348c3886a6286898b15f"


def code(name):
    text=(LIB/(name+".py")).read_text()
    def replace(old,new):
        nonlocal text
        assert old in text,old
        text=text.replace(old,new)
    if name in ("fair_train","fair_eval","approach_eval"):
        for old in ('torch.autocast("cuda",dtype=torch.bfloat16)', 'torch.autocast("cuda", dtype=torch.bfloat16)'):
            text=text.replace(old,'torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.get_device_capability()[0] >= 8)')
    if name=="fair_train":
        replace('weights_only=False','weights_only=True')
    if name=="jimmy_15s_teacher":
        replace('previous = state_actor(JIMMY.read_bytes(), "cpu")',
                'state = actor.state_dict()\n        digest_actor = hashlib.sha256(b"".join(state[k].contiguous().numpy().tobytes() for k in sorted(state))).hexdigest()')
        replace('if all(torch.equal(a, b) for a, b in zip(actor.parameters(), previous.parameters())):', f'if digest_actor == "{ACTOR_HASH}":')
    if name=="fair_report":
        camera=json.loads((D/"report/protocol_and_training.json").read_text())
        sha=camera["checkpoint_sha256"][camera["checkpoint_camera_ppo"]]
        replace('checkpoint_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (state_weights,CAMERA_CHECKPOINT)},',
                'checkpoint_sha256={str(state_weights):hashlib.sha256(state_weights.read_bytes()).hexdigest(), str(CAMERA_CHECKPOINT):"'+sha+'"},\n               notebook_runtime=json.loads(Path("runtime.json").read_text()),')
        replace('import csv','import csv\nfrom pathlib import Path')
        replace('a separate Clifford reproduction','a separate notebook reproduction')
        replace('md=["# Matched one-second context on ManiSkill Push-T","",',
                '''md=["# Matched one-second context on ManiSkill Push-T","",
        "The notebook measured the state student. Camera and script results are archived Clifford measurements on the same test starts. State student precision was " + json.loads(Path("runtime.json").read_text())["icl_precision"] + ". The comparison students used BF16.","",''')
    if name=="reproduce_jimmy":
        replace("Clifford reproduction","Hosted notebook reproduction")
        replace('assert ckpt.parent == RUN and any(row["checkpoint"] == str(ckpt) for row in val)',
                'assert any(row["checkpoint"] == str(ckpt) for row in val)\n    ckpt = RUN / ckpt.name')
    if name=="approach_report":
        replace('detail = "Each teacher starts from the same demo reset and follows its own path. These frozen students trained on separate one-second nudges."',
                'detail = "The state student trained on one-second nudges. This follow-up tests one continuous demonstration."')
    compile(text,name+".py","exec")
    return text.encode()


def bundle():
    data={}
    def add(p, path=None):
        data[str(path or p)]=Path(p).read_bytes()
    def limited(p,keys,clip=False):
        with np.load(p, allow_pickle=False) as z:
            a={k:z[k] for k in keys}
            if clip:
                a["obs"]=z["obs"][:,[0,-1]]
        blob=io.BytesIO()
        np.savez(blob,**a)
        data[str(p)]=blob.getvalue()
    for name in ("protocol","fair_design","fair_data","fair_train","fair_eval","fair_report","model_training",
                 "collect","evaluate","approach_data","approach_eval","approach_report","approach_state_report",
                 "jimmy_15s_teacher","watch_jimmy_branch","reproduce_jimmy"):
        data[f"lib/{name}.py"]=code(name)
    add(NB/"hosted.py","lib/hosted.py")
    add(EXP/"task.py","lib/task.py")
    add("experiments/icl_model.py","lib/icl_model.py")
    for rel in ("pusht_vargoal.py","pusht_state_ppo.py","assets/tip_start_qpos.npz"):
        add(Path(".local/vargoal/state_rl")/rel,"lib/"+rel)
    protocol=json.loads((LOCAL/"protocol.json").read_text())
    protocol["origin"]="Hosted notebook reproduction"
    protocol["evaluation_args"][2]="runs/vargoal_state_seed1_100M"
    protocol["evaluation_args"][-1]="eval"
    protocol["reference_packages"]=protocol.pop("packages")
    data[str(LOCAL/"protocol.json")]=json.dumps(protocol,indent=2).encode()
    for f,sha in protocol["file_sha256"].items():
        if f=="ppo.py":
            continue
        path=LOCAL/"state_rl"/f
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        add(path)
    for key in ("design.json","camera_goal_mask_audit.json"):
        add(D/key)
    for f in sorted((D/"design").glob("*/*.npz")):
        add(f)
    for split,count in (("train",60),("val",9)):
        for i in range(count):
            add(Path("runs/maniskill-context20/data/starts")/split/f"g{i:03d}.npz")
    for name in ("support_counts.json","selected.json","all_support_counts.json"):
        add(A/name)
    for f in sorted((A/"demos/starts").glob("*/*.npz")):
        add(f)
    for source in ("script","camera"):
        for seed in (11,29,47):
            add(D/"models"/source/f"seed-{seed}"/"config.json")
            for split in ("id","q4"):
                files=sorted((D/"evaluation"/source/f"seed-{seed}"/split).glob("*.npz"))
                assert len(files)==24
                for f in files:
                    limited(f,("goal_index","query_seed","support_goal_index","support_waypoints",
                              "query_state_sha256","reset_max_error","start_m","finish_m","reached","finished"))
        for split in ("id","q4"):
            for i in range(12):
                p=Path(source)/split/f"g{i:03d}.npz"
                limited(D/"query"/p,("seed","final_obs","reached","finished","physical_start_sha256"))
                limited(D/"clips"/p,("seed","final_obs","reached","physical_start_sha256"),True)
    raw=io.BytesIO()
    with tarfile.open(fileobj=raw,mode="w") as tar:
        for name, payload in sorted(data.items()):
            assert not name.startswith("/") and ".." not in name.split("/")
            assert b"/clifford-data/home" not in payload,name
            info=tarfile.TarInfo(name)
            info.size=len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return lzma.compress(raw.getvalue(),preset=4),len(data)


def make():
    packed,count=bundle()
    text=base64.b64encode(packed).decode()
    parts=(NB/"cells.txt").read_text().strip().split("\n%%\n")
    cells=[]
    for i,part in enumerate(parts):
        md=part.startswith("#MD\n")
        content=part.removeprefix("#MD\n").strip()+"\n"
        if "EMBEDDED_PAYLOAD" in content:
            content=content.replace("EMBEDDED_PAYLOAD",'\n'.join(text[i:i+3000] for i in range(0,len(text),3000)))
            content=content.replace("CHECKSUM",hashlib.sha256(packed).hexdigest()).replace("FILE_COUNT",str(count))
        row=dict(cell_type="markdown" if md else "code",metadata={},id=f"push-t-{i:02d}",source=content.splitlines(True))
        if not md:
            compile(content, row["id"],"exec")
            row.update(execution_count=None,outputs=[])
            row["metadata"]["cellView"]="form"
        cells.append(row)
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
        kernelspec=dict(display_name="Python 3",language="python",name="python3"),
        language_info={"name":"python"},accelerator="GPU",
        colab=dict(name=OUT.name,provenance=[]),kaggle=dict(accelerator="gpu",isInternetEnabled=True)))
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n")
    print(OUT,count,"embedded files,",OUT.stat().st_size,"bytes")


if __name__=="__main__":
    make()
