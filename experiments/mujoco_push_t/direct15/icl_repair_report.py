"""Verify paired query seeds and summarize the completed direct state-BC student experiments."""
import json
from pathlib import Path


BASE=Path("runs/mujoco-pusht/direct15/teacher-icl")
STUDENT=BASE/"student/direct-state-bc-1024"
DATA=BASE/"data/direct-state-bc-1024"
CONDITIONS=("correct","wrong","none")


def read(path):
    return json.loads(path.read_text())


def verified(path,expected):
    result=read(path)
    totals={}
    for c in CONDITIONS:
        rows=[r for r in result["rows"] if r["condition"]==c]
        if len(rows)!=len(expected) or {r["seed"] for r in rows}!=expected:
            raise ValueError(f"Unpaired episodes in {path} ({c})")
        count=sum(r["finished"] for r in rows)
        if "summary" in result and result["summary"][c]["finished"]!=count:
            raise ValueError(f"Incorrect summary in {path}")
        totals[c]=count
    return totals


def cells(totals):
    return " / ".join(str(totals[k]) for k in CONDITIONS)


def main():
    fresh=("fresh-in","fresh-q4")
    original=("test-in","test-q4")
    fresh_truth={split:read(STUDENT/"confirmation"/f"{split}.json") for split in fresh}
    old_truth={split:read(DATA/f"{split}-teacher-ceiling.json") for split in original}
    fresh_seeds={s:{r["seed"] for r in fresh_truth[s]["rows"] if r["condition"]=="correct"} for s in fresh}
    declared={s:{2_040_000_003+10_000*q+100*i for q in quadrants for i in range(n)}
              for s,quadrants,n in (("fresh-in",(1,2,3),8),("fresh-q4",(4,),24))}
    if fresh_seeds!=declared:raise ValueError("Fresh seeds differ from the declared confirmation design")
    old_seeds={s:{r["seed"] for r in old_truth[s]["rows"]} for s in original}
    if any(len(x)!=24 for x in fresh_seeds.values()) or any(len(x)!=12 for x in old_seeds.values()):
        raise ValueError("Unexpected cohort sizes")
    if len(set.union(*fresh_seeds.values(),*old_seeds.values()))!=72:
        raise ValueError("Some cohort seeds overlap")
    parent=read(STUDENT/"confirmation/selected.json")
    primary=Path(parent["path"])
    update=int(primary.stem.split("-")[-1])
    log_name={"context-motor-chunks":"chunks.log","context-motor-corrections":"recovery.log"}[primary.parent.name]
    trajectory_counts={int(fields[3]) for line in (BASE/log_name).read_text().splitlines()
        if len(fields:=line.split())==4 and fields[0]==str(update) and fields[1] in ("cpu","cuda") and fields[3].isdigit()}
    if len(trajectory_counts)!=1:raise ValueError("Cannot verify the selected checkpoint's training cohort")
    training_count=trajectory_counts.pop()
    train=read(DATA/"extra-train/audit-4.json")
    recover=read(DATA/"corrective-train/audit.json")
    lines=["# MuJoCo Push-T state-BC student repair","",
        "The frozen state-BC teacher supplies every expert command. Training goals are in Q1–Q3. Each evaluation "
        "query has a randomized physical start and a hidden goal. A finish requires at least 90% T overlap "
        "at the 15-second deadline after 150 direct XY/lift decisions.","",
        "## Fresh paired goals","",
        "Each cell lists finishes with correct / wrong-goal / empty demonstrations on the same 24 starts. "
        "The wrong goal comes from the same quadrant. The teacher sees the true goal.","",
        "| Student | Q1–Q3 | Q4 |","|---|---:|---:|"]
    arms=(
        ("Original direct GPT",STUDENT/"pilot/confirmation"),
        ("Primary one-action neural student, selected on validation",STUDENT/"confirmation"),
        ("Frozen demonstration encoder with retrained neural motor",STUDENT/"context-motor-refit/confirmation"),
        ("Neural motor with parametric contact-position readout",STUDENT/"context-contact-readout/confirmation"),
        ("Demonstration transformer with separately fitted retrieval motor",STUDENT/"context-encoder-motor-memory/confirmation"),
    )
    for name,folder in arms:
        counts=[]
        for split in fresh:
            f=folder/f"{split}.json"
            if read(f)["teacher_finished"]!=fresh_truth[split]["teacher_finished"]:raise ValueError("Inconsistent teacher ceiling")
            counts.append(cells(verified(f,fresh_seeds[split])))
        lines.append(f"| {name} | {counts[0]} | {counts[1]} |")
    neural_contact=sum(fresh_truth[s]["summary"]["correct"]["contact"] for s in fresh)
    neural_reach=sum(fresh_truth[s]["summary"]["correct"]["reached"] for s in fresh)
    baseline_contact=sum(read(STUDENT/"pilot/confirmation"/f"{s}.json")["summary"]["correct"]["contact"] for s in fresh)
    lines+=["",f"The true-goal teacher finished {fresh_truth[fresh[0]]['teacher_finished']}/24 in Q1–Q3 and "
            f"{fresh_truth[fresh[1]]['teacher_finished']}/24 in Q4. The primary selection was "
            f"`{primary.parent.name}/{primary.name}` with {parent['validation_finishes']}/12 validation finishes. "
            f"Its training stage had {training_count:,} trajectories. "
            "The other architectures are reported as individual experiments.","",
            f"Under correct demonstrations the original GPT contacted the T on {baseline_contact}/48 starts. "
            f"The selected neural student contacted it on {neural_contact}/48 and reached 90% overlap during {neural_reach}/48. "
            "It estimates the destination from two demonstrations, learns six future motor commands, and chooses a new "
            "command from its current observation every 100 ms.",""]
    for split,label in zip(fresh,("Q1–Q3","Q4")):
        pairing=fresh_truth[split]["paired"]
        lines.append(f"On {label} the primary student had {pairing['wrong']['correct_only']} correct-only and "
                     f"{pairing['wrong']['control_only']} wrong-only finishes. Against empty demonstrations there were "
                     f"{pairing['none']['correct_only']} correct-only and {pairing['none']['control_only']} empty-only finishes.")
    lines+=["","## Original paired test goals","",
            "Each cell lists correct / wrong-goal / empty finishes on 12 starts.","",
            "| Student | Q1–Q3 | Q4 |","|---|---:|---:|"]
    old_arms=(("Original direct GPT","pilot",""),("Same GPT with transition-balanced training","transition-balanced",""),
              ("Clean motor transformer, one action","context-motor-chunks","-one"),
              ("Clean motor transformer, three actions","context-motor-chunks",""),
              ("Motor transformer with recovery labels","context-motor-corrections",""),
              ("Frozen encoder with retrained neural motor","context-motor-refit",""),
              ("Parametric contact-position readout","context-contact-readout",""),
              ("Transformer encoder with retrieval motor","context-encoder-motor-memory",""))
    for label,folder,suffix in old_arms:
        counts=[cells(verified(STUDENT/folder/f"{s}{suffix}.json",old_seeds[s])) for s in original]
        lines.append(f"| {label} | {counts[0]} | {counts[1]} |")
    lines+=["",f"The teacher finished {old_truth[original[0]]['finished']}/12 and {old_truth[original[1]]['finished']}/12 on these queries.","",
            "## Data and verification","",
            f"The clean set contains {train['trajectories']:,} distinct trajectories and {train['commands']:,} executed "
            f"commands over {train['goals']} training goals. The recovery set supplies {recover['teacher_commands']:,} additional "
            f"expert commands. Its {recover['student_prefix_commands']:,} student commands are excluded as imitation targets. "
            f"The teacher finished {recover['below_threshold_then_finished']} of the {recover['below_threshold_at_handoff']} "
            "recoveries that were below threshold when it took control.","",
            "Changing only the scorer's goal after fixing the physical reset and demonstrations gave 150 identical "
            "student observations, commands, and simulator states. [Goal-visibility audit](context-motor-chunks/goal-visibility-audit.json)",""]
    clip=STUDENT/"confirmation/successful-q4.json"
    video_label="validation-selected neural student"
    if not clip.exists():
        clip=STUDENT/"context-motor-refit/confirmation/successful-q4.json"
        video_label="frozen-encoder neural student"
    if clip.exists():
        video=read(clip)
        base=clip.with_suffix("").relative_to(STUDENT)
        lines+=["## Verified Q4 example","",
                f"The {video_label} finished this query at {video['final_overlap']:.1%} overlap. "
                f"The model finished {video['total_correct_prompt_finishes']}/{video['cohort_size']} Q4 trials with correct demonstrations. "
                "Replaying its recorded commands reproduced the original physics trajectory. "
                f"[15-second replay]({base}.mp4) · [Recorded observations and actions]({base}.npz)",""]
    output=STUDENT/"repair-results.md"
    tmp=output.with_suffix(".tmp")
    tmp.write_text("\n".join(lines));tmp.replace(output)
    print(output)


if __name__=="__main__":main()
