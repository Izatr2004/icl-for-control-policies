"""Publish the validation-selected checkpoint and held-out scores for each teacher."""
import json
import time
from pathlib import Path

from demos import ROOT


def update():
    table={}
    for mode in ("state","camera"):
        for track, families in (("ppo",("ppo",)), ("bc",("bc","bc-chunk"))):
            candidates=[]
            finished=[]
            for family in families:
                path=ROOT/f"{family}-{mode}"/"evaluation.json"
                if not path.is_file():
                    continue
                report=json.loads(path.read_text())
                val=next(item for item in report["validation"] if item["checkpoint"]==report["selected"])
                test=report["test"]
                finished.append(family)
                candidates.append((val["finished"],val["reached"],val["mean_end_overlap"],dict(
                    family=family,checkpoint=str(path.parent/report["selected"]),
                    validation_episodes=val["episodes"],validation_finishes=val["finished"],
                    test_episodes=test["episodes"],test_reached=test["reached"],test_finished=test["finished"])))
            scored=max(candidates,key=lambda c:c[:3])[-1] if candidates else None
            table[f"{track}-{mode}"]=dict(complete=len(finished)==len(families),evaluated=finished,selected=scored)
            if (ROOT/f"{track}-{mode}"/"stopped").is_file():
                table[f"{track}-{mode}"]["status"]="stopped"
    tmp=ROOT/"results.tmp"
    tmp.write_text(json.dumps(table,indent=2)+"\n")
    tmp.replace(ROOT/"results.json")
    return all(row["complete"] or row.get("status")=="stopped" for row in table.values())


if __name__=="__main__":
    while not update():
        time.sleep(45)
