"""Independent prompt boundary tests on the actual frozen demonstration banks."""
import numpy as np
import approach_eval as ae
import approach_report as ar
from clock_eval import (CLOCK, SOURCES, SPLITS, ROOT, TIMES, NEW, design, matched_demos,
                        prompts, digest, batches, SEEDS)


def check():
    checks = []
    for region in SPLITS:
        _, query = design(region)
        ids = query["goal_index"]
        for source in SOURCES:
            demo = matched_demos(source, region)
            spec, hit, valid = prompts(demo)
            # Form the controls with the unchanged standardized sampler.
            controls = ae.prompts(demo["overlap"], False)[0]
            assert spec["zero"].shape == (12,0)
            assert ae.prepare_context(None, None, None, "zero", spec["zero"], False)[0] is None
            assert digest(demo, ids, spec[CLOCK[20]]) == digest(demo, ids, controls["original"])
            assert digest(demo, ids, spec["prefix-20"]) == digest(demo, ids, controls["complete"])
            assert len(set(digest(demo,ids,spec[key]) for key in CLOCK)) == 13
            for scheme in ("clock","prefix","fixed"):
                for k in range(21):
                    key = CLOCK[k] if scheme=="clock" else (f"{scheme}-{k:02d}" if k else "zero")
                    if scheme == "clock":
                        last = np.full(12, 15*k-1)
                        assert np.array_equal(spec[key][0], TIMES[TIMES < 15*k])
                    else:
                        # The original approach runner stores a masked-out placeholder on a miss.
                        last = np.where(valid,hit,299)*k//20 if k else np.full(12,-1)
                    # Replace every still-hidden observation, pixel and teacher command.
                    # Keep the teacher's first-hit times fixed as the evaluation design requires.
                    changed = demo.copy()
                    for field in ("obs","action","rgb"):
                        if field in demo:
                            values = changed[field] = demo[field].copy()
                            for i,t in enumerate(last):
                                values[i,t+1:] = 255 if field=="rgb" else np.nan
                    expected = digest(demo,ids,spec[key])
                    altered = digest(changed,ids,spec[key])
                    assert expected == altered
                    checks.append(dict(student=source,region=region,scheme=scheme,k=k,
                                       condition=key,original=expected,after_replacing_future=altered))
        for camera in (True,False):
            work = sum(batches(region,camera),[])
            assert len(work)==len(set(work)) and all(item[-1] in NEW for item in work)
    ar.csv_file(ROOT/"future_checks.csv",checks)
    print(len(checks),"prompt checks passed")


if __name__ == "__main__":
    check()
