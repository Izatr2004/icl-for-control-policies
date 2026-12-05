"""Bundle the verified state BC parameters and paired held-out score for use in the ICL checkout."""
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from benchmark import write
from qualify_memory_bc import digest


def main():
    root = Path("runs/mujoco-pusht/direct15")
    folder = root / "intent-bc"
    manifest = folder / "frozen-1024.json"
    spec = json.loads(manifest.read_text())
    scores = folder / "independent-1024.json"
    result = json.loads(scores.read_text())
    source = root / "script-independent-intent.json"
    ref = json.loads(source.read_text())
    base = spec["independent_base"]
    expected = {base + 10000*q + i for q in range(1, 5) for i in range(10)}
    for report in (result, ref):
        if len(report["rows"]) != 40 or {r["seed"] for r in report["rows"]} != expected:
            raise RuntimeError("Incomplete or mismatched independent tests")
    if result["manifest_sha256"] != digest(manifest):
        raise RuntimeError("Score does not belong to the frozen teacher")
    paths = {**spec["source_files"], **spec["demonstrations"]}
    if len(spec["demonstrations"]) != 1024 or any(digest(Path(p)) != h for p,h in paths.items()):
        raise RuntimeError("Frozen training data or actor source changed")
    certificate = folder / "qualification-1024.json"
    def summarize(rows):
        return {key: sum(r[key] for r in rows) for key in ("reached", "finished")}
    actor = summarize(result["rows"])
    write(certificate, dict(method=spec["method"], independent_episodes=len(expected), actor=actor, script=summarize(ref["rows"]),
                            passed=actor["finished"] >= spec["strong_finishes"], criterion=spec["strong_finishes"],
                            by_quadrant={q:summarize([r for r in result["rows"] if r["quadrant"] == q]) for q in range(1,5)},
                            manifest_sha256=digest(manifest), scores_sha256=digest(scores), script_sha256=digest(source)))
    paired = folder / "paired-1024-on-scale-cohort.json"
    scale_script = root / "script-independent-intent-scale.json"
    extra = []
    if paired.exists() and scale_script.exists():
        followup = json.loads(paired.read_text())
        followup_script = json.loads(scale_script.read_text())
        second = {1_347_000_000 + 10000*q + i for q in range(1,5) for i in range(10)}
        for report in (followup, followup_script):
            if len(report["rows"]) != 40 or {r["seed"] for r in report["rows"]} != second:
                raise RuntimeError("Second independent cohort incomplete")
        if followup["manifest_sha256"] != digest(manifest) or second & expected:
            raise RuntimeError("Second evaluation must use the identical frozen actor on fresh seeds")
        combined = folder / "independent-80-summary.json"
        write(combined, dict(episodes=80, checkpoint_sha256=digest(manifest),
                             actor=summarize(result["rows"]+followup["rows"]),
                             script=summarize(ref["rows"]+followup_script["rows"]),
                             first=dict(actor=actor, script=summarize(ref["rows"])),
                             second=dict(actor=summarize(followup["rows"]), script=summarize(followup_script["rows"]))))
        extra = [paired, scale_script, combined]
    archive = folder / "state-bc-1024.zip"
    temporary = archive.with_suffix(".partial")
    helpers = [Path("experiments/mujoco_push_t/direct15") / f for f in ("validate_intent.py", "qualify_memory_bc.py")]
    with ZipFile(temporary, "w", compression=ZIP_STORED) as bundle:
        for f in [manifest, scores, source, certificate, *extra, *helpers, *map(Path, paths)]:
            bundle.write(f)
    with ZipFile(temporary) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("Artifact checksum validation failed")
    temporary.replace(archive)
    print(f"{archive} ({archive.stat().st_size:,} bytes), sha256 {digest(archive)}")


if __name__ == "__main__":
    main()
