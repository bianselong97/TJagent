"""Compare the two archived releases on paired clips and the fusion evaluation split."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from perception.audio.versions import VERSIONS
from perception.fusion.ablation import audio_pool, visual_pool
from perception.paths import PROCESSED_DIR, SEED


def summarize(frame):
    y = frame.label.eq("anomaly")
    tn, fp, fn, tp = confusion_matrix(y, frame.score >= .5, labels=[False, True]).ravel()
    auc, pauc = np.mean([
        [roc_auc_score(g.label.eq("anomaly"), g.error, max_fpr=limit) for limit in (1.0, .1)]
        for _, g in frame.groupby("machine_id")
    ], axis=0)
    return dict(n=len(frame), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(frame),
                recall=tp/(tp+fn), fpr=fp/(fp+tn), macro_auc=auc, macro_pauc=pauc)


def main():
    # The fusion split consumes one shared RNG stream, visual first.
    rng = np.random.default_rng(SEED)
    visual_pool(rng)
    held_out = audio_pool(rng).half.eq("eval").to_numpy()
    keys = ["file", "machine_id", "label"]
    active = pd.read_csv(PROCESSED_DIR / "audio/test_scores.csv", dtype={"machine_id": str})
    results = []
    for version in ("v1", "v2"):
        path = VERSIONS / version / "data/processed/audio/test_scores.csv"
        frame = pd.read_csv(path, dtype={"machine_id": str})
        if not frame.file.is_unique or not frame[keys].equals(active[keys]):
            raise ValueError("Unpaired evaluation clips")
        for split, subset in [("eval", frame[held_out]), ("full", frame)]:
            results.append(dict(version=version, split=split, machine="all", **summarize(subset)))
            for machine, group in subset.groupby("machine_id"):
                results.append(dict(version=version, split=split, machine=machine, **summarize(group)))
    report = pd.DataFrame(results)
    report.to_csv(VERSIONS / "comparison.csv", index=False, float_format="%.6f")
    print(report[report.machine == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
