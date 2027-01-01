"""CLI entrypoint to run Task 6 Content Success Analytics Engine and save artifacts."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.engine import run_pipeline

if __name__ == "__main__":
    report = run_pipeline(verbose=True)
    print("\n=== Task 6 Complete ===")
    print("Best Model By Track:")
    print(json.dumps(report["best_model_by_track"], indent=2))
    for track_name, tr in report["tracks"].items():
        print(f"\nLeaderboard — {track_name} (n={tr['n_samples']}, pos_rate={tr['positive_rate']:.3f}):")
        for row in tr["leaderboard"]:
            print(
                f"  {row['model_name']:22s} | ROC-AUC={row['roc_auc']:.4f} | "
                f"PR-AUC={row['pr_auc']:.4f} | F1={row['f1']:.4f} | "
                f"Brier={row['brier_score']:.4f} | CV_AUC={row['cv_roc_auc_mean']:.4f}"
            )
    print(f"\nGenerated {len(report['business_intelligence']['insights'])} Automated Business Insights.")
