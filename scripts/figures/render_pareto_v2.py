"""Figure Pareto mise a jour (Partie C) : 5 configurations, incluant
CONFIG-A-CONSERVATIVE, reutilisant les points deja calcules (aucune
nouvelle inference) :
- baseline@0.25/0.50/0.75 et CONFIG-A : depuis
  docs/definitive_comparison_q2_raw.json (calcul point, deja etabli)
- CONFIG-A-CONSERVATIVE : depuis data/conservative_metrics.json
  (point_estimates, meme methode de calcul que les autres pour rester
  comparable)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
DEFINITIVE_JSON = VIDEO_TEMPORAL_ROOT / "docs" / "definitive_comparison_q2_raw.json"
CONSERVATIVE_JSON = VIDEO_TEMPORAL_ROOT / "data" / "conservative_metrics.json"
OUT_FIG = VIDEO_TEMPORAL_ROOT / "figures" / "tradeoff_curve_v2.png"
OUT_MD_APPEND = VIDEO_TEMPORAL_ROOT / "docs" / "pareto_v2_raw.json"


def main():
    definitive = json.loads(DEFINITIVE_JSON.read_text())
    conservative = json.loads(CONSERVATIVE_JSON.read_text())

    configs = {}
    for name in ["baseline@0.1", "baseline@0.25", "baseline@0.5", "baseline@0.75",
                 "pipeline CONFIG-A (baseline@0.25+classifier)"]:
        c = definitive["configs"][name]
        configs[name] = {"mean_fpr": c["mean_fpr"], "recall": c["recall"]}

    cons_fpr_by_cat = conservative["point_estimates"]["fpr_by_category"]
    cons_mean_fpr = float(np.mean([cons_fpr_by_cat[cat]["0.25"] for cat in cons_fpr_by_cat]))
    configs["pipeline CONFIG-A-CONSERVATIVE (bypass>=0.75)"] = {
        "mean_fpr": cons_mean_fpr,
        "recall": conservative["point_estimates"]["recall"],
    }

    # Recompute Pareto front over these 5 (+ baseline@0.1, 6 total, matching prior convention)
    names = list(configs.keys())
    pareto_front = [n for n in names if not any(
        configs[other]["mean_fpr"] <= configs[n]["mean_fpr"] and configs[other]["recall"] >= configs[n]["recall"] and
        (configs[other]["mean_fpr"] < configs[n]["mean_fpr"] or configs[other]["recall"] > configs[n]["recall"])
        for other in names if other != n
    )]
    print("Configs:")
    for n in names:
        print(f"  {n}: mean_fpr={configs[n]['mean_fpr']*100:.3f}% recall={configs[n]['recall']:.4f} "
              f"{'[PARETO]' if n in pareto_front else ''}")

    fig, ax = plt.subplots(figsize=(9.5, 7))
    markers = {
        "baseline@0.1": "o", "baseline@0.25": "o", "baseline@0.5": "o", "baseline@0.75": "o",
        "pipeline CONFIG-A (baseline@0.25+classifier)": "*",
        "pipeline CONFIG-A-CONSERVATIVE (bypass>=0.75)": "D",
    }
    colors_map = {
        "baseline@0.1": "#aaaaaa", "baseline@0.25": "#777777", "baseline@0.5": "#444444", "baseline@0.75": "#111111",
        "pipeline CONFIG-A (baseline@0.25+classifier)": "#DD8452",
        "pipeline CONFIG-A-CONSERVATIVE (bypass>=0.75)": "#4C72B0",
    }
    for name, cfg in configs.items():
        marker = markers.get(name, "s")
        color = colors_map.get(name, "black")
        on_pareto = name in pareto_front
        size = 280 if on_pareto else 150
        edge = "gold" if on_pareto else "black"
        ax.scatter(cfg["recall"], cfg["mean_fpr"] * 100, s=size, marker=marker, color=color,
                   edgecolor=edge, linewidth=2.2 if on_pareto else 1, label=name,
                   zorder=3 if on_pareto else 2)

    ax.set_xlabel("Recall global")
    ax.set_ylabel("FP-R moyen (4 categories, %)")
    ax.set_title("Front de Pareto v2 : baseline seuille vs CONFIG-A vs CONFIG-A-CONSERVATIVE\n(bord dore = non dominee)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure: {OUT_FIG}")

    OUT_MD_APPEND.write_text(json.dumps({"configs": configs, "pareto_front": pareto_front}, indent=2))
    print(f"Raw data: {OUT_MD_APPEND}")


if __name__ == "__main__":
    main()
