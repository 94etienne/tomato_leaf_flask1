"""Evaluate screening decisions using user-labelled, independent tomato and non-tomato photos.

Expected directory:
    validation/tomato_leaf/*.jpg
    validation/not_tomato_leaf/*.jpg

Use --suggest on calibration data only; evaluate the chosen margins later on a
different hold-out folder. This script does not modify the production defaults.
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import TomatoLeafGuard, decode_image, RejectedInput
import settings

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--suggest",action="store_true",help="Search margin pairs on a calibration set only.")
    p.add_argument("--max-false-accept",type=float,default=.05)
    p.add_argument("--output",type=Path,default=Path("guard_evaluation.csv"))
    args=p.parse_args()
    if not 0 <= args.max_false_accept <= 1:
        p.error("--max-false-accept must be between 0 and 1")
    guard=TomatoLeafGuard()
    rows=[]
    for label in ("tomato_leaf","not_tomato_leaf"):
        folder=args.dataset/label
        if not folder.is_dir():
            p.error(f"Missing {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}:
                continue
            try:
                img=decode_image(path.read_bytes())
                leaf,tomato=guard.scores(img)
                rows.append({"path":str(path),"actual":label,"leaf_margin":leaf,"tomato_margin":tomato,"format_rejected":False})
            except RejectedInput:
                rows.append({"path":str(path),"actual":label,"leaf_margin":float("-inf"),"tomato_margin":float("-inf"),"format_rejected":True})
    if not rows or any(not any(r["actual"]==c for r in rows) for c in ("tomato_leaf","not_tomato_leaf")):
        p.error("Provide labelled images in both folders.")
    y=np.array([r["actual"]=="tomato_leaf" for r in rows])
    leaf=np.array([r["leaf_margin"] for r in rows])
    tomato=np.array([r["tomato_margin"] for r in rows])
    print(f"Examples: {y.sum()} positive, {(~y).sum()} negative")
    if min(y.sum(),(~y).sum())<50:
        print("WARNING: small screening evaluation; include diverse independent examples.")
    def metrics(a,b):
        pred=(leaf>=a)&(tomato>=b)
        return float(pred[y].mean()), float(pred[~y].mean()), pred
    a,b=settings.LEAF_MARGIN,settings.TOMATO_MARGIN
    if args.suggest:
        candidates=[]
        # Include fixed conservative values and observed margins. Never use hold-out results for this search.
        la=np.unique(np.r_[np.linspace(-2,12,29),a])
        ta=np.unique(np.r_[np.linspace(-2,12,29),b])
        for ai in la:
            for bi in ta:
                tpr,far,_=metrics(ai,bi)
                if far<=args.max_false_accept:
                    candidates.append((tpr,-far,float(ai),float(bi)))
        if not candidates:
            print("No tested thresholds satisfy your false acceptance target.")
        else:
            tpr,neg_far,a,b=max(candidates)
            print("Suggested calibration-only margins:",a,b)
            print("Set LEAF_MARGIN and TOMATO_MARGIN in the environment after reviewing the tradeoff.")
            print("Validate these thresholds on a separate hold-out dataset.")
    tpr,far,accepted=metrics(a,b)
    print(f"Tomato acceptance rate: {tpr:.1%}; non-tomato false acceptance rate: {far:.1%}")
    print("Rejection rate for non-tomato:",f"{1-far:.1%}")
    for row,decision in zip(rows,accepted):
        row["accepted"]=bool(decision)
    with args.output.open("w",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print("Saved",args.output)

if __name__=="__main__":
    main()
