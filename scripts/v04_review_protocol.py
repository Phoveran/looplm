"""Admit paired confirmations only after a complete, deeply audited six-arm comparison."""
import argparse
import json
import time
from pathlib import Path

import v04_scale_training_audit as audit
import v04_review_basis as basis
from v04_scale_inventory import read,require,sha

train=basis.scale
protocol=train.protocol
PANEL=basis.DIR/"panel.json"
BASIS_PIN="d77e77b23fd7e4ca73ec555fb72713ace387a58c5d95fe2f094b1323daf9a9c2"
AUDIT_PIN="ed224f878ee11ad93d689adac9423b745ddb4528a647f2a96c23d432f52f86b5"


def inputs():
    panel=train.admission()
    require(sha(basis.BASIS)==BASIS_PIN and sha(audit.__file__)==AUDIT_PIN
            and sha(train.__file__)==audit.RUNNER and sha(protocol.__file__)==panel["script"],
            "Changed review dependencies")
    b=read(basis.BASIS)
    require(b["script"]==sha(basis.__file__) and b["sources"]==train.SOURCE
            and b["selection"] is None and b["training_steps_executed"]==b["gpu_hours"]==0
            and not b["model_scoring"],"Wrong CPU-only initialization check")
    values=b["initialization_and_order"]
    basis.check_basis(panel,values)
    return panel,values


def expand(panel,values,scores):
    winners=protocol.winners(panel["jobs"],scores)
    jobs,reused,pairs={},{},[]
    for route,name in sorted(winners.items()):
        j=panel["jobs"][name]
        require(j["route"]==route and j["k"]==(4 if route=="A" else 2) and j["w"]==2
                and j["full"]==(route=="B") and (route!="B" or j["kd"]),"Invalid route")
        for seed in basis.SEEDS:
            v=values[str(seed)]
            common={k:j[k] for k in ("route","pool","loss","w","full","kd","sequences","epochs","steps")}
            common.update(seed=seed,initial_base=v["initial_base"],initial_adapter=v["initial_adapter"],
                          order_sha256=v["sampler"][j["pool"]]["grid"][-1]["order_sha256"])
            names=[]
            for k in (j["k"],1):
                key=f"{route}-{j['pool']}-{j['loss']}-k{k}-s{seed}"
                names.append(key)
                spec=dict(common,k=k)
                if k>1 and seed==42:
                    require(all(spec[field]==value for field,value in j.items() if field in spec),
                            "Changed seed 42 definition")
                    reused[key]=dict(source=name,spec=spec,best=protocol.gate_scores(scores[name]),
                                     final=scores[name][-1])
                else:
                    jobs[key]=spec
            pairs.append(dict(route=route,seed=seed,loop=names[0],single=names[1],
                              same_weight_eval=[1,j["k"]]))
    require(len(jobs)==10 and len(reused)==2 and len(pairs)==6 and not set(jobs)&set(reused),
            "Incomplete paired confirmation design")
    return dict(winners=winners,jobs=jobs,reused=reused,pairs=pairs)


def complete(counts,rows,errors,winners,expected):
    require(not errors and winners and set(rows)==set(expected)
            and all(counts.get("scale_data_"+k)==n for k,n in
                    dict(trained=6,selected=6,steps=148800,validations=60,checkpoints=60,
                         sequences=6*793200,residues=3*sum(train.TOTAL.values())).items()),
            "Selection requires six complete audited trajectories")
    for name,j in expected.items():
        row=rows[name]
        require(not row["active"] and row["steps"]==24800 and row["checkpoints"]==row["validations"]==10
                and row["sequences"]==793200 and row["residues"]==train.TOTAL[j["pool"]],
                "Incomplete lease or coverage: "+name)


def freeze(panel,values):
    counts,rows,errors,hours,winners=audit.collect(time.time(),deep=True)
    complete(counts,rows,errors,winners,panel["jobs"])
    scores,pins={},{}
    for name,j in panel["jobs"].items():
        folder=train.RUNS/name
        _,active,last,problems=audit.leases(folder,train.ident(name,j),time.time(),set())
        require(not active and not problems and set(last)=={"train"}|{f"val-{s:05d}" for s in train.GRID}
                and all(r["status"]=="passed" for r in last.values()),"Unconfirmed lease in "+name)
        files=[train.score_path(folder,s) for s in train.GRID]
        scores[name]=[read(p) for p in files]
        require(all(r["budget_sha256"]==panel["budget"] for r in scores[name]),"Unrecognized score budget")
        files.extend([folder/k for k in ("identity.json","trained.json","chosen.json")])
        files.extend(sorted(folder.glob("*.attempt.json")))
        pins[name]={p.name:sha(p) for p in files}
    design=expand(panel,values,scores)
    require(winners==design["winners"],"Independent selection mismatch")
    return dict(design,script=sha(__file__),basis=BASIS_PIN,sources=train.SOURCE,receipts=pins,
                audit=AUDIT_PIN,counts=counts,data_gpu_hours=hours+read(train.teacher.MARK)["gpu_hours"],
                validation_steps=train.GRID,review_gpu_hour_limit=panel["ceilings"]["review"],
                blind_reserved=panel["ceilings"]["blind_reserved"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true",help="Publish only after all evidence passes")
    args=parser.parse_args()
    panel,values=inputs()
    ready=sum((train.RUNS/name/"chosen.json").is_file() for name in panel["jobs"])
    if ready<6:
        require(not PANEL.exists(),"Selection exists without all six completed arms")
        print("Waiting for six full trajectories. Completed:",ready,"/ 6. No selection.")
        if args.freeze:
            raise SystemExit(2)
        return
    decision=freeze(panel,values)
    if args.freeze:
        basis.publish_once(PANEL,decision)
    if PANEL.exists():
        require(read(PANEL)==decision,"Published selection differs")
        print("Verified review design",sha(PANEL))
    print(json.dumps(decision["winners"],sort_keys=True))


if __name__=="__main__":
    main()
