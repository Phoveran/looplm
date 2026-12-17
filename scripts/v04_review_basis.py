"""CPU-only reproducibility check before selecting either data arm. No forward or backward pass."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import v04_scale_train as scale
from v04_scale_inventory import SCALE,read,require,sha

SEEDS=(42,43,44)
POOLS={"base":99150,"expanded":793200}
DIR=SCALE/"review"
BASIS=DIR/"basis.json"
protocol=scale.protocol


def publish_once(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(f.name,path)
        except FileExistsError:
            pass
        require(read(path)==value,"Existing review evidence differs: "+str(path))
    finally:
        Path(f.name).unlink()


def check_basis(panel,values):
    require(set(values)=={str(seed) for seed in SEEDS},"Expected three seeds")
    ref=panel["jobs"]["A-base-kd-s42"]
    require(values["42"]["initial_adapter"]==ref["initial_adapter"]
            and values["42"]["sampler"]==panel["sampler"],"Seed 42 differs from the admitted runs")
    require(len({v["initial_adapter"] for v in values.values()})==3,"Repeated adapter initialization")
    for key,v in values.items():
        require(v["initial_base"]==ref["initial_base"] and set(v["sampler"])==set(POOLS),
                "Backbone or dataset mismatch for "+key)
        for pool,size in POOLS.items():
            s=v["sampler"][pool]
            refgrid=panel["sampler"][pool]["grid"]
            require(s["sequences"]==size and s["passes"]==793200//size
                    and s["batch_sizes"]=={"22":40,"32":24760} and len(s["grid"])==10
                    and [row["step"] for row in s["grid"]]==scale.GRID
                    and all(all(r[k]==q[k] for k in ("epoch","offset","total_seen","adapter_lr_sha256"))
                            for r,q in zip(s["grid"],refgrid)),"Different review schedule for "+key+" "+pool)
    for pool in POOLS:
        require(len({v["sampler"][pool]["grid"][-1]["order_sha256"] for v in values.values()})==3,
                "Repeated sample order")


def prepare():
    panel=scale.admission()
    require(sha(protocol.__file__)==panel["script"] and sha(protocol.CFG)==panel["config"],
            "Changed training protocol")
    pins=scale.PACK.SCREEN/"inputs.json"
    require(sha(pins)==scale.PACK.INPUT_SHA,"Changed screening pins")
    for name,pin in read(pins)["sha256"].items():
        if "progen2-small/" in name or name.startswith("progen_loop/"):
            require(sha(name)==pin,"Initialization dependency changed: "+name)
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    import v04_runtime as rt
    require(not rt.torch.cuda.is_initialized(),"Preflight requires an isolated CPU process")
    rt.DEVICE=rt.torch.device("cpu")
    cfg=read(protocol.CFG)
    values={}
    for seed in SEEDS:
        state,tc,original,adapters=rt.build(cfg,2,False,protocol.STEPS,seed,"initialization-check")
        require(not state["optimizer"].state and tc.seed==seed and all(p.device.type=="cpu"
                for p in state["model"].parameters()),"Unexpected optimizer or accelerator state")
        entry=dict(initial_base=rt.fingerprint(original),initial_adapter=rt.fingerprint(adapters))
        del state,original,adapters
        entry["sampler"]={pool:protocol.schedule(size,seed) for pool,size in POOLS.items()}
        values[str(seed)]=entry
        print("CPU initialization and sample indices checked",seed,flush=True)
    require(not rt.torch.cuda.is_initialized(),"Preflight acquired a GPU")
    check_basis(panel,values)
    return dict(script=sha(__file__),sources=scale.SOURCE,initialization_and_order=values,
                steps=protocol.STEPS,validation_steps=scale.GRID,training_steps_executed=0,
                model_scoring=False,gpu_hours=0,selection=None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args=parser.parse_args()
    value=prepare()
    if args.record:
        publish_once(BASIS,value)
    if BASIS.is_file():
        require(read(BASIS)==value,"Independent basis mismatch")
        print("Matched CPU-only preflight",sha(BASIS))
