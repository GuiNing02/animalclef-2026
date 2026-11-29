"""Run the resumable identity retrieval and clustering benchmark."""

import argparse
import itertools
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from artifact_layout import workspace_venv
from global_embeddings import DEFAULT_CONFIG, BENCHMARK_ROOT, ROOT, config, load_json, read_dataset, sha256_file, store_json


REGIONS = {
    "SalamanderID2025": ("salamander_body", "salamander_aligned", "salamander_spots"),
    "SeaTurtleID2022": ("turtle_head",),
}


class Benchmark:
    def __init__(self, arguments):
        self.args = arguments
        self.options = config(arguments.config)
        self.name = self.options["name"]
        self.reports = BENCHMARK_ROOT/"reports"/self.name
        self.reports.mkdir(parents=True, exist_ok=True)
        self.frame = read_dataset(self.options)
        self.environment = {
            **os.environ, "PYTHONNOUSERSITE":"1", "PYTHONDONTWRITEBYTECODE":"1",
            "CUDA_DEVICE_ORDER":"PCI_BUS_ID", "OMP_NUM_THREADS":"2", "MKL_NUM_THREADS":"2",
            "OPENBLAS_NUM_THREADS":"2",
        }
        self.datasets = [x for x in sorted(self.frame[self.frame.identity.ne("")].dataset.unique())]
        store_json(self.reports/"effective_config.json",self.options)

    def run(self, stage, name, script, *args, gpu=None):
        env = dict(self.environment)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = self.reports/f"{stage}_{name}.log"
        command = [
            sys.executable, "-Bu", str(ROOT/"scripts"/script), "--config", str(self.args.config.resolve()),
            *map(str,args),
        ]
        with log.open("a",encoding="utf-8") as file:
            file.write(f"\nGPU={gpu} command={command!r}\n")
            file.flush()
            print(f"{stage} {name}" + (f" on GPU {gpu}" if gpu is not None else ""),flush=True)
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{stage} {name} exited {result.returncode}; see {log}")

    def dispatch(self, stage, tasks, workers):
        tasks = list(tasks)
        pending = queue.Queue()
        for task in tasks:
            pending.put(task)

        def worker(gpu):
            while True:
                try:
                    name, script, args = pending.get_nowait()
                except queue.Empty:
                    return
                self.run(stage,name,script,*args,gpu=gpu)

        errors = []
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            for future in [pool.submit(worker, gpu) for gpu in workers]:
                try:
                    future.result()
                except RuntimeError as error:
                    errors.append(str(error))
        if errors:
            raise RuntimeError("\n".join(errors))

    def audit(self):
        self.run("data","audit","dataset_workflow.py","audit")

    def prepare_dino(self):
        model = self.options["dinov2"]
        source = ROOT/"third_party"/"dinov2"
        if not source.exists():
            source.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(["git","init",str(source)], check=True)
            subprocess.run([
                "git","-C",str(source),"fetch","--depth","1",
                "https://github.com/facebookresearch/dinov2.git",model["revision"],
            ],check=True)
            subprocess.run(["git","-C",str(source),"checkout","--detach","FETCH_HEAD"],check=True)
        path = ROOT/"checkpoints"/"dinov2"/model["weights"].rsplit("/",1)[-1]
        if not path.is_file():
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary = path.with_suffix(".part")
            subprocess.run([
                "curl","--fail","--location","--retry","2","--output",str(temporary),model["weights"],
            ],check=True)
            if sha256_file(temporary) != model["checkpoint_sha256"]:
                raise ValueError("DINOv2 checkpoint did not match the pin")
            temporary.replace(path)

    def global_features(self):
        self.prepare_dino()
        root = BENCHMARK_ROOT/"dinov2"/self.name
        if not (root/"single_image"/"runtime.json").is_file():
            self.run("dino","smoke","global_embeddings.py","--smoke","--batch-size","1",gpu=self.args.gpus[0])
        workers = self.args.gpus[:self.args.shards]
        tasks = [(str(index),"global_embeddings.py",
                  ("--batch-size",self.args.batch_size,"--shards",self.args.shards,"--shard",index))
                 for index in range(self.args.shards)]
        self.dispatch("dino",tasks,workers)
        self.run("data","merge","dataset_workflow.py","merge","--shards",self.args.shards)
        self.run("data","plan","dataset_workflow.py","plan")
        self.dispatch("eval",[
            (f"global_{dataset}_{seed}","identity_evaluation.py",("--dino-only","--dataset",dataset,"--seed",seed))
            for seed in self.options["seeds"] for dataset in self.datasets
        ],[None]*min(3,len(self.datasets)))

    def texas(self):
        for variant in ("raw","lizard_ventral"):
            self.run("texas",f"cache_{variant}","local_matching.py","cache","--variant",variant,gpu=self.args.gpus[0])
        self.dispatch("texas",[
            (f"{variant}_{part}","local_matching.py",("match","--variant",variant,"--part",part,"--parts",5))
            for variant in ("raw","lizard_ventral") for part in range(5)
        ],self.args.gpus)
        self.run("eval","texas","identity_evaluation.py","--dataset","TexasHornedLizards")

    def local_items(self, regional):
        split_root = BENCHMARK_ROOT/"splits"/self.name
        for dataset in self.datasets:
            variants = REGIONS.get(dataset, ()) if regional else ("raw",)
            pair_file = split_root/f"{dataset}_{'regional' if regional else 'local'}_pairs.csv"
            for variant,method in itertools.product(variants,self.options["local_methods"]):
                yield dataset,variant,method,pair_file

    def local(self, regional=False, cache_only=False, match_only=False):
        work = list(self.local_items(regional))
        stage = "regions" if regional else "local"
        jobs=[]
        for dataset,variant,method,pairs in work:
            commands = ("--dataset",dataset,"--variant",variant,"--method",method,"--pairs",pairs)
            jobs.append((f"{dataset}_{variant}_{method}","local_matching.py",commands))
        if not match_only:
            self.dispatch(stage+"_cache",[(name, script, ("cache",*args)) for name,script,args in jobs],
                          self.args.gpus)
        if not cache_only:
            # One feature-cache writer per model and crop. The pair stages share read-only caches.
            self.dispatch(stage+"_pairs",[
                (f"{name}_{part}",script,("match",*args,"--part",part,"--parts",2))
                for (name,script,args),part in itertools.product(jobs,range(2))
            ],self.args.gpus)

    def evaluate(self):
        self.dispatch("eval",[
            (f"full_{dataset}_{seed}","identity_evaluation.py",
             ("--dataset",dataset,"--seed",seed,"--variants","raw",*REGIONS.get(dataset,())))
            for seed in self.options["local_evaluation_seeds"] for dataset in self.datasets
        ],[None]*min(3,len(self.datasets)))
        self.run("eval","texas","identity_evaluation.py","--dataset","TexasHornedLizards")

    def rerank(self):
        self.run("rerank","plan","identity_evaluation.py","--full-known-rerank","plan")
        base=BENCHMARK_ROOT/"pair_benchmark"/self.name/"full_known_rerank"
        jobs=[]
        for dataset, method in itertools.product(("LynxID2025","SeaTurtleID2022"),("aliked","disk")):
            pairs=base/dataset/f"{method}.csv"
            cap=load_json(pairs.with_suffix(".json"))["cap"]
            with pairs.open() as file:
                next(file)
                if not next(file, ""):
                    continue
            jobs.append((f"{dataset}_{method}","local_matching.py",
                         ("match","--dataset",dataset,"--method",method,"--variant","raw",
                          "--pairs",pairs,"--caps",cap,"--output-scope","rerank")))
        self.dispatch("rerank_pairs",jobs,self.args.gpus)
        self.run("rerank","score","identity_evaluation.py","--full-known-rerank","score")


def verify_runtime():
    import torch
    venv_bin = workspace_venv(ROOT) / "bin"
    if Path(sys.executable).parent != venv_bin:
        raise RuntimeError(f"Run this benchmark with {venv_bin / 'python'}")
    if torch.__version__ != "2.5.1+cu121" or torch.version.cuda != "12.1":
        raise RuntimeError("Unexpected base PyTorch/CUDA version")
    print(sys.executable,sys.base_prefix,torch.__version__,torch.version.cuda,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3,4])
    parser.add_argument("--shards",type=int,default=4)
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--stage",nargs="+",default=["all"],choices=[
        "all","audit","global","texas","local","local-cache","local-match","regions",
        "regions-cache","regions-match","evaluate","rerank","report",
    ])
    args = parser.parse_args()
    if len(set(args.gpus))!=len(args.gpus) or args.shards<1 or args.batch_size<1:
        parser.error("select distinct GPUs and positive batch size and shard count")
    verify_runtime()
    runner = Benchmark(args)
    if runner.name == "with_external":
        store_json(runner.reports/"status.json",{
            "status":"blocked",
            "reason":"No external labeled set with documented license and official-test independence is admitted.",
            "source_reviews":runner.options.get("external_source_reviews",[]),
        })
        print("with_external is reserved; see the external-source status report.",flush=True)
        return
    stages = ["audit","global","texas","local","regions","evaluate","rerank","report"] if "all" in args.stage else args.stage
    actions = {
        "audit":runner.audit,"global":runner.global_features,"texas":runner.texas,"local":runner.local,
        "local-cache":lambda:runner.local(cache_only=True),
        "local-match":lambda:runner.local(match_only=True),
        "regions":lambda:runner.local(regional=True),
        "regions-cache":lambda:runner.local(regional=True,cache_only=True),
        "regions-match":lambda:runner.local(regional=True,match_only=True),
        "evaluate":runner.evaluate,"rerank":runner.rerank,
        "report":lambda:runner.run("report","identity_benchmark","report_identity_benchmark.py"),
    }
    for stage in stages:
        actions[stage]()


if __name__ == "__main__":
    main()
