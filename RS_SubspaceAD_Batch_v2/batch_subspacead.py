#!/usr/bin/env python3
"""External, optional SubspaceAD batch runner for RepresentativeSelection v2.

This script lives OUTSIDE both projects and uses subprocess only; it does not
import or modify either source tree. Python standard library only.

  plan   Preview jobs from downstream_jobs.csv (default action).
  run    Execute selected SubspaceAD jobs; fill results_csv atomically.
  bind   Attach category_results.csv files from already-completed external runs.
  analyze  Call the existing RS v2 analyze_results.py after results are attached.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ALIASES = {
    "random_only": "A1_random_only",
    "coverage_only": "A2_coverage_only",
    "residual_only": "A3_residual_only",
    "random_residual": "B1_random_residual",
    "coverage_residual": "B2_coverage_residual",
    "random_gate": "C1_random_gate",
    "coverage_gate": "C2_coverage_gate",
}
REQUIRED_JOBS = {"job_id", "run_id", "mode", "seed", "class_name", "k",
                 "training_root", "baseline_reuse_of", "results_csv"}
REQUIRED_CATEGORY_COLUMNS = {"category", "TP", "TN", "FP", "FN"}
FORBIDDEN_EXTRA_FLAGS = {
    "--train_root", "--val_root", "--test_root", "--outdir", "--categories",
    "--seed", "--dataset_name", "--k_shot", "--batched_zero_shot",
}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_atomic(path, rows, fields):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".downstream_", suffix=".csv", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def get_jobs(root):
    path = Path(root).resolve() / "downstream_jobs.csv"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 v2 下游清單：{path}；請先執行 RS scripts/run_experiments.py")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        missing = REQUIRED_JOBS - set(fields)
        if missing:
            raise ValueError(f"downstream_jobs.csv 缺少欄位：{sorted(missing)}")
        rows = list(reader)
    if len({r["job_id"] for r in rows}) != len(rows):
        raise ValueError("downstream_jobs.csv 的 job_id 不唯一，停止以免配錯結果")
    return path, fields, rows


def matches(row, args):
    if args.classes and row["class_name"] not in args.classes:
        return False
    if args.seeds and str(row["seed"]) not in args.seeds:
        return False
    if args.modes and row["mode"] not in args.modes and row.get("selection_mode", "") not in args.modes:
        return False
    return True


def choose_jobs(rows, args):
    selected = [r for r in rows if matches(r, args)]
    if args.all_k:
        pass
    elif args.k == "final":
        max_k = {}
        for r in selected:
            group = (r["run_id"], r["class_name"], r["seed"])
            max_k[group] = max(max_k.get(group, -1), int(r["k"]))
        selected = [r for r in selected if int(r["k"]) ==
                    max_k[(r["run_id"], r["class_name"], r["seed"])]]
    else:
        target = int(args.k)
        selected = [r for r in selected if int(r["k"]) == target]

    # Shared K00 baseline has one owning job. Automatically pull it in even
    # when user filters to a mode whose K00 row only references the owner.
    lookup = {r["job_id"]: r for r in rows}
    for r in list(selected):
        owner = r.get("baseline_reuse_of", "").strip()
        if owner and owner in lookup and not lookup[owner].get("results_csv", "").strip():
            if lookup[owner] not in selected:
                selected.append(lookup[owner])
    selected = list({r["job_id"]: r for r in selected}.values())
    return sorted(selected, key=lambda r: (r["class_name"], int(r["seed"]), int(r["k"]), r["mode"]))


def result_files(location):
    path = Path(location).expanduser()
    if path.is_file():
        if path.name != "category_results.csv":
            raise ValueError(f"預期 category_results.csv，實際為：{path}")
        return [path]
    if path.is_dir():
        return sorted(path.rglob("category_results.csv"))
    return []


def check_result(location, class_name):
    files = result_files(location)
    if len(files) != 1:
        raise ValueError(f"{location}: 必須恰有一份 category_results.csv，找到 {len(files)} 份")
    rows = read_csv(files[0])
    target = [r for r in rows if r.get("category") == class_name]
    if len(target) != 1:
        raise ValueError(f"{files[0]}: category={class_name!r} 必須恰好一列，實際 {len(target)} 列")
    if REQUIRED_CATEGORY_COLUMNS - set(target[0]):
        raise ValueError(f"{files[0]}: 缺少 TP/TN/FP/FN/category 欄位")
    for key in ("TP", "TN", "FP", "FN"):
        val = float(target[0][key]); num = int(val)
        if num < 0 or num != val:
            raise ValueError(f"{files[0]}: {key} 必須是非負整數，實際 {val}")
    return str(files[0].resolve())


def safe_job_name(s):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", s):
        raise ValueError(f"非法 job_id：{s!r}")
    return s


def load_profile(path):
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config.get("static_args"), list):
        raise ValueError("config.static_args 必須是字串陣列")
    extras = config["static_args"]
    if not all(isinstance(x, str) for x in extras):
        raise TypeError("static_args 的每一項都必須是字串")
    forbidden = [x.split("=", 1)[0] for x in extras
                 if x.startswith("--") and x.split("=", 1)[0] in FORBIDDEN_EXTRA_FLAGS]
    if forbidden:
        raise ValueError(f"static_args 不可包含腳本管理的參數：{forbidden}")
    required = ("subspacead_dir", "val_root", "test_root")
    for field in required:
        if not config.get(field):
            raise ValueError(f"config 缺少 {field}")
    if "--feature_source" in extras and "anomalyvfm" in extras:
        if "--anomalyvfm_ckpt" not in extras:
            raise ValueError("使用 anomalyvfm 時 static_args 需設定 --anomalyvfm_ckpt")
    return config


def build_command(job, config, experiment_root, *, output_dir=None):
    project = Path(config["subspacead_dir"]).expanduser().resolve()
    if not (project / "main.py").is_file():
        raise FileNotFoundError(f"SubspaceAD main.py 不存在：{project / 'main.py'}")
    train = Path(job["training_root"]).expanduser().resolve()
    cls = job["class_name"]
    if not (train / cls / "train" / "good").is_dir():
        raise FileNotFoundError(f"K Snapshot 不符合 class/train/good 格式：{train / cls / 'train' / 'good'}")
    if not any((train / cls / "train" / "good").iterdir()):
        raise ValueError(f"K Snapshot 的訓練影像為空：{train}")
    for field in ("val_root", "test_root"):
        if not Path(config[field]).expanduser().is_dir():
            raise FileNotFoundError(f"{field} 目錄不存在：{config[field]}")
    output_dir = Path(output_dir or (Path(experiment_root) / "subspacead_results" / safe_job_name(job["job_id"]))).resolve()
    python_bin = config.get("python_bin", sys.executable)
    cmd = [str(python_bin), "main.py", "--dataset_name", "wafer",
           "--train_root", str(train), "--val_root", str(Path(config["val_root"]).expanduser().resolve()),
           "--test_root", str(Path(config["test_root"]).expanduser().resolve()),
           "--categories", cls, "--seed", str(job["seed"]),
           *config["static_args"], "--outdir", str(output_dir)]
    return cmd, project, output_dir


def print_plan(jobs, rows, *, heading="計畫執行"):
    pending = [r for r in jobs if not r.get("baseline_reuse_of", "").strip()]
    print(f"{heading}：{len(pending)} 個實際三篩工作（清單列數 {len(jobs)}）")
    for r in pending:
        status = "未執行"
        if r.get("results_csv", "").strip():
            try:
                check_result(r["results_csv"], r["class_name"])
                status = "已有有效結果（預設略過）"
            except (OSError, ValueError):
                status = "既有 results_csv 無效（需重新執行）"
        print(f"  {r['mode']:<25} class={r['class_name']:<14} seed={r['seed']:<4} "
              f"K={int(r['k']):<3} {status} | {r['job_id']}")
    reused = len(jobs) - len(pending)
    if reused:
        print(f"  另有 {reused} 列共用 K=0 Baseline，不會重跑")
    return pending


def choose_new_output(folder):
    if not folder.exists():
        return folder
    for i in range(1, 10000):
        candidate = folder.parent / f"{folder.name}__rerun_{i:03d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"過多重新執行目錄：{folder}")


def run_jobs(args, jobs, manifest_path, fields, rows):
    config = load_profile(args.config)
    chosen = print_plan(jobs, rows)
    if args.limit:
        chosen = chosen[:args.limit]
        print(f"--limit 僅處理前 {len(chosen)} 組")
    if not args.execute:
        print("\n這只是預覽。加上 --execute 才會真正執行三篩。")
        if chosen:
            try:
                cmd, _, _ = build_command(chosen[0], config, args.experiment_root)
                print("\n第一組指令示範：\n", shlex.join(cmd))
            except (OSError, ValueError) as e:
                print("\n路徑檢查提醒：", e)
        return 0
    row_by_id = {r["job_id"]: r for r in rows}
    log_dir = Path(args.experiment_root) / "subspacead_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    outcomes=[]
    for index, job in enumerate(chosen, 1):
        record = row_by_id[job["job_id"]]
        existing = record.get("results_csv", "").strip()
        if existing and not args.rerun:
            try:
                check_result(existing, record["class_name"])
                print(f"[{index}/{len(chosen)}] SKIP 已有結果：{record['job_id']}")
                outcomes.append("skipped")
                continue
            except (OSError, ValueError) as e:
                print(f"已有結果無效，準備重新執行：{e}")
        try:
            base = Path(args.experiment_root) / "subspacead_results" / safe_job_name(record["job_id"])
            if not args.rerun and base.exists():
                # A previous process may have finished before it wrote the manifest.
                try:
                    found = check_result(base, record["class_name"])
                    record["results_csv"] = found
                    write_csv_atomic(manifest_path, rows, fields)
                    print(f"[{index}/{len(chosen)}] RECOVER 既有結果：{found}")
                    outcomes.append("recovered")
                    continue
                except (OSError, ValueError):
                    # Do not overwrite partial results from a failed run.
                    base = choose_new_output(base)
            elif args.rerun:
                base = choose_new_output(base)
            cmd, cwd, result_root = build_command(record, config, args.experiment_root, output_dir=base)
            logfile = log_dir / f"{safe_job_name(record['job_id'])}__{result_root.name}.log"
            print(f"\n[{index}/{len(chosen)}] RUN {record['mode']} {record['class_name']} "
                  f"K={record['k']} (seed={record['seed']})\n{shlex.join(cmd)}", flush=True)
            began = time.monotonic()
            with logfile.open("w", encoding="utf-8") as log:
                log.write(f"Started: {now()}\nCommand: {shlex.join(cmd)}\n\n")
                log.flush()
                proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace",
                                        bufsize=1)
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                rc = proc.wait()
                log.write(f"\nFinished: {now()} Exit code: {rc} "
                          f"Duration seconds: {time.monotonic()-began:.1f}\n")
            if rc != 0:
                raise RuntimeError(f"SubspaceAD exit code={rc}; log={logfile}")
            result_file = check_result(result_root, record["class_name"])
            record["results_csv"] = result_file
            write_csv_atomic(manifest_path, rows, fields)
            outcomes.append("succeeded")
            print("  OK category_results.csv:", result_file)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"  FAILED {record['job_id']}: {e}", file=sys.stderr)
            outcomes.append("failed")
            if not args.continue_on_error:
                break
    print("\n執行結果統計:", {key: outcomes.count(key) for key in set(outcomes)})
    if not args.no_analyze:
        call_analyzer(args)
    return 1 if "failed" in outcomes else 0


def match_bind_targets(jobs, args):
    selected = choose_jobs(jobs, args)
    actual = [r for r in selected if not r.get("baseline_reuse_of", "").strip()]
    return actual


def bind_jobs(args, manifest_path, fields, rows):
    targets = match_bind_targets(rows, args)
    if not targets:
        raise ValueError("沒有符合 class/seed/mode/K 的工作可綁定")
    mapping = {}
    if args.mapping_csv:
        for item in read_csv(args.mapping_csv):
            if item.get("job_id"):
                key = ("job_id", item["job_id"])
            else:
                necessary = ("mode", "class_name", "seed", "k")
                if any(not item.get(k, "").strip() for k in necessary):
                    raise ValueError("mapping CSV 需要 job_id，或 mode/class_name/seed/k 四欄")
                key = ("profile", item["mode"], item["class_name"], str(item["seed"]), int(item["k"]))
            if key in mapping:
                raise ValueError(f"重複的 mapping key：{key}")
            mapping[key] = item["results_csv"]
    else:
        base = Path(args.results_root).expanduser().resolve()
        if not base.is_dir():
            raise FileNotFoundError(f"七個結果資料夾的上層不存在：{base}")
        for t in targets:
            mode=t["mode"]
            alias=ALIASES.get(t.get("selection_mode") or mode, "")
            names=[mode, t.get("selection_mode", ""), alias]
            folders=[base/n for n in set(names) if n and (base/n).is_dir()]
            if len(folders)!=1:
                raise ValueError(f"{t['job_id']}：預期 {base} 下有唯一對應資料夾 "
                                 f"{sorted(set(names))}；實際找到 {folders}。"
                                 "若資料夾名稱不同，請改用 --mapping-csv")
            mapping[("job_id",t["job_id"])] = str(folders[0])
    updates=[]
    for t in targets:
        key=("job_id",t["job_id"])
        profile=("profile",t["mode"],t["class_name"],str(t["seed"]),int(t["k"]))
        path = mapping.get(key) or mapping.get(profile)
        if not path:
            print(f"SKIP 未指定結果：{t['job_id']}")
            continue
        found = check_result(path,t["class_name"])
        old = t.get("results_csv", "").strip()
        if old and Path(old).resolve()!=Path(found).resolve() and not args.replace:
            raise ValueError(f"{t['job_id']} 已有結果 {old}；若確定替換，請加 --replace")
        updates.append((t["job_id"],found))
    if not updates:
        raise ValueError("沒有成功對應任何結果")
    print("\n預計綁定:")
    for job_id, file in updates:
        print(f"  {job_id} -> {file}")
    if not args.execute:
        print("\n目前只是預覽。加上 --execute 才會更新 downstream_jobs.csv。")
        return 0
    target_map={t["job_id"]:t for t in rows}
    for job_id,found in updates:
        target_map[job_id]["results_csv"] = found
    write_csv_atomic(manifest_path, rows, fields)
    print(f"已綁定 {len(updates)} 組結果")
    if not args.no_analyze:
        call_analyzer(args)
    return 0


def call_analyzer(args):
    if args.selector_root:
        rs = Path(args.selector_root).expanduser().resolve()
    else:
        rs = Path(__file__).resolve().parent
        # In the standalone add-on package, RS root is NOT its parent.
        rs = None
    if rs is None or not (rs / "scripts" / "analyze_results.py").is_file():
        print("\n未指定 --selector-root，或找不到 RS v2 scripts/analyze_results.py。")
        print("結果已寫入 downstream_jobs.csv，請自行執行：")
        print(f'  python /workspace/Venessa/RepresentativeSelection_v2/scripts/analyze_results.py --experiment-root "{args.experiment_root}"')
        return
    cmd=[sys.executable, str(rs/"scripts"/"analyze_results.py"),
         "--experiment-root", str(Path(args.experiment_root).resolve())]
    print("\n產生比較報表：",shlex.join(cmd),flush=True)
    subprocess.run(cmd,check=True)


def parse_args():
    p=argparse.ArgumentParser(description="RS v2 -> SubspaceAD_ 外部批次執行與結果綁定工具")
    sub=p.add_subparsers(dest="action",required=True)
    for cmd in ("plan", "run", "bind", "analyze"):
        s=sub.add_parser(cmd)
        s.add_argument("--experiment-root",required=True,help="含 downstream_jobs.csv 的 RS v2 實驗目錄")
        s.add_argument("--selector-root",help="RS v2 專案目錄；提供後可自動呼叫 analyze_results.py")
        if cmd != "analyze":
            s.add_argument("--modes",nargs="+",default=None,help="可用 profile label 或 selection_mode 篩選")
            s.add_argument("--classes",nargs="+",default=None)
            s.add_argument("--seeds",nargs="+",default=None)
            group=s.add_mutually_exclusive_group()
            group.add_argument("--k",default="final",help="final（每個 Run 的最高實際 K）或 0/2/4/8 等")
            group.add_argument("--all-k",action="store_true",help="包含所有 K 節點（共用 K=0 只跑一次）")
        if cmd=="run":
            s.add_argument("--config",required=True,help="subspacead_batch_config.json")
            s.add_argument("--execute",action="store_true",help="確認後執行；沒有此旗標只預覽")
            s.add_argument("--limit",type=int,default=0,help="先跑前 N 組以測試")
            s.add_argument("--rerun",action="store_true",help="即使已有結果也重新執行，輸出新資料夾")
            s.add_argument("--continue-on-error",action="store_true",help="單組失敗繼續下一組")
            s.add_argument("--no-analyze",action="store_true")
        if cmd=="bind":
            b=s.add_mutually_exclusive_group(required=True)
            b.add_argument("--results-root",help="七個以 Mode 命名的結果資料夾之上層")
            b.add_argument("--mapping-csv",help="明確指定各 Mode/Class/Seed/K 與 results_csv")
            s.add_argument("--execute",action="store_true",help="確認後更新 manifest；沒有此旗標只預覽")
            s.add_argument("--replace",action="store_true",help="覆蓋既有結果對應")
            s.add_argument("--no-analyze",action="store_true")
    args=p.parse_args()
    if hasattr(args,"k") and args.k!="final":
        try:
            if int(args.k)<0:raise ValueError()
        except ValueError:
            p.error("--k 必須是 final 或非負整數")
    if getattr(args,"limit",0)<0:
        p.error("--limit 不得為負")
    args.experiment_root=str(Path(args.experiment_root).expanduser().resolve())
    return args


def main():
    args=parse_args()
    if args.action=="analyze":
        call_analyzer(args)
        return 0
    manifest, fields, rows = get_jobs(args.experiment_root)
    jobs=choose_jobs(rows,args)
    if args.action=="plan":
        print_plan(jobs,rows)
        return 0
    if args.action=="run":
        return run_jobs(args,jobs,manifest,fields,rows)
    if args.action=="bind":
        return bind_jobs(args,manifest,fields,rows)
    raise RuntimeError("Unknown action")


if __name__=="__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n使用者中止；已完成的 results_csv 仍保留",file=sys.stderr)
        sys.exit(130)
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        sys.exit(2)
