"""导出原始实验和 GRL 样本索引，验收时复查归档哈希。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED

ROLE = {"static_train":"STATIC_TRAIN","static_dev":"STATIC_DEV",
        "static_eval_quarantine":"STATIC_EVAL","engineering":"ENGINEERING"}

def digest(raw):
    return sha256(raw).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def safe(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError(f"无效相对路径 {name}")
    return name

def export(source, target):
    folders = [source] if (source/"run.json").is_file() else sorted(p for p in source.iterdir() if (p/"run.json").is_file())
    if not folders:
        raise ValueError("选定目录无实验")
    roles, samples, members = {},[],{}
    count = 0
    for folder in folders:
        meta = read(folder/"run.json")
        result = read(folder/"result.json")
        partition = meta["partition"]
        owner = safe(folder.name)
        if result["status"] not in ("SOFTWARE_PASS","REPLAY_COMPLETE","CAPTURE_COMPLETE","ARCHIVED_SAFE_STOP_MATCHED"):
            role = "ENGINEERING"
        else:
            role = ROLE[partition]
        group = meta.get("group")
        if role!="ENGINEERING":
            old = roles.setdefault(group,role)
            if old!=role:
                raise ValueError(f"数据祖先跨分区 {group}")
        for name in ("run.json","records.jsonl","result.json","camera_calibration.json","wheel_calibration.json"):
            if (folder/name).is_file():
                members[f"runs/{owner}/{name}"] = folder/name
        with (folder/"records.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if "image_path" not in item:
                    continue
                rel = safe(item["image_path"])
                path = folder/rel
                if digest(path.read_bytes())!=item["png_sha256"]:
                    raise ValueError("输入图像哈希变化")
                archived=f"runs/{owner}/{rel}"
                members[archived]=path
                label=item.get("independent_geometry_label")
                sample_role=role if label and "perception_target" in label else "ENGINEERING"
                samples.append({"state":f"{owner}:{item['index']}","ancestor":group or owner,
                                "run_id":owner,"role":sample_role,"partition":partition,
                                "source":meta["source"],"target":meta.get("target"),
                                "rgb":archived,"rgb_sha256":item["png_sha256"],
                                "label":label,"perception_target":label.get("perception_target") if label else None,
                                "y_g":label.get("y_g") if label else None,"capture_ns":item["capture_ns"],
                                "d_action_target":None,"eligible_for_training":sample_role=="STATIC_TRAIN"})
        count += 1
    pending = target.with_name(target.name+".partial")
    if target.exists():
        raise FileExistsError(target)
    with ZipFile(pending,"x",ZIP_DEFLATED) as archive:
        sums = {}
        for name,path in sorted(members.items()):
            raw=path.read_bytes()
            archive.writestr(name,raw)
            sums[name]=digest(raw)
        data = json.dumps({"schema":"r1.grl.static.v1","samples":samples},ensure_ascii=False).encode()
        archive.writestr("grl_index.json",data)
        sums["grl_index.json"]=digest(data)
        archive.writestr("checksums.json",json.dumps(sums))
    verify(pending)
    pending.rename(target)
    return {"runs":count,"frames":len(samples),"archive":str(target)}

def verify(path):
    with ZipFile(path) as archive:
        sums = json.loads(archive.read("checksums.json"))
        names = archive.namelist()
        if len(names)!=len(set(names)) or set(names)!=sums.keys()|{"checksums.json"}:
            raise ValueError("归档成员不匹配")
        for name,expected in sums.items():
            if digest(archive.read(safe(name)))!=expected:
                raise ValueError(f"归档哈希不匹配 {name}")
        index=json.loads(archive.read("grl_index.json"))
        for row in index["samples"]:
            if sums[row["rgb"]]!=row["rgb_sha256"]:
                raise ValueError("GRL 图像索引哈希不匹配")
        return {"archive":str(path),"frames":len(index["samples"]),"verified_members":len(sums)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("export","verify"))
    p.add_argument("path",type=Path)
    p.add_argument("target",nargs="?",type=Path)
    a=p.parse_args()
    if a.operation=="export" and a.target is None:
        p.error("export 需要输出 ZIP 路径")
    result=export(a.path,a.target) if a.operation=="export" else verify(a.path)
    print(json.dumps(result,ensure_ascii=True))

if __name__=="__main__":
    main()

