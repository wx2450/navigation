"""Read Windows PnP metadata and identify the historical car USB device."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess


TARGET = "1209:ABD1"
TARGET_DEVICE = r"USB\VID_1209&PID_ABD1"
VID_PID = re.compile(r"^USB\\VID_([0-9A-F]{4})&PID_([0-9A-F]{4})", re.I)
COM = re.compile(r"\bCOM\d+\b", re.I)
INSTANCE = re.compile(r"^(?:USB|USBSTOR|BTHENUM|PCI|SCSI)\\[^\s\\]+\\[^\s\\]+", re.I)


def car_ports():
    """List car COM metadata without opening ports or parsing localized PnP text."""
    from serial.tools import list_ports

    ports = {}
    for port in list_ports.comports():
        device = getattr(port, 'device', None)
        if (getattr(port, 'vid', None) != 0x1209 or getattr(port, 'pid', None) != 0xABD1
                or not isinstance(device, str) or not re.fullmatch(r'COM\d+', device, re.I)):
            continue
        com = device.upper()
        ports.setdefault(com, {'com':com, 'vid_pid':TARGET,
                               'device_description':getattr(port, 'description', '') or '',
                               'instance_family':TARGET_DEVICE})
    # Keep separate devices separate so the caller can reject non-unique cars.
    return [ports[com] for com in sorted(ports, key=lambda value:int(value[3:]))]


def redact(line):
    return re.sub(r"(?i)((?:USBSTOR|USB|BTHENUM|PCI|SCSI)\\[^\s\\]+\\)[^\s\\]+",
                  r"\1[instance]", line)


def records(text):
    nodes = []
    current = None
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        value = value.strip()
        if not sep:
            continue
        if key == "Instance ID" and INSTANCE.match(value):
            current = {"instance_family": value.rsplit("\\", 1)[0]}
            if match := VID_PID.match(value):
                current["vid_pid"] = ":".join(p.upper() for p in match.groups())
            nodes.append(current)
        elif current is not None and key in ("Device Description", "Class Name", "Driver Name", "Status"):
            current[key.lower().replace(" ", "_")] = value
            if key == "Device Description" and (port := COM.search(value)):
                current["com"] = port.group(0).upper()
    return nodes


def collect():
    calls = [
        ("ports", ("/class", "Ports")),
        ("camera", ("/class", "Camera")),
        ("target_parent", ("/deviceid", TARGET_DEVICE, "/relations", "/deviceids")),
        ("target_cdc", ("/deviceid", TARGET_DEVICE + "&MI_00", "/relations", "/deviceids")),
        ("target_storage", ("/deviceid", TARGET_DEVICE + "&MI_02", "/relations", "/deviceids", "/properties")),
    ]
    capture = {}
    for label, arguments in calls:
        args = ("/enum-devices", "/connected", *arguments)
        process = subprocess.run(["pnputil.exe", *args], capture_output=True, timeout=15)
        raw = (process.stdout + process.stderr).decode("gb18030", errors="replace")
        capture[label] = {"pnp_arguments": args, "exit_code": process.returncode,
                          "nodes": records(raw) if process.returncode == 0 else [],
                          "redacted_output": "\n".join(redact(line) for line in raw.splitlines())}
    ports = [node for node in capture["ports"]["nodes"] if node.get("vid_pid") == TARGET and node.get("com")]
    stor = capture["target_storage"]["redacted_output"]
    return {"observed_local_time": datetime.now().astimezone().isoformat(),
            "historical_vid_pid": TARGET, "candidate_ports": ports,
            "sd_disk_child_seen": bool(re.search(r"USBSTOR\\Disk&Ven_MicroPy&Prod_pyboard_SDCard", stor, re.I)),
            "fs_mode_reported_by_device_name": "OpenMV Virtual Comm Port in FS Mode" in stor,
            "actual_negotiated_speed_mbit_s": None,
            "calls": capture}


def diff(before, after):
    def identity(entry):
        return (entry["instance_family"].upper(), entry.get("com"), entry.get("driver_name"))

    def indexed(capture):
        return {identity(node): node for query in capture["calls"].values() for node in query["nodes"]}

    old, new = indexed(before), indexed(after)
    return {"added": [entry for key, entry in new.items() if key not in old],
            "removed": [entry for key, entry in old.items() if key not in new],
            "before_local_time": before["observed_local_time"], "after_local_time": after["observed_local_time"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    result = collect()
    if args.before:
        result["comparison"] = diff(json.loads(args.before.read_text(encoding="utf-8-sig")), result)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in (
        "observed_local_time", "candidate_ports", "sd_disk_child_seen", "fs_mode_reported_by_device_name")},
        ensure_ascii=False))


if __name__ == "__main__":
    main()
