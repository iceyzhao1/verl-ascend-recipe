"""Opt-in CaMem pageable-backup compatibility patch for the pinned A5 stack.

Separate from RHT numerical hooks. Use A5_CAMEM_PIN_MEMORY=0 in Ray workers
after installation; the default retains upstream pinned allocation behavior.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

BASE = "e1e6852ca48729d6dc7f18bf29a955592e14b2b4261f2d0836942ba0f08720f0"
OLD = 'cpu_backup_tensor = torch.empty(size_in_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)'
NEW = ('cpu_backup_tensor = torch.empty(size_in_bytes, dtype=torch.uint8, device="cpu",\n'
       '                                               pin_memory=os.environ.get("A5_CAMEM_PIN_MEMORY", "1") != "0")')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    root = Path(args.workspace)
    if not root.is_absolute() or root.resolve() != root:
        raise RuntimeError("Use an absolute canonical personal workspace")

    def checked(path):
        if not path.resolve().is_relative_to(root):
            raise RuntimeError("Path escapes workspace: " + str(path))
        return path

    source = checked(root / "code/vllm-ascend/vllm_ascend/device_allocator/camem.py")
    artifacts = checked(root / "artifacts")
    artifacts.mkdir(exist_ok=True)
    backup = checked(artifacts / "camem-pageable.before.py")
    manifest = checked(artifacts / "camem-pageable-install.json")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.restore:
        state = json.loads(manifest.read_text())
        if digest != state["after"] or hashlib.sha256(backup.read_bytes()).hexdigest() != BASE:
            raise RuntimeError("Source or backup changed; inspect before restoring")
        source.write_bytes(backup.read_bytes())
        manifest.unlink()
        print("CAMEM_PAGEABLE_RESTORED")
        return
    if manifest.exists():
        state = json.loads(manifest.read_text())
        if digest != state["after"] or hashlib.sha256(backup.read_bytes()).hexdigest() != BASE:
            raise RuntimeError("Installed source or backup changed")
        print("CAMEM_PAGEABLE_ALREADY_INSTALLED")
        return
    if digest != BASE:
        raise RuntimeError("Unsupported CaMem source hash: " + digest)
    text = raw.decode()
    if text.count(OLD) != 1:
        raise RuntimeError("Unexpected allocation anchor")
    updated = text.replace(OLD, NEW, 1).encode()
    ast.parse(updated)
    if backup.exists() and backup.read_bytes() != raw:
        raise RuntimeError("Existing backup differs")
    backup.write_bytes(raw)
    temporary = checked(source.with_name(source.name + ".pageable-tmp"))
    temporary.write_bytes(updated)
    temporary.chmod(source.stat().st_mode & 0o777)
    os.replace(temporary, source)
    manifest.write_text(json.dumps({"before": BASE, "after": hashlib.sha256(updated).hexdigest(),
                                    "source": str(source), "backup": str(backup)}, indent=2))
    print("CAMEM_PAGEABLE_INSTALLED")


if __name__ == "__main__":
    main()
