"""Offline administration of versioned, dedicated local SQLite directories."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from . import history
from .support import ACTION_SCHEMA, CASES, decide

SNAPSHOT = "instamart.db"
ACTIONS = "actions.sqlite3"
STAMP = "volume-v1.json"
BACKUP = "backup-v1.json"


def canonical(path):
    p = Path(path)
    if (not p.is_absolute() or p.resolve() != p or ".." in p.parts
            or str(p).startswith(("//", "\\\\"))):
        raise ValueError("Absolute local directory required")
    return p


def read_only(path):
    db = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True, timeout=.25)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(volume):
    volume = canonical(volume)
    for name in (STAMP, SNAPSHOT, ACTIONS):
        p = volume / name
        if not p.is_file() or p.is_symlink() or p.resolve().parent != volume:
            raise ValueError
    if ((volume / STAMP).read_bytes() != b"portfolio-synthetic-v1"
            or digest(volume / SNAPSHOT) != history.PINS[history.DB]):
        raise ValueError
    with closing(read_only(volume / ACTIONS)) as db:
        schema = db.execute("SELECT sql FROM sqlite_master WHERE name='actions'").fetchone()
        expected = ACTION_SCHEMA.replace("IF NOT EXISTS ", "")
        if (schema != (expected,) or db.execute("PRAGMA quick_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA user_version").fetchone() != (1,)):
            raise ValueError
        valid = {c.business_key:(decide(c)[0], c.paise) for c in CASES.values()}
        for key, action, paise in db.execute("SELECT business_key,action,paise FROM actions"):
            if valid.get(key) != (action,paise):
                raise ValueError
    return volume


def inventory(folder):
    return {n:digest(folder / n) for n in (STAMP,SNAPSHOT,ACTIONS)}


def fresh(folder):
    folder = canonical(folder)
    # Never reuse or overwrite an old generation, even if incomplete.
    folder.mkdir(mode=0o700, exist_ok=False)
    return folder


def init(folder):
    target = fresh(folder)
    (target / SNAPSHOT).write_bytes(history.verified(history.DB))
    with closing(sqlite3.connect(target / ACTIONS)) as db, db:
        db.execute(ACTION_SCHEMA)
        db.execute("PRAGMA user_version=1")
    (target / STAMP).write_bytes(b"portfolio-synthetic-v1")
    return check(target)


def copy_generation(source, destination, *, restore=False):
    src = check(source)
    if restore:
        stamp = src / BACKUP
        if (stamp.is_symlink() or json.loads(stamp.read_text("utf8")) != inventory(src)):
            raise ValueError
    elif (src / BACKUP).exists():
        raise ValueError
    if canonical(destination).is_relative_to(src):
        raise ValueError
    dst = fresh(destination)
    # Immutable pinned input is byte-identical. SQLite backup captures the action transaction.
    (dst / SNAPSHOT).write_bytes((src / SNAPSHOT).read_bytes())
    with closing(read_only(src / ACTIONS)) as old, closing(sqlite3.connect(dst / ACTIONS)) as new:
        old.backup(new)
    (dst / STAMP).write_bytes((src / STAMP).read_bytes())
    check(dst)
    if not restore:
        (dst / BACKUP).write_text(json.dumps(inventory(dst),sort_keys=True),encoding="utf8")
    return dst


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("init","check","backup","restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        if args.action in ("init","check"):
            if args.destination is not None:
                raise ValueError
            (init if args.action=="init" else check)(args.source)
        else:
            if args.destination is None:
                raise ValueError
            copy_generation(args.source,args.destination,restore=args.action=="restore")
    except (OSError,sqlite3.Error,ValueError):
        parser.exit(1,"Storage operation refused or unavailable. Check paths, integrity and permissions.\n")
    print("Storage",args.action,"verified")


if __name__ == "__main__":
    main()
