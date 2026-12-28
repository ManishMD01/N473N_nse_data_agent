import argparse
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MAX_GITHUB_FILE_SIZE = 100 * 1024 * 1024
AUTO_COMMIT_MESSAGE = "Auto-sync generated training data"
FIXED_OUTPUTS = (
    Path("training/nse_train.jsonl"),
    Path("training/nse_val.jsonl"),
    Path("training/Modelfile"),
)


def git(*args, check=True):
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )


def generated_files():
    paths = {ROOT / relative for relative in FIXED_OUTPUTS}
    outputs = ROOT / "training" / "outputs"
    if outputs.is_dir():
        paths.update(path for path in outputs.rglob("*") if path.is_file())
    for path in (ROOT / "training").glob("nse-custom-llm*"):
        if path.is_file():
            paths.add(path)
        elif path.is_dir():
            paths.update(item for item in path.rglob("*") if item.is_file())
    result = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            path.resolve().relative_to(ROOT)
        except ValueError:
            continue
        result.append(path)
    return sorted(result)


def unpushed_commit_subjects():
    branch = git("branch", "--show-current").stdout.strip()
    if not branch:
        raise RuntimeError("Could not determine the current Git branch")
    remote_ref = f"origin/{branch}"
    exists = git("rev-parse", "--verify", remote_ref, check=False)
    if exists.returncode:
        return None
    commits = git("log", "--format=%s", f"{remote_ref}..HEAD")
    return commits.stdout.splitlines()


def remote_push_pending():
    subjects = unpushed_commit_subjects()
    return bool(subjects) and all(subject == AUTO_COMMIT_MESSAGE for subject in subjects)


def sync_once(stable_paths, push_pending):
    subjects = unpushed_commit_subjects()
    if subjects is None:
        print("No origin tracking ref is available; skipping automatic sync.", flush=True)
        can_push = False
    else:
        can_push = all(subject == AUTO_COMMIT_MESSAGE for subject in subjects)
        if subjects and not can_push:
            print("Local commits are ahead of origin; generated data will be committed locally, but not pushed until those commits are synced.", flush=True)
        elif subjects:
            push_pending = True

    staged = git("diff", "--cached", "--quiet", check=False)
    if staged.returncode not in (0, 1):
        print("Could not inspect the Git index; skipping this sync.", flush=True)
        return push_pending
    if staged.returncode == 1:
        print("Staged changes already exist; leaving the index untouched.", flush=True)
    elif stable_paths:
        relative_paths = [str(path.relative_to(ROOT)) for path in stable_paths]
        git("add", "--", *relative_paths)
        changed = git("diff", "--cached", "--quiet", check=False)
        if changed.returncode == 1:
            try:
                git("commit", "-m", AUTO_COMMIT_MESSAGE)
            except subprocess.CalledProcessError:
                git("reset", "--", *relative_paths, check=False)
                raise
            print("Committed generated training data.", flush=True)
            push_pending = True
        elif changed.returncode not in (0, 1):
            print("Could not inspect staged changes; skipping commit.", flush=True)

    if push_pending and can_push:
        pushed = git("push", "origin", "HEAD", check=False)
        if pushed.returncode == 0:
            print("Pushed local commits to origin.", flush=True)
            return False
        print(pushed.stderr.strip() or "Push failed; will retry.", flush=True)
        return True
    return push_pending


def main():
    parser = argparse.ArgumentParser(
        description="Continuously commit and push generated training artifacts."
    )
    parser.add_argument("--interval", type=float, default=30,
                        help="Seconds between scans (default: 30)")
    parser.add_argument("--settle-seconds", type=float, default=10,
                        help="Wait this long after a file stops changing (default: 10)")
    args = parser.parse_args()
    if args.interval <= 0 or args.settle_seconds < 0:
        parser.error("--interval must be positive and --settle-seconds cannot be negative")

    try:
        git("rev-parse", "--show-toplevel")
        push_pending = remote_push_pending()
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        raise SystemExit(f"Git setup error: {exc}") from exc

    print("Watching generated training artifacts; press Ctrl+C to stop.", flush=True)
    observations = {}
    try:
        while True:
            now = time.monotonic()
            stable_paths = []
            current = {}
            for path in generated_files():
                stat = path.stat()
                if stat.st_size >= MAX_GITHUB_FILE_SIZE:
                    print(f"Skipping {path.relative_to(ROOT)}: GitHub rejects files of 100 MiB or more.", flush=True)
                    continue
                fingerprint = (stat.st_size, stat.st_mtime_ns)
                previous = observations.get(path)
                first_seen = now if previous is None or previous[0] != fingerprint else previous[1]
                current[path] = (fingerprint, first_seen)
                if now - first_seen >= args.settle_seconds:
                    stable_paths.append(path)
            observations = current
            try:
                push_pending = sync_once(stable_paths, push_pending)
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or exc.stdout or str(exc)).strip()
                print(f"Git operation failed; will retry: {detail}", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped training artifact sync.", flush=True)


if __name__ == "__main__":
    main()