import os, shutil, subprocess, tarfile
from dotenv import load_dotenv
load_dotenv()
archive = "nse_agent_migration.tar.gz"
with tarfile.open(archive, "w:gz") as t:
    for p in ["data_cache", "training/nse_train.jsonl", "training/nse_val.jsonl", ".env"]:
        if os.path.exists(p):
            t.add(p)
# db dump
db = os.getenv("DATABASE_URL")
if db:
    subprocess.run(["pg_dump", db, "-f", "nse_db_dump.sql"], check=False)
    if os.path.exists("nse_db_dump.sql"):
        with tarfile.open(archive, "a:gz") as t:
            t.add("nse_db_dump.sql")
print("exported", archive)
