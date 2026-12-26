import os, tarfile, subprocess
from dotenv import load_dotenv
load_dotenv()
archive = "nse_agent_migration.tar.gz"
with tarfile.open(archive, "r:gz") as t:
    t.extractall(".")
db = os.getenv("DATABASE_URL")
if db and os.path.exists("nse_db_dump.sql"):
    subprocess.run(["psql", db, "-f", "nse_db_dump.sql"], check=False)
print("imported")
