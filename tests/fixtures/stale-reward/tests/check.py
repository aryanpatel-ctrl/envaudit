from pathlib import Path

out = Path("/app/out.txt")
if out.exists() and out.read_text().strip() == "12":
    Path("/logs/verifier/reward.txt").write_text("1")
