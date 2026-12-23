import shutil
from pathlib import Path

ROOT = Path(r"F:\LECTURES\IT\semester7\IT Project 1")
PROJECT = ROOT / "Multi-Site-Surveillance"
DFIRE = PROJECT / "data" / "fire_smoke" / "raw" / "dfire"

# 1) Rewrite data.yaml with the new location
yaml_text = f"""path: {DFIRE.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: fire
  1: smoke
"""
(DFIRE / "data.yaml").write_text(yaml_text, encoding="utf-8")
print("✅ data.yaml updated")

# 2) Copy test videos into the project
src_videos = ROOT / "Data" / "Fire Detection" / "Videos" / "Videos"
dst_videos = PROJECT / "videos"
if src_videos.exists():
    for f in src_videos.glob("*.mp4"):
        shutil.copy2(f, dst_videos / f.name)
    print(f"✅ Videos copied: {len(list(dst_videos.glob('*.mp4')))}")
else:
    print("⚠️ Videos folder not found:", src_videos)