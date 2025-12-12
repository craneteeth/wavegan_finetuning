import os
import glob
import subprocess

BASE = "/home/ec2-user/wavegan-master"
DIR = "train_combine"

# -----------------------------------------------------------
print("=== CURRENT TRAINING STEP ===")
# -----------------------------------------------------------
ckpts = glob.glob(f"{BASE}/{DIR}/model.ckpt-*.index")
if ckpts:
    latest = sorted(ckpts, key=os.path.getmtime, reverse=True)[0]
    step = latest.split("ckpt-")[-1].replace(".index", "")
    print("Step:", step)
else:
    print("Waiting for checkpoint...")


# -----------------------------------------------------------
print("\n=== LATEST TRAINING LOG ===")
# -----------------------------------------------------------
logfile = f"{BASE}/train.log"
if os.path.exists(logfile):
    with open(logfile, "r") as f:
        lines = f.readlines()
    for line in lines[-5:]:
        print(line.rstrip())
else:
    print("Training starting...")


# -----------------------------------------------------------
print("\n=== LATEST INCEPTION SCORE ===")
# -----------------------------------------------------------
incept_log = f"{BASE}/inception.log"
if os.path.exists(incept_log):
    with open(incept_log, "r") as f:
        lines = f.readlines()

    # Keep only lines matching "Incept" or "Done"
    filtered = [l for l in lines if ("Incept" in l or "Done" in l)]
    if filtered:
        for line in filtered[-3:]:
            print(line.rstrip())
    else:
        print("Waiting for inception score...")
else:
    print("Waiting for inception score...")


# -----------------------------------------------------------
print("\n=== PREVIEW AUDIO FILES ===")
# -----------------------------------------------------------
preview = glob.glob(f"{BASE}/{DIR}/preview/*.wav")
if preview:
    latest_preview = sorted(preview, key=os.path.getmtime, reverse=True)[:3]
    for p in latest_preview:
        print(os.path.basename(p))
else:
    print("No preview files yet...")


# -----------------------------------------------------------
print("\n=== PROCESSES RUNNING ===")
# -----------------------------------------------------------
try:
    ps_output = subprocess.check_output(["ps", "aux"], text=True).splitlines()
    count = sum("train_wavegan" in line and "grep" not in line for line in ps_output)
    print("Active processes:", count)
except Exception:
    print("Could not check processes.")


print("\n✓ Training is running in background!")
print("Re-run this script anytime to check progress.")
