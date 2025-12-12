import csv
import matplotlib.pyplot as plt
import os

# ===== 설정 =====
CSV_PATH = "train_combine/log.csv"          # 같은 폴더에 있으면 그대로 사용
OUT_IMAGE = "loss_plot_combine.png"  # 저장될 그래프 이미지 이름
TITLE = "WaveGAN Fine-Tuning on Animal Sounds (1:2 learning ratio between generator and discriminator)"
steps = []
g_losses = []
d_losses = []

# ===== CSV 읽기 =====
with open(CSV_PATH, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        steps.append(int(row["step"]))
        g_losses.append(float(row["G_loss"]))
        d_losses.append(float(row["D_loss"]))

# ===== 그래프 그리기 (색상 지정 ❌) =====
plt.figure()
plt.plot(steps, g_losses, label="Generator Loss")
plt.plot(steps, d_losses, label="Discriminator Loss")
plt.xlabel("Training Steps")
plt.ylabel("Loss Value")
plt.title(
    "WaveGAN Fine-Tuning on Animal Sounds\n"
    "(10× Lower Learning Rate + Frozen Discriminator)",
    pad=20
)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.legend()
plt.grid(True)

# ===== 저장 =====
plt.savefig(OUT_IMAGE, dpi=300)
plt.close()

print("✅ 그래프 저장 완료:", os.path.abspath(OUT_IMAGE))
