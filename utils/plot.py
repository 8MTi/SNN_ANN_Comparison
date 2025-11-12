# utils/plot.py
import matplotlib.pyplot as plt
import os
import numpy as np

def save_plots(ann_hist, snn_hist, ann_e, snn_e, name):
    os.makedirs('results', exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    epochs = range(1, len(ann_hist) + 1)
    ax1.plot(epochs, [x[1] for x in ann_hist], 'b-o', label='ANN')
    ax1.plot(epochs, [x[1] for x in snn_hist], 'r-s', label='SNN')
    ax1.set_title('Test Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy %')
    ax1.legend()
    ax1.grid()

    # Tránh mất cột khi năng lượng quá nhỏ
    ann_val = ann_e / 1e3  # đổi sang nJ
    snn_val = max(snn_e / 1e3, 1e-6)  # đảm bảo không bằng 0

    ax2.bar(['ANN', 'SNN'], [ann_val, snn_val], color=['blue', 'orange'])
    ax2.set_title('Energy per Sample')
    ax2.set_ylabel('nJ')

    # Nếu chênh lệch quá lớn → dùng thang log để hiển thị rõ
    if ann_val / snn_val > 100:
        ax2.set_yscale('log')
        ax2.set_ylabel('nJ (log scale)')

    plt.tight_layout()
    plt.savefig(f"results/{name}.png")
    plt.close()
