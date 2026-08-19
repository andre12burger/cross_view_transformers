import cv2
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

def main():
    frames_dir = Path("logs/visualizacoes/experimento_01/frames")
    paths = sorted(list(frames_dir.glob("*_composite.png")))
    
    if not paths:
        print("Nenhuma imagem gerada ainda. Rode o gerador no docker primeiro.")
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(16, 6), facecolor="#1c1c1c")
    fig.canvas.manager.set_window_title("Explorador de Navegação do Robô")
    ax.axis("off")
    
    idx = [0]
    img_display = ax.imshow(cv2.cvtColor(cv2.imread(str(paths[0])), cv2.COLOR_BGR2RGB))
    title = ax.set_title(f"Cena 1 / {len(paths)}", color="white", fontsize=12)

    def update():
        img_display.set_data(cv2.cvtColor(cv2.imread(str(paths[idx[0]])), cv2.COLOR_BGR2RGB))
        title.set_text(f"Cena {idx[0] + 1} / {len(paths)}")
        fig.canvas.draw_idle()

    def next_f(event=None):
        if idx[0] < len(paths) - 1:
            idx[0] += 1
            update()

    def prev_f(event=None):
        if idx[0] > 0:
            idx[0] -= 1
            update()
            
    def on_key(event):
        if event.key in ("right", "d"): next_f()
        elif event.key in ("left", "a"): prev_f()

    ax_prev = fig.add_axes([0.40, 0.05, 0.08, 0.08])
    ax_next = fig.add_axes([0.52, 0.05, 0.08, 0.08])
    btn_prev = Button(ax_prev, "◀ Anterior", color="#2e2e2e", hovercolor="#484848")
    btn_next = Button(ax_next, "Próximo ▶", color="#2e2e2e", hovercolor="#484848")
    btn_prev.label.set_color("white")
    btn_next.label.set_color("white")
    
    btn_prev.on_clicked(prev_f)
    btn_next.on_clicked(next_f)
    fig.canvas.mpl_connect("key_press_event", on_key)
    
    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.show()

if __name__ == "__main__":
    main()