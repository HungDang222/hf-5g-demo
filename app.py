import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat  # Nếu upload .mat
from tensorflow.keras.models import load_model
from cleverhans.tf2.attacks.projected_gradient_descent import projected_gradient_descent  # Cho attacks

# Load model từ local (hoặc HF Hub: load_model("hf://your-username/your-model"))
MODEL_PATH = "./model/student_model_distilled.keras"
model = load_model(MODEL_PATH)

def predict_channel(pilot_matrix, eps=0.0, attack_type="None"):
    # pilot_matrix: np.array (612, 14) từ upload
    pilot = np.expand_dims(np.expand_dims(pilot_matrix, 0), -1)  # Shape: (1, 612, 14, 1)
    
    if eps > 0 and attack_type == "PGD":  # Ví dụ chỉ PGD, mở rộng nếu cần
        adv_pilot = projected_gradient_descent(model, pilot, eps=eps, eps_iter=0.01, nb_iter=20,
                                               clip_min=pilot.min(), clip_max=pilot.max())
        pred = model.predict(adv_pilot[0])  # Predict trên adv
        title_adv = f'Predicted Channel (PGD Attack, ε={eps})'
    else:
        pred = model.predict(pilot)
        title_adv = 'Predicted Channel (Clean)'
    
    # Tính MSE (giả sử actual = pilot cho demo; thay bằng real nếu có)
    mse = np.mean((pred[0, :, :, 0] - pilot[0, :, :, 0]) ** 2)
    
    # Plot heatmap
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].imshow(pilot[0, :, :, 0], cmap='Paired', aspect=0.05)
    axs[0].set_title('Pilot Input (612x14)')
    axs[0].set_xlabel('OFDM Symbols')
    axs[0].set_ylabel('Subcarriers')
    
    axs[1].imshow(pred[0, :, :, 0], cmap='Paired', aspect=0.05)
    axs[1].set_title(title_adv)
    axs[1].set_xlabel('OFDM Symbols')
    
    plt.tight_layout()
    plt.close(fig)  # Gradio sẽ render
    return fig, f"MSE: {mse:.4f} | Shape: {pred.shape}"

# Gradio Interface
demo = gr.Interface(
    fn=predict_channel,
    inputs=[
        gr.Image(type="numpy", shape=(612, 14), label="Upload Pilot Matrix (612x14 heatmap hoặc .mat)"),
        gr.Slider(0, 3, step=0.1, value=0, label="Epsilon (Attack Strength)"),
        gr.Dropdown(["None", "PGD"], value="None", label="Attack Type (e.g., PGD for Robustness Test)")
    ],
    outputs=[gr.Plot(label="Visualization"), gr.Textbox(label="Metrics & MSE")],
    title="🚀 5G Channel Estimation Demo: Giảm Nhiễu Sóng Với Defensive Distillation",
    description="Upload ma trận pilot (612 subcarriers x 14 OFDM symbols) để dự đoán channel. Test adversarial attacks để xem robustness!"
)

if __name__ == "__main__":
    demo.launch(share=True)  # Share=True tạo public link tạm thời