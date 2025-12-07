# main_simulation.py

import torch
import numpy as np
import time
from scripts.train_framework import run_training_loop, EMBEDDING_DIM
from core.xai_layer import HybridXAILayer
from control.robotic_controller import RoboticBehaviorController
from core.multimodal_fusion import FusionNetwork
from core.pain_inference import PainDecoder


def generate_online_input(t: int, max_frames: int):
    """ Online çıkarım için ağrı eskalasyonu simülasyonu. """
    # t=max_frames/2'de zirve yapan ağrı
    pain_intensity = np.clip(np.sin(t * np.pi / max_frames) * 1.5, 0.5, 1.5)

    x_v = torch.randn(1, EMBEDDING_DIM) * pain_intensity * 0.9
    x_a = torch.randn(1, EMBEDDING_DIM) * pain_intensity * 0.7
    x_p = torch.randn(1, EMBEDDING_DIM) * pain_intensity * 1.1
    return x_v, x_a, x_p


def run_online_inference(fusion_net: FusionNetwork, decoder: PainDecoder, frames: int = 20):
    """
    Online Çıkarım ve Açıklanabilir Kontrol Döngüsü (Algoritma 2).
    """
    controller = RoboticBehaviorController()
    fusion_net.eval();
    decoder.eval()

    print("\n" + "=" * 75)
    print("🤖 ONLINE ÇIKARIM ve AÇIKLANABİLİR KONTROL BAŞLATILIYOR (Algoritma 2)")
    print("=" * 75)

    print(f"| Çerçeve | P.Olasılığı | $\\alpha_{{att}}$ | $\\theta_{{cau}}$ | Robot Eylemi ($\\pi_{{robot}}$) |")
    print("-" * 75)

    for t in range(1, frames + 1):
        x_v, x_a, x_p = generate_online_input(t, frames)

        with torch.no_grad():
            # 1. Füzyon ve Tahmin (Adım 361)
            Z_fused, Z_temporal, alpha_attention_weights = fusion_net(x_v, x_a, x_p)
            pain_prob = decoder(Z_temporal.mean(dim=1)).item()

            # 2. Hibrid XAI Sinyalleri (Adım 363-365)
            phi_shap = HybridXAILayer.stage1_shap_attribution(Z_fused.squeeze(), pain_prob)
            alpha_att = HybridXAILayer.stage2_attention_temporal(alpha_attention_weights, pain_prob)
            theta_cau = HybridXAILayer.stage3_causal_reasoning(pain_prob)

            # 3. Karar Geçitleme ve Eylem (Adım 367)
            action, explanation = controller.get_action_and_explanation(pain_prob, phi_shap, alpha_att, theta_cau)

        # Çıktı
        print(f"| {t:7} | {pain_prob:10.2f} | {alpha_att:5.2f} | {theta_cau:5.2f} | {action:30.30} |")

        if explanation:
            print(f"| {'':12} **Açıklama**: {explanation.replace('\n', ' ').strip()}")

        time.sleep(0.3)

    print("-" * 75)
    print("Simülasyon Tamamlandı.")


if __name__ == "__main__":
    # Eğitim döngüsünü çalıştır
    fusion_model, decoder_model = run_training_loop(epochs=3)

    # Online çıkarımı çalıştır
    run_online_inference(fusion_model, decoder_model, frames=20)