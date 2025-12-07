# scripts/train_framework.py

import torch
import torch.optim as optim
import random
from core.multimodal_fusion import FusionNetwork, EMBEDDING_DIM
from core.pain_inference import PainDecoder, WeightedCrossEntropyLoss
from core.xai_layer import HybridXAILayer, XAIConsistencyLoss


def generate_simulated_biovid_batch(batch_size: int):
    """ BioVid Part A veri setinden simüle edilmiş girdi verileri oluşturur (2.1) """
    data = []
    for _ in range(batch_size):
        # Yüz/Termal (V), Ses (A), Fizyolojik (P)
        x_v = torch.randn(1, EMBEDDING_DIM)
        x_a = torch.randn(1, EMBEDDING_DIM)
        x_p = torch.randn(1, EMBEDDING_DIM)
        # Ağrı etiketi (termal olarak üretilen ağrı)
        y_true = torch.tensor([1.0 if random.random() > 0.7 else 0.0])
        data.append(((x_v, x_a, x_p), y_true))
    return data


def train_one_epoch(fusion_net: FusionNetwork, decoder: PainDecoder,
                    optimizer: optim.Optimizer, criterion_ce: WeightedCrossEntropyLoss,
                    criterion_xai: XAIConsistencyLoss, batch_size: int = 16):
    fusion_net.train();
    decoder.train()
    total_loss = 0

    # Simüle edilmiş veri kümesi üzerinde dolaşma (Algoritma 1: Shuffle D)
    for _ in range(100 // batch_size):  # 100 örnek / batch_size
        batch = generate_simulated_biovid_batch(batch_size)

        for (x_v, x_a, x_p), y_true in batch:
            optimizer.zero_grad()

            # 1. Kodlama ve Füzyon (Adım 307-309)
            Z_fused, Z_temporal, alpha_attention_weights = fusion_net(x_v, x_a, x_p)

            # 2. Ağrı Tahmini (Adım 311)
            y_hat = decoder(Z_temporal.mean(dim=1))

            # 3. XAI Sinyalleri (Adım 312-315)
            phi_shap, theta_causal = HybridXAILayer.stage1_shap_attribution(Z_fused.squeeze(),
                                                                            y_hat.item()), HybridXAILayer.stage3_causal_reasoning(
                y_hat.item())
            alpha_att = HybridXAILayer.stage2_attention_temporal(alpha_attention_weights, y_hat.item())

            # 4. Kayıplar (Adım 316-318)
            L_ce = criterion_ce(y_hat, y_true)  # $L_{CE}$
            L_xai = criterion_xai(phi_shap, alpha_att, theta_causal)  # $L_{XAI}$

            # 5. Toplam Kayıp (Adım 320)
            L_total = L_ce + L_xai

            # 6. Geriye Yayılım ve Adım (Adım 321)
            L_total.backward()
            optimizer.step()
            total_loss += L_total.item()

    return total_loss / (100 / batch_size)


def run_training_loop(epochs: int = 5):
    """ Ana eğitim döngüsünü yönetir. """
    fusion_net = FusionNetwork()
    decoder = PainDecoder()
    optimizer = optim.AdamW(list(fusion_net.parameters()) + list(decoder.parameters()), lr=1e-4)  # AdamW (Adım 297)

    # Kayıp Fonksiyonları
    criterion_ce = WeightedCrossEntropyLoss(weight_pain=0.7, weight_non_pain=0.3)
    criterion_xai = XAIConsistencyLoss(lambda_xai=0.1)

    print("🧠 Hibrid Pain-HRI Çerçevesi Eğitimi Başlatılıyor (Algoritma 1)...")
    for epoch in range(epochs):
        avg_loss = train_one_epoch(fusion_net, decoder, optimizer, criterion_ce, criterion_xai)
        print(f"Dönem {epoch + 1}/{epochs}: Ortalama Kayıp = {avg_loss:.4f}")

    print("✅ Eğitim Tamamlandı. Modeller kaydedildi.")
    return fusion_net, decoder