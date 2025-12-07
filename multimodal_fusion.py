# core/multimodal_fusion.py

import torch
import torch.nn as nn

# Sabitler
EMBEDDING_DIM = 64
LATENT_DIM = 128
SEQUENCE_LENGTH = 16
HEADS = 4


class MultimodalEncoders(nn.Module):
    """
    Makalenin 2.2 bölümündeki E_V, E_A, E_P derin kodlayıcılarını simüle eder.
    """

    def __init__(self):
        super(MultimodalEncoders, self).__init__()
        # [cite_start]E_V (Görsel - Facial-only ViT): 0.84 Accuracy [cite: 479]
        self.encoder_V = nn.Sequential(nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM), nn.ReLU())
        # E_A (İşitsel - Audio Prosody): Simüle edilmiş kodlayıcı
        self.encoder_A = nn.Sequential(nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM), nn.ReLU())
        # [cite_start]E_P (Fizyolojik - EMG/EDA/ECG): 0.78 Accuracy (EMG-only) [cite: 479]
        self.encoder_P = nn.Sequential(nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM), nn.ReLU())

    def forward(self, x_v, x_a, x_p):
        F = self.encoder_V(x_v)
        Au = self.encoder_A(x_a)
        P = self.encoder_P(x_p)
        return F, Au, P


class CrossAttentionFusion(nn.Module):
    """
    Çapraz Dikkat Katmanlarını kullanarak modaliteler arasında koşullu bağımlılık sağlar (2.2).
    """

    def __init__(self):
        super(CrossAttentionFusion, self).__init__()
        # Çapraz Dikkat: Fikir, bir modalitenin diğer modalitelere dikkat etmesi.
        self.cross_attn_V = nn.MultiheadAttention(embed_dim=EMBEDDING_DIM, num_heads=HEADS, batch_first=True)
        self.cross_attn_A = nn.MultiheadAttention(embed_dim=EMBEDDING_DIM, num_heads=HEADS, batch_first=True)

        # Pozisyonel Kodlama: Ağrı eskalasyon yollarını taklit eder (2.2)
        self.positional_encoding = nn.Parameter(torch.randn(1, SEQUENCE_LENGTH, EMBEDDING_DIM))

        self.fusion_feed_forward = nn.Sequential(
            nn.Linear(EMBEDDING_DIM * 3, LATENT_DIM),
            nn.ReLU()
        )

    def forward(self, F, Au, P):
        # Tüm modaliteleri bir diziye dönüştür
        F_seq = F.unsqueeze(1)
        Au_seq = Au.unsqueeze(1)
        P_seq = P.unsqueeze(1)

        # Örnek Çapraz Dikkat: Görsel, Fizyolojik ve İşitsel'e dikkat eder
        query = F_seq
        key_value = torch.cat([Au_seq, P_seq], dim=1)

        attn_output_F, attn_weights_F = self.cross_attn_V(query=query, key=key_value, value=key_value)

        # Basit Birleştirme ve Yükseltme (Z - Denklem 1)
        Z_fused_raw = torch.cat([attn_output_F.squeeze(1), Au, P], dim=-1)
        Z_fused = self.fusion_feed_forward(Z_fused_raw)

        # Zamansal Kodlama (Temporal Augment)
        Z_temporal = Z_fused.unsqueeze(1) + self.positional_encoding[:, :1, :]
        return Z_fused, Z_temporal, attn_weights_F.mean(dim=1)


class FusionNetwork(nn.Module):
    """ Ana füzyon ağını birleştirir. """

    def __init__(self):
        super(FusionNetwork, self).__init__()
        self.encoders = MultimodalEncoders()
        self.fusion = CrossAttentionFusion()

    def forward(self, x_v, x_a, x_p):
        F, Au, P = self.encoders(x_v, x_a, x_p)
        Z_fused, Z_temporal, attn_weights = self.fusion(F, Au, P)
        return Z_fused, Z_temporal, attn_weights