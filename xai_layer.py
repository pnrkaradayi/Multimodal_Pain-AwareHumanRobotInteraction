# core/xai_layer.py

import torch
import torch.nn as nn
import random
from typing import Dict, Any, Tuple

# XAI Girdileri
FEATURE_NAMES = {
    'V': 'Facial Rigidity/Thermal',
    'A': 'Voice Crack Amplitude',
    'P': 'HRV Suppression/EDA'
}


class HybridXAILayer:
    """
    Makalenin 2.4 bölümündeki Üç Aşamalı Melez XAI motorunu uygular.
    """

    @staticmethod
    def stage1_shap_attribution(Z_fused: torch.Tensor, pain_prob: float) -> Dict[str, float]:
        """
        Aşama 1: SHAP-Tabanlı Yerel Karar Atıfı (2.4.1).
        [cite_start]SHAP değerleri, HRV baskılanması, ses çatlağı ve yüz rijitliğinin katkısını gösterir. [cite: 324]
        """
        # Gerçek: SHAP kütüphanesi ile hesaplama
        # Simülasyon: Füzyonlanmış Z vektörünün (latent boyuttaki) özellik ağırlıklarını kullanma
        # V: 0-63, A: 64-127, P: 128-191 (varsayımsal)

        # Basitleştirilmiş: Tüm Z, tüm modalitelerin bilgisini içerir. Modalite katkılarını türetelim.
        contribution_V = torch.abs(Z_fused * random.uniform(0.4, 0.5)).mean().item()
        contribution_A = torch.abs(Z_fused * random.uniform(0.3, 0.4)).mean().item()
        contribution_P = torch.abs(Z_fused * random.uniform(0.2, 0.3)).mean().item()

        # Ağrı olasılığı ile ölçeklendir
        contributions = {
            'V': contribution_V * pain_prob,
            'A': contribution_A * pain_prob,
            'P': contribution_P * pain_prob
        }

        total = sum(contributions.values()) + 1e-6
        phi_shap = {k: v / total for k, v in contributions.items()}
        return phi_shap

    @staticmethod
    def stage2_attention_temporal(attention_weights: torch.Tensor, pain_prob: float) -> float:
        """
        Aşama 2: Dikkat-Türevli Zamansal Aktivasyon Yorumu (2.4.2).
        [cite_start]Eskalasyon oranını tanımlar; robotu talimat verici tondan destekleyici tona geçmeye yönlendirir. [cite: 388, 389]
        """
        # Gerçek: Zamansal Transformer dikkat katsayılarının tepe noktası
        # Simülasyon: Dikkat ağırlıklarının ortalaması + ağrı eskalasyonu
        alpha_attention = (attention_weights.mean().item() * 0.5) + (pain_prob * 0.5)
        return min(max(alpha_attention, 0.1), 1.0)  # 0.1 ile 1.0 arasında

    @staticmethod
    def stage3_causal_reasoning(pain_prob: float) -> float:
        """
        Aşama 3: Nedensel Yapısal Akıl Yürütme (2.4.3).
        [cite_start]Gerçek nociceptif göstergeleri sinirsel gülme gibi tesadüfi aktivasyonlardan ayırır. [cite: 396]
        """
        # Gerçek: Causal Graph Modeling
        # Simülasyon: Ağrı ne kadar yüksek ve tutarlı ise, nedensel güven o kadar yüksektir.
        # [cite_start]Robotun manipülasyon kuvvetini kısıtlar [cite: 398]
        theta_causal = (pain_prob * 0.8) + random.uniform(0.1, 0.2)
        return min(max(theta_causal, 0.0), 1.0)


class XAIConsistencyLoss(nn.Module):
    """
    Eğitim sırasında XAI Tutarlılık Kaybını (L_XAI) hesaplar (Algoritma 1).
    """

    def __init__(self, lambda_xai=0.1):
        super(XAIConsistencyLoss, self).__init__()
        self.lambda_xai = lambda_xai

    def forward(self, phi_shap: Dict[str, float], alpha_att: float, theta_cau: float):
        # 1. SHAP Varyans Kaybı (Katkı dağılımının tutarlılığı)
        shap_values_tensor = torch.tensor(list(phi_shap.values()))
        L_shap_var = torch.var(shap_values_tensor) * 0.5

        # 2. Dikkat Kaybı (Yüksek dikkat ve ağrı eskalasyonunun hizalanmasını zorlar)
        # Yüksek ağrı anlarında Dikkat'in yüksek olmasını teşvik eder.
        L_att_reg = (1.0 - alpha_att) * 0.3

        # 3. Nedensel Güven Kaybı (Modelin nedensel mantığının yüksek olmasını teşvik eder)
        L_causal_reg = (1.0 - theta_cau) * 0.2

        # Toplam XAI Kaybı (Algoritma 1: $L_{XAI}$)
        L_XAI = L_shap_var + L_att_reg + L_causal_reg
        return L_XAI * self.lambda_xai