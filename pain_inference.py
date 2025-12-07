# core/pain_inference.py

import torch
import torch.nn as nn
from core.multimodal_fusion import LATENT_DIM


class PainDecoder(nn.Module):
    """
    Multimodal gömmelerden ağrı olasılığını ($\hat{y}$) tahmin eder (2.3).
    """

    def __init__(self):
        super(PainDecoder, self).__init__()

        # Denklem 2: $\hat{y} = \sigma(W_{d}Z + b)$
        self.W_d = nn.Parameter(torch.randn(LATENT_DIM, 1))
        self.b = nn.Parameter(torch.randn(1))

    def forward(self, Z_final):
        # Z_final: Zamanla birleştirilmiş, son gömme vektörü.
        logit = torch.matmul(Z_final, self.W_d) + self.b
        # Lojistik aktivasyon (Denklem 2'deki $\sigma$)
        y_hat = torch.sigmoid(logit).squeeze()
        return y_hat


class WeightedCrossEntropyLoss(nn.Module):
    """
    Sınıf ağırlıklı çapraz entropi kaybı (Denklem 3).
    Sınıf ağırlıkları $\omega_1$ ve $\omega_0$ veri kümesi dengesizliğini dengeler (2.3).
    """

    def __init__(self, weight_pain=0.7, weight_non_pain=0.3):
        super(WeightedCrossEntropyLoss, self).__init__()
        self.w1 = weight_pain  # $\omega_1$
        self.w0 = weight_non_pain  # $\omega_0$

    def forward(self, y_hat, y_true):
        # y_true: Ağrı etiketi (0 veya 1)
        # $L = - \omega_1 \cdot y \log \hat{y} - \omega_0 \cdot (1-y)\log (1-\hat{y})$
        epsilon = 1e-12
        y_hat = torch.clamp(y_hat, epsilon, 1.0 - epsilon)

        L_pain = -self.w1 * y_true * torch.log(y_hat)
        L_non_pain = -self.w0 * (1 - y_true) * torch.log(1 - y_hat)

        return (L_pain + L_non_pain).mean()