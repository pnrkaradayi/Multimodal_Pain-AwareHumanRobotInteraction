# control/robotic_controller.py

from typing import Dict, Tuple
from core.xai_layer import FEATURE_NAMES

# Eşikler
P_ALERT_THRESHOLD = 0.65
TAU_ATT_THRESHOLD = 0.75
TAU_CAU_THRESHOLD = 0.80


class RoboticBehaviorController:
    """
    XAI sinyallerini kullanarak gerçek zamanlı robotik kararları kontrol eder.
    Açıklanabilirlik, bu tasarımda aktif komut mantığıdır (2.4.4).
    """

    def __init__(self):
        self.p_alert = P_ALERT_THRESHOLD
        self.tau_att = TAU_ATT_THRESHOLD
        self.tau_cau = TAU_CAU_THRESHOLD

    def get_action_and_explanation(self, pain_prob: float, phi_shap: Dict[str, float], alpha_att: float,
                                   theta_cau: float) -> Tuple[str, str]:
        """
        Üç Aşamalı XAI sinyallerini kullanarak robotun eylem politikasını ($\pi_{robot}$) belirler (Denklem 4).
        """
        # Karar Geçitleme (Algoritma 2'deki temel kontrol sentezi)
        if (pain_prob > self.p_alert and
                theta_cau > self.tau_cau and
                alpha_att > self.tau_att):

            # YÜKSEK GÜVENİLİR AĞRI (Kısıtlayıcı Eylem)
            max_contributor_key = max(phi_shap, key=phi_shap.get)
            contributor_name = FEATURE_NAMES[max_contributor_key]

            # Causal çıktılar hareket ve ses tekniklerini kısıtlar (2.4.3)
            action = f"ACİL EYLEM: {contributor_name} baskın kanıt. Manipülasyon gücü %50 düşürüldü, 10 saniye Mola."
            explanation = self._format_explanation(pain_prob, contributor_name, phi_shap[max_contributor_key],
                                                   alpha_att, theta_cau, "Kısıtlayıcı Destek")
            return action, explanation

        elif pain_prob > self.p_alert or alpha_att > 0.6:
            # ŞÜPHELİ ESKALASYON (Soruşturucu Eylem)
            action = "ARA EYLEM: Rahatsızlık/Eskalasyon Sinyali. Hızı yavaşlat, Empatik Tonla sorgula."
            return action, ""

        elif pain_prob < 0.3 and (theta_cau > 0.9 or alpha_att > 0.9):
            # Tutarsız Sinyaller (Algoritma 2: inconsistent)
            return "GÜVENLİK TUTUŞU: Sinyal tutarsızlığı. Klinik uzmanı uyarılıyor.", ""

        else:
            # NORMAL İŞLETİM
            return "Normal İşletim: Destekleyici etkileşime devam ediliyor.", ""

    def _format_explanation(self, p_prob: float, contributor: str, weight: float, att: float, cau: float,
                            policy: str) -> str:
        """
        İnsan tarafından okunabilir açıklamayı biçimlendirir.
        """
        explanation = f"**{policy} Kararı** (P.Olasılık: {p_prob:.2f}):\n"
        explanation += f" - 🧠 NEDENSEL ONAY: $\\theta_{{cau}}$ ({cau:.2f}) > {self.tau_cau} (Yüksek Güven)\n"
        explanation += f" - ⏱️ ESKALASYON SİNYALİ: $\\alpha_{{att}}$ ({att:.2f}) > {self.tau_att} (Zamanında Tepki)\n"
        explanation += f" - 🎯 EN BÜYÜK KANIT (SHAP): **{contributor}** ({weight * 100:.1f}\%)."
        return explanation