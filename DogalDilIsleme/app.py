import streamlit as st
from pronoun_resolution import resolve_pronouns

# =========================
# SAYFA AYARLARI
# =========================
st.set_page_config(
    page_title="Türkçe Zamir Çözümleme", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Sidebar - Bilgi Paneli
with st.sidebar:
    st.title("⚙️ Sistem Bilgisi")
    st.info("""
    **Yöntem:** Hibrit Analiz
    1. **NLP:** Stanza (Morphology & Dependency)
    2. **Kural:** Dilbilgisi & Uzaklık Filtreleri
    3. **AI:** mDeBERTa-v3 (Semantik Doğrulama)
    """)
    st.divider()
    st.write("💡 *İpucu: 'Log' panelinden hangi ismin neden elendiğini görebilirsiniz.*")

# Ana Başlık
st.title("🧠 Türkçe Zamir–İsim Çözümleme Sistemi")
st.markdown("---")

# Metin Giriş Alanı
text = st.text_area(
    "📄 Analiz edilecek metni giriniz:",
    height=200,
    placeholder="Örnek: Ali okula gitti. Ayşe onu gördü. Mehmet onu selamladı."
)

# Çözümleme Butonu
if st.button("🔍 Zamirleri ve Referansları Bul"):
    if not text.strip():
        st.warning("Lütfen bir metin giriniz.")
    else:
        with st.spinner("NLP ve Yapay Zeka modelleri çalıştırılıyor..."):
            try:
                # DİKKAT: resolve_pronouns artık iki değer döndürüyor (results, full_logs)
                results, logs = resolve_pronouns(text)
                
                # Ekranı iki sütuna bölüyoruz
                col1, col2 = st.columns([1, 1])

                with col1:
                    st.subheader("✅ Çözümleme Sonuçları")
                    if not results:
                        st.info("Metinde işlenebilir bir zamir bulunamadı.")
                    else:
                        for pronoun, ref in results:
                            # Başarılı sonuçlar için görsel kutucuklar
                            st.success(f"**Zamir:** `{pronoun}`  \n**Referans:** `{ref}`")

                with col2:
                    st.subheader("📜 Karar Analiz Günlüğü (Logs)")
                    if not logs:
                        st.write("Log kaydı oluşturulamadı.")
                    else:
                        for entry in logs:
                            # Her zamir için açılır bir panel (Expander)
                            with st.expander(f"Zamir: '{entry['zamir']}' Süreci"):
                                st.markdown("**Aday Belirleme ve Filtreleme:**")
                                for line in entry['detay']:
                                    if "❌" in line or "🚫" in line:
                                        st.write(f'<span style="color:red">{line}</span>', unsafe_allow_html=True)
                                    elif "✅" in line:
                                        st.write(f'<span style="color:green">{line}</span>', unsafe_allow_html=True)
                                    else:
                                        st.write(line)
                                
                                st.divider()
                                st.markdown(f"🏆 **Nihai Karar:** `{entry['final']}`")

            except Exception as e:
                st.error(f"Bir hata oluştu: {e}")

# Alt Bilgi
st.markdown("---")
st.caption("Kural tabanlı filtreleme + mDeBERTa Zero-Shot Classification")