import spacy_stanza
from transformers import pipeline

# =========================
# NLP VE MODEL YÜKLEME
# =========================
nlp = spacy_stanza.load_pipeline("tr")

classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    framework="pt"
)

# =========================
# SABİTLER
# =========================
REFLEXIVE_PRONOUNS = {"kendisi", "kendileri", "kendisini", "kendilerini", "kendisine", "kendilerine"}
PERSONAL_PRONOUNS = {"o", "onu", "ona","onun","onda", "ondan", "onlar", "onları", "onlara", "onlarda", "onlardan", "bu", "şu"}
PRONOUNS = PERSONAL_PRONOUNS.union(REFLEXIVE_PRONOUNS)

def is_plural(token_text, token_obj=None):
    if token_obj and "Plur" in token_obj.morph.get("Number"): return True
    plurals = {"onlar", "onları","onların", "onlara", "onlarda", "onlardan", "kendileri", "kendilerini", "kendilerine"}
    return token_text.lower() in plurals

# =========================
# ADAY TOPLAMA
# =========================
def collect_candidates(sentences, current_sent_idx, pronoun_token, last_resolution=None):
    candidates = {}
    logs = []
    pron_text = pronoun_token.text.lower()
    pron_is_plural = is_plural(pron_text, pronoun_token)
    
    for back in range(current_sent_idx, -1, -1):
        sent = sentences[back]
        base_weight = 1.0 / (current_sent_idx - back + 1)

        # --- 1. VE BAĞLACI KURALI ---
        for i in range(len(sent)):
            if i + 2 < len(sent):
                t1, m, t2 = sent[i], sent[i+1], sent[i+2]
                if t1.pos_ in {"NOUN", "PROPN"} and m.text.lower() == "ve" and t2.pos_ in {"NOUN", "PROPN"}:
                    combined = f"{t1.text} ve {t2.text}"
                    if pron_is_plural:
                        c_score = base_weight + 0.6
                        candidates[combined] = c_score
                        logs.append(f"👨‍👩‍👦 {combined} birleşik adayı (Baz: {c_score:.2f})")

        # --- 2. TEKİL ADAYLAR VE NOKTALAMA TABANLI BONUSLAR ---
        for tok in sent:
            if tok.pos_ not in {"NOUN", "PROPN"}: continue
            
            score = base_weight
            
            # --- NOKTALAMA TABANLI CÜMLE BAŞI TESPİTİ ---
            is_start = False
            if tok.i == 0: # Mutlak başlangıç
                is_start = True
            else:
                # Bir önceki token bir nokta, ünlem veya soru işareti mi?
                prev_tok = tok.doc[tok.i - 1]
                if prev_tok.text in {".", "!", "?"}:
                    is_start = True
            
            if is_start:
                score += 0.3
                logs.append(f"🔝 {tok.text} cümle başı bonusu (+0.3)")
            
            # DİĞER BONUSLAR
            if tok.pos_ == "PROPN":
                score += 0.5
                logs.append(f"⭐ {tok.text} özel isim (+0.5)")
            if "nsubj" in tok.dep_:
                score += 0.4
                logs.append(f"👑 {tok.text} özne (+0.4)")

            # ARDIŞIK ZİNCİR BONUSU
            if last_resolution:
                prev_p, prev_r = last_resolution
                if prev_p == pron_text and tok.text == prev_r and tok.pos_ == "PROPN":
                    score += 0.3
                    logs.append(f"🔄 {tok.text} zincir bonusu (+0.3)")

            # SAYI UYUMU FİLTRESİ
            if pron_is_plural:
                if not is_plural(tok.text, tok): continue
            else:
                if is_plural(tok.text, tok): continue

            candidates[tok.text] = max(candidates.get(tok.text, 0), score)
            logs.append(f"✅ {tok.text} eklendi (Baz: {score:.2f})")

    return candidates, logs

# =========================
# ANA ÇÖZÜMLEYİCİ (resolve_pronouns fonksiyonu aynı kalıyor)
# =========================
def resolve_pronouns(text):
    doc = nlp(text)
    sentences = list(doc.sents)
    results, full_logs = [], []
    last_resolved_context = None

    for i, sent in enumerate(sentences):
        current_sentence_nouns = {t.text for t in sent if t.pos_ in {"NOUN", "PROPN"}}
        contains_pronoun = any(t.pos_ == "PRON" and t.text.lower() in PRONOUNS for t in sent)
        resolved_in_this_sentence = []

        for tok in sent:
            if tok.pos_ == "PRON" and tok.text.lower() in PRONOUNS:
                pron_lower = tok.text.lower()
                candidates, candidate_logs = collect_candidates(sentences, i, tok, last_resolved_context)

                if pron_lower not in REFLEXIVE_PRONOUNS:
                    for noun in current_sentence_nouns:
                        if noun in candidates:
                            candidates.pop(noun)
                            candidate_logs.append(f"🚫 {noun} elendi (Aynı cümle kısıtı)")

                for resolved_ref in resolved_in_this_sentence:
                    if " ve " in resolved_ref:
                        parts = resolved_ref.split(" ve ")
                        for part in parts:
                            if part in candidates:
                                candidates.pop(part)
                                candidate_logs.append(f"🚫 {part} elendi (Parça kısıtı)")

                if not candidates:
                    results.append((tok.text, "BULUNAMADI"))
                    last_resolved_context = None
                    continue

                clf = classifier(tok.text, candidate_labels=list(candidates.keys()), hypothesis_template="Bu zamir {} ifadesine işaret eder.")
                scored = sorted([(l, s, s + candidates[l]) for l, s in zip(clf["labels"], clf["scores"])], key=lambda x: x[2], reverse=True)
                best = scored[0][0]
                
                resolved_in_this_sentence.append(best)
                results.append((tok.text, best))
                last_resolved_context = (pron_lower, best)

                model_logs = [f"🤖 {n}: Final={f:.2f} (Model: {m:.2f} + Baz: {candidates[n]:.2f})" for n, m, f in scored]
                full_logs.append({"zamir": tok.text, "detay": candidate_logs + model_logs, "final": best})
        
        if not contains_pronoun: last_resolved_context = None

    return results, full_logs