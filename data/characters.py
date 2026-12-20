"""
Character vocabularies and index mappings for Javanese and Sundanese CRNN OCR models.
"""

from __future__ import annotations

# Javanese Unicode Script Map
JAWA_CHARS: dict[str, str] = {
    # Consonants (Nglegena)
    "\uA9B2": "ha", "\uA9A4": "na", "\uA995": "ca", "\uA9AB": "ra", "\uA98F": "ka",
    "\uA9A2": "da", "\uA9A0": "ta", "\uA9B1": "sa", "\uA9AE": "wa", "\uA9AD": "la",
    "\uA9A5": "pa", "\uA99D": "dha", "\uA997": "ja", "\uA9AA": "ya", "\uA99A": "nya",
    "\uA9A9": "ma", "\uA992": "ga", "\uA9A7": "ba", "\uA99B": "tha", "\uA994": "nga",
    # Additional Murda, Mahaprana, and Special Consonants
    "\uA990": "qa",            # Ka sasak (ꦐ)
    "\uA991": "ka_murda",      # (ꦑ)
    "\uA993": "ga_murda",      # (ꦓ)
    "\uA996": "ca_murda",      # (ꦖ)
    "\uA998": "ja_murda",      # (ꦘ)
    "\uA999": "ja_mahaprana",  # (ꦙ)
    "\uA99C": "tha_murda",     # (ꦜ)
    "\uA99E": "dha_murda",     # (ꦞ)
    "\uA99F": "na_murda",      # (ꦟ)
    "\uA9A1": "ta_murda",      # (ꦡ)
    "\uA9A3": "da_mahaprana",  # (ꦣ)
    "\uA9A6": "pa_murda",      # (ꦦ)
    "\uA9A8": "ba_murda",      # (ꦨ)
    "\uA9AC": "ra_agung",      # (ꦬ)
    "\uA9AF": "sa_murda",      # (ꦯ)
    "\uA9B0": "sa_mahaprana",  # (ꦰ)
    # Digits
    "\uA9D0": "angka_0", "\uA9D1": "angka_1", "\uA9D2": "angka_2", "\uA9D3": "angka_3",
    "\uA9D4": "angka_4", "\uA9D5": "angka_5", "\uA9D6": "angka_6", "\uA9D7": "angka_7",
    "\uA9D8": "angka_8", "\uA9D9": "angka_9",
    # Sandhangan (Vowels/Diacritics)
    "\uA9B6": "wulu",      # i (e.g. gi, ti, ri)
    "\uA9B8": "suku",      # u (e.g. tu, ru)
    "\uA9BA": "taling",    # é
    "\uA9BC": "pepet",     # ê
    "\uA9C0": "pangkon",   # killer (ends word consonant)
    "\uA981": "cecak",     # ng (final consonant)
    "\uA982": "layar",     # r (final consonant)
    "\uA983": "wignyan",   # h (final consonant)
    # New Sandhangan (Vowels/Medials/Modifiers)
    "\uA9B4": "tarung",        # o / long vowel modifier (ꦴ)
    "\uA9BE": "pengkal",       # medial y (ꦾ)
    "\uA9BF": "cakra",         # medial r (ꦿ)
    "\uA9BD": "cakra_keret",   # medial re (ꦽ)
    "\uA9B3": "cecak_telu",    # sound modifier (꦳)
    "\uA9BB": "dirga_mure",    # vowel sign ai (ꦻ)
    "\uA9B7": "wulu_melik",    # vowel sign i dirga (ꦷ)
    "\uA9B9": "suku_mendut",   # vowel sign u dirga (ꦹ)
    "\uA9B5": "tolong",        # vowel sign tolong (ꦵ)
    "\uA980": "panyangga",     # cecak muan (ꦀ)
    # Swara Vowels
    "\uA984": "swara_a",
    "\uA986": "swara_i",
    "\uA988": "swara_u",
    "\uA98C": "swara_e",
    "\uA98E": "swara_o",
    "\uA985": "swara_i_mahaprana", # (ꦅ)
    "\uA987": "swara_i_dirga",     # (ꦇ)
    "\uA989": "pa_cerek",          # (ꦉ)
    "\uA98A": "nga_lelet",         # (ꦊ)
    "\uA98B": "nga_lelet_raswadi", # (ꦋ)
    "\uA98D": "swara_ai",          # (ꦍ)
    # Javanese Punctuation
    "\uA9C1": "rerenggan_left",     # (꧁)
    "\uA9C2": "rerenggan_right",    # (꧂)
    "\uA9C3": "pada_andap",         # (꧃)
    "\uA9C4": "pada_madya",         # (꧄)
    "\uA9C5": "pada_luhur",         # (꧅)
    "\uA9C6": "pada_windu",         # (꧆)
    "\uA9C7": "pada_pangkat",       # Colon/number marker (꧇)
    "\uA9C8": "pada_lingsa",        # Comma (꧈)
    "\uA9C9": "pada_lungsi",        # Period (꧉)
    "\uA9CA": "pada_adeg",          # (꧊)
    "\uA9CB": "adeg_adeg",          # Paragraph start (꧋)
    "\uA9CC": "piseleh_left",       # (꧌)
    "\uA9CD": "piseleh_right",      # (꧍)
    "\uA9DE": "pada_tirta_tumetes", # (꧞)
    "\uA9DF": "pada_isen_isen",     # (꧟)
    "?": "tanda_tanya",         # Question mark
}

# Sundanese Unicode Script Map
SUNDA_CHARS: dict[str, str] = {
    # Swara (Vowels)
    "\u1B83": "swara_a", "\u1B84": "swara_i", "\u1B85": "swara_u", "\u1B86": "swara_e_accent",
    "\u1B87": "swara_o", "\u1B88": "swara_e", "\u1B89": "swara_eu",
    # Ngalagena (Consonants)
    "\u1B8A": "nga_ka", "\u1B8B": "nga_qa", "\u1B8C": "nga_ga", "\u1B8D": "nga_nga",
    "\u1B8E": "nga_ca", "\u1B8F": "nga_ja", "\u1B90": "nga_za", "\u1B91": "nga_nya",
    "\u1B92": "nga_ta", "\u1B93": "nga_da", "\u1B94": "nga_na", "\u1B95": "nga_pa",
    "\u1B96": "nga_fa", "\u1B97": "nga_va", "\u1B98": "nga_ba", "\u1B99": "nga_ma",
    "\u1B9A": "nga_ya", "\u1B9B": "nga_ra", "\u1B9C": "nga_la", "\u1B9D": "nga_wa",
    "\u1B9E": "nga_sa", "\u1B9F": "nga_xa", "\u1BA0": "nga_ha",
    # Digits
    "\u1BB0": "digit_0", "\u1BB1": "digit_1", "\u1BB2": "digit_2", "\u1BB3": "digit_3",
    "\u1BB4": "digit_4", "\u1BB5": "digit_5", "\u1BB6": "digit_6", "\u1BB7": "digit_7",
    "\u1BB8": "digit_8", "\u1BB9": "digit_9",
    # Rarangken (Vowel/Consonant signs)
    "\u1BA4": "rarangken_panghulu",    # i
    "\u1BA5": "rarangken_pamepet",     # e
    "\u1BA8": "rarangken_panolong",    # o
    "\u1BA1": "rarangken_panyuku",     # u
    "\u1BA3": "rarangken_paneleng",    # é
    "\u1BA6": "rarangken_paneuleung",  # eu
    "\u1B80": "rarangken_panyecek",    # ng
    "\u1B81": "rarangken_panglayar",   # r
    "\u1B82": "rarangken_pangwisad",   # h
    "\u1BAC": "rarangken_pamingkal",   # y
    "\u1BAD": "rarangken_panyakra",    # r
    "\u1BAE": "rarangken_panyiku",     # l
    "\u1BAF": "rarangken_paten",       # killer
}

class ScriptVocab:
    def __init__(self, script_type: str):
        self.script_type = script_type.lower()
        if self.script_type == "jawa":
            self.char_to_label = JAWA_CHARS
        elif self.script_type == "sunda":
            self.char_to_label = SUNDA_CHARS
        else:
            raise ValueError(f"Unknown script: {script_type}")
        
        self.label_to_char = {v: k for k, v in self.char_to_label.items()}
        
        # Sort labels alphabetically for deterministic indices
        self.labels = sorted(self.char_to_label.values())
        
        # Mappings (0 to N-1)
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}
        self.idx_to_label = {i: label for i, label in enumerate(self.labels)}
        
        self.num_classes = len(self.labels)
        
    def text_to_labels(self, text: str) -> list[str]:
        """Labels for every character of `text` the vocab knows, in Unicode order.

        Characters outside the vocab (e.g. spaces for Javanese, which has no
        space class) are skipped, so the result is exactly what a perfect model
        could emit for this image.
        """
        return [self.char_to_label[ch] for ch in text if ch in self.char_to_label]

    def encode_string(self, text_list: list[str]) -> list[int]:
        """Convert a list of labels to a list of integer indices."""
        return [self.label_to_idx[lbl] for lbl in text_list]
        
    def decode_indices(self, indices: list[int]) -> list[str]:
        """Convert a list of integer indices to a list of labels."""
        return [self.idx_to_label[idx] for idx in indices if idx in self.idx_to_label]

    def decode_to_unicode(self, indices: list[int]) -> str:
        """Convert a list of integer indices to a combined Unicode string."""
        chars = []
        for idx in indices:
            if idx in self.idx_to_label:
                lbl = self.idx_to_label[idx]
                chars.append(self.label_to_char.get(lbl, lbl))
        return "".join(chars)
