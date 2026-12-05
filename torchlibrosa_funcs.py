"""مولّد تلقائياً — مكتبة torchlibrosa لـ APL.

مكتبة torchlibrosa للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية torchlibrosa، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TORCHLIBROSA_FUNCS = {
    "تورتشليبروسا_اوجمينتاتيون_أسقط_ستريبيس": "torchlibrosa.augmentation.DropStripes",
    "تورتشليبروسا_اوجمينتاتيون_أسقط_ستريبيس_ترانسفورم_شريحة": "torchlibrosa.augmentation.DropStripes.transform_slice",
    "تورتشليبروسا_اوجمينتاتيون_أسقط_ستريبيس_فوروارد": "torchlibrosa.augmentation.DropStripes.forward",
    "تورتشليبروسا_اوجمينتاتيون_سبيك_اوجمينتاتيون": "torchlibrosa.augmentation.SpecAugmentation",
    "تورتشليبروسا_اوجمينتاتيون_سبيك_اوجمينتاتيون_فوروارد": "torchlibrosa.augmentation.SpecAugmentation.forward",
    "تورتشليبروسا_ستفت_DFT": "torchlibrosa.stft.DFT",
    "تورتشليبروسا_ستفت_DFT_أساس": "torchlibrosa.stft.DFTBase",
    "تورتشليبروسا_ستفت_DFT_أساس_دفت_ماتريكس": "torchlibrosa.stft.DFTBase.dft_matrix",
    "تورتشليبروسا_ستفت_DFT_أساس_يدفت_ماتريكس": "torchlibrosa.stft.DFTBase.idft_matrix",
    "تورتشليبروسا_ستفت_DFT_دفت": "torchlibrosa.stft.DFT.dft",
    "تورتشليبروسا_ستفت_DFT_ردفت": "torchlibrosa.stft.DFT.rdft",
    "تورتشليبروسا_ستفت_DFT_يدفت": "torchlibrosa.stft.DFT.idft",
    "تورتشليبروسا_ستفت_DFT_يردفت": "torchlibrosa.stft.DFT.irdft",
    "تورتشليبروسا_ستفت_ISTFT": "torchlibrosa.stft.ISTFT",
    "تورتشليبروسا_ستفت_ISTFT_فوروارد": "torchlibrosa.stft.ISTFT.forward",
    "تورتشليبروسا_ستفت_ISTFT_ينيت_ريل_يماج_كونف": "torchlibrosa.stft.ISTFT.init_real_imag_conv",
    "تورتشليبروسا_ستفت_ISTFT_ينيت_وفيرلاب_أضف_نافذة": "torchlibrosa.stft.ISTFT.init_overlap_add_window",
    "تورتشليبروسا_ستفت_ISTFT_ينيت_ونكس_مودوليس": "torchlibrosa.stft.ISTFT.init_onnx_modules",
    "تورتشليبروسا_ستفت_STFT": "torchlibrosa.stft.STFT",
    "تورتشليبروسا_ستفت_STFT_فوروارد": "torchlibrosa.stft.STFT.forward",
    "تورتشليبروسا_ستفت_ديبوج": "torchlibrosa.stft.debug",
    "تورتشليبروسا_ستفت_سبيكتروجرام": "torchlibrosa.stft.Spectrogram",
    "تورتشليبروسا_ستفت_سبيكتروجرام_فوروارد": "torchlibrosa.stft.Spectrogram.forward",
    "تورتشليبروسا_ستفت_سكالار": "torchlibrosa.stft.Scalar",
    "تورتشليبروسا_ستفت_سكالار_فوروارد": "torchlibrosa.stft.Scalar.forward",
    "تورتشليبروسا_ستفت_لوجميل_صفّي_بانك": "torchlibrosa.stft.LogmelFilterBank",
    "تورتشليبروسا_ستفت_لوجميل_صفّي_بانك_بوير_إلى_دب": "torchlibrosa.stft.LogmelFilterBank.power_to_db",
    "تورتشليبروسا_ستفت_لوجميل_صفّي_بانك_فوروارد": "torchlibrosa.stft.LogmelFilterBank.forward",
    "تورتشليبروسا_ستفت_ماجفاس": "torchlibrosa.stft.magphase",
    "تورتشليبروسا_ستفت_ينفرام": "torchlibrosa.stft.Enframe",
    "تورتشليبروسا_ستفت_ينفرام_بوير_إلى_دب": "torchlibrosa.stft.Enframe.power_to_db",
    "تورتشليبروسا_ستفت_ينفرام_فوروارد": "torchlibrosa.stft.Enframe.forward",
}

TORCHLIBROSA_CONSTS = {
}

IMPORT_MODULES = ['torchlibrosa', 'torchlibrosa.augmentation', 'torchlibrosa.stft']
IMPORT_CHECK = r"(?<![\w.])(?:torchlibrosa)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TORCHLIBROSA_HELP = [
    "# torchlibrosa - مكتبة torchlibrosa للغة APL",
]

_TORCHLIBROSA_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _torchlibrosa_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TORCHLIBROSA_CONSTS:
        return TORCHLIBROSA_CONSTS[word]
    if word in TORCHLIBROSA_FUNCS:
        return TORCHLIBROSA_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TORCHLIBROSA_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TORCHLIBROSA_TOKEN.sub(_torchlibrosa_replace, text)
