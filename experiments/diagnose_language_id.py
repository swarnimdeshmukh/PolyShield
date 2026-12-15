
from pathlib import Path

import fasttext

MODEL_PATH = Path("models/language_id/lid.176.ftz")

SAMPLES = {
    "sw": (
        "Usalama wa kompyuta ni muhimu kwa kulinda mifumo ya habari. "
        "Mashirika yanapaswa kutumia uthibitishaji wa watumiaji."
    ),
    "mr": (
        "संगणक सुरक्षा माहिती प्रणालींचे संरक्षण करण्यासाठी महत्त्वाची आहे. "
        "संस्थांनी वापरकर्त्यांची ओळख पडताळली पाहिजे."
    ),
    "hi": (
        "कंप्यूटर सुरक्षा सूचना प्रणालियों की रक्षा के लिए महत्वपूर्ण है। "
        "संस्थाओं को उपयोगकर्ताओं की पहचान सत्यापित करनी चाहिए।"
    ),
    "bn": (
        "কম্পিউটার নিরাপত্তা তথ্য ব্যবস্থা রক্ষা করার জন্য গুরুত্বপূর্ণ। "
        "প্রতিষ্ঠানগুলোর ব্যবহারকারীর পরিচয় যাচাই করা উচিত।"
    ),
    "ur": (
        "کمپیوٹر کی حفاظت معلوماتی نظاموں کے تحفظ کے لیے اہم ہے۔ "
        "اداروں کو صارفین کی شناخت کی تصدیق کرنی چاہیے۔"
    ),
    "pt": (
        "A segurança informática é importante para proteger sistemas "
        "de informação. As organizações devem verificar a identidade."
    ),
    "it": (
        "La sicurezza informatica è importante per proteggere i sistemi "
        "informativi. Le organizzazioni devono verificare l'identità."
    ),
    "am": (
        "የኮምፒውተር ደህንነት የመረጃ ስርዓቶችን ለመጠበቅ አስፈላጊ ነው። "
        "ድርጅቶች የተጠቃሚዎችን ማንነት ማረጋገጥ አለባቸው።"
    ),
    "km": (
        "សុវត្ថិភាពកុំព្យូទ័រមានសារៈសំខាន់សម្រាប់ការពារប្រព័ន្ធព័ត៌មាន។ "
        "អង្គការគួរតែផ្ទៀងផ្ទាត់អត្តសញ្ញាណអ្នកប្រើប្រាស់។"
    ),
}

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = fasttext.load_model(str(MODEL_PATH))

    print("\nRAW FASTTEXT LANGUAGE IDENTIFICATION")
    print("=" * 65)

    for expected, text in SAMPLES.items():
        labels, probabilities = model.predict(text.replace("\n", " "), k=5)

        print(f"\nExpected language: {expected}")
        for label, probability in zip(labels, probabilities):
            predicted = label.removeprefix("__label__")
            print(f"  {predicted:<8} {float(probability):.4f}")

if __name__ == "__main__":
    main()
