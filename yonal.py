def qaysi_model(savol):
    s = savol.lower()
    kod_sozlar = ["kod", "python", "django", "xato", "funksiya", "fayl", "terminal", "bot yarat"]
    tarjima_sozlar = ["tarjima", "inglizcha", "translate"]
    if any(w in s for w in tarjima_sozlar):
        return "tarjima"
    if any(w in s for w in kod_sozlar):
        return "kod"
    return "til"

if __name__ == "__main__":
    for savol in ["Salom", "Python kod yoz", "Buni inglizchaga tarjima qil", "Samarkand haqida ayt"]:
        print(savol, "->", qaysi_model(savol))
