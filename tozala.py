import re, sys
for fayl in sys.argv[1:]:
    kod = open(fayl).read()
    kod = re.sub(chr(12304) + "entity-([^" + chr(166) + "]+)" + chr(166) + "[^" + chr(12305) + "]+" + chr(12305), r"\1", kod)
    open(fayl, "w").write(kod)
print("tozalndi")
