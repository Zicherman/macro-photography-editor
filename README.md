# עורך מאקרו

מנוע עריכה אוטומטי לתמונות מאקרו של חרקים. שלב 1: המנוע, בלי חלונות.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m macro_editor IMG_1234.CR3 -o edited
```

- נפתחים CR3 ועוד סוגי RAW, JPEG, TIFF ו-PNG.
- `--eye X Y` מסמן את העין (0 עד 1, מהפינה השמאלית העליונה), ו-`--facing left|right` את כיוון המבט.
- `--tiff` שומר 16 ביט, ו-`--no-crop` שומר בלי חיתוך.
- בהרצה הראשונה יורד מודל הזיהוי (כ-180MB). אחרי זה אין צורך באינטרנט.
- קובץ המקור לא משתנה, ושום קובץ קיים לא נדרס.

בדיקות: `pip install pytest`, ואז `python -m pytest`.
