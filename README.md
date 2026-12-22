# עורך מאקרו

תוכנה שעורכת אוטומטית תמונות מאקרו של חרקים ונותנת לבחור בין ארבע גרסאות.

## הפעלה ב-Windows

לחיצה כפולה על `Macro Editor.bat`. צריך Python 3.10 עד 3.13. בפעם הראשונה מותקנים הרכיבים, וזה לוקח כמה דקות.
אם משהו נכשל, הפרטים נשמרים ב-`%LOCALAPPDATA%\MacroEditor\log.txt`.

## שורת פקודה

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
