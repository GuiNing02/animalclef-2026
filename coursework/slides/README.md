# Editable course talk

Open `presentation.pptx` in PowerPoint or LibreOffice Impress and fill the
blank cover fields. The 10 slides follow the identification pipeline and include Chinese speaker notes. The diagrams and charts
use editable PowerPoint objects. The photo panels and Kaggle screenshot are
embedded images.

The generator uses Python 3.10 and `python-pptx==1.0.2`. Install
Noto Sans CJK SC for the same typography as the checked PDF render.

```bash
python coursework/slides/make_slides.py --figures coursework/paper/figures --output presentation.pptx
```
