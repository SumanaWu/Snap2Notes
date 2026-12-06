"""Real CPU Paddle detection/recognition; run after downloading OCR weights."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.runtime_support import configure_environment
configure_environment()
from PIL import Image,ImageDraw
from export.font_support import glyph_font
from ocr.ocr_backends import PaddleOCRBackend


def main():
    font=glyph_font(42)
    if font is None:raise RuntimeError('Install DejaVu Sans or Arial for the synthetic test fixture')
    with tempfile.TemporaryDirectory(prefix='notes 测试 ') as directory:
        path=Path(directory)/'测试 photo.png'
        picture=Image.new('RGB',(900,280),'white');draw=ImageDraw.Draw(picture)
        draw.text((40,45),'Portable Notes',font=font,fill='black')
        draw.text((40,145),'Text and formulas',font=font,fill='black');picture.save(path)
        lines=PaddleOCRBackend().recognize(path)
        assert 'portable' in ' '.join(line['text'] for line in lines).lower(),lines
        assert all(line['words'] for line in lines),lines
        assert all(len(word['bbox'])==4 for line in lines for word in line['words'])
        print(f'Paddle CPU OCR passed: {len(lines)} lines, '+str(sum(len(line['words']) for line in lines))+' words')


if __name__=='__main__':main()
