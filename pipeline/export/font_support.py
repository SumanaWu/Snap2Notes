"""Portable TeX fonts; operating-system font paths are optional user configuration."""
from __future__ import annotations
import os
from pathlib import Path
from PIL import ImageFont


def font_command(command,value):
    if any(c in value for c in '{}%\n\r'):raise ValueError('Font name/path contains unsupported TeX characters')
    path=Path(value).expanduser()
    if path.is_file():
        path=path.resolve()
        return '\\'+command+'[Path={'+path.parent.as_posix()+'/}]{'+path.name+'}'
    if '\\' in value:raise ValueError('Font file not found: '+value)
    return '\\'+command+'{'+value+'}'


def latex_font_setup(text_font=None,cjk_font=None):
    text_font=text_font or os.environ.get('NOTES_TEXT_FONT')
    cjk_font=cjk_font or os.environ.get('NOTES_CJK_FONT')
    text=font_command('setmainfont',text_font) if text_font else r'''\IfFontExistsTF{LibertinusSerif-Regular.otf}
  {\setmainfont{LibertinusSerif-Regular.otf}[BoldFont=LibertinusSerif-Bold.otf,ItalicFont=LibertinusSerif-Italic.otf,BoldItalicFont=LibertinusSerif-BoldItalic.otf]}
  {\setmainfont{texgyretermes-regular.otf}[BoldFont=texgyretermes-bold.otf,ItalicFont=texgyretermes-italic.otf,BoldItalicFont=texgyretermes-bolditalic.otf]}'''
    cjk=font_command('setCJKmainfont',cjk_font) if cjk_font else r'\setCJKmainfont{FandolSong-Regular.otf}[BoldFont=FandolSong-Bold.otf]'
    return text+'\n'+cjk


def glyph_font(size):
    requested=os.environ.get('NOTES_GLYPH_FONT')
    windir=Path(os.environ.get('WINDIR','C:/Windows'))
    candidates=[requested,'DejaVuSans.ttf',str(windir/'Fonts/arial.ttf'),
                '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
                '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in candidates:
        if not path:continue
        try:return ImageFont.truetype(path,size)
        except OSError:continue
    return None


def reportlab_font_candidates():
    windir=Path(os.environ.get('WINDIR','C:/Windows'))
    return [os.environ.get('NOTES_PDF_FONT',''),*[str(windir/'Fonts'/name) for name in ['arialuni.ttf','msyh.ttc','simsun.ttc','simhei.ttf']],
            '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
