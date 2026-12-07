"""Iteration-4 reference answers for the new web photos (run from pipeline/evaluation/iter4).

Hand transcriptions of the openly licensed photos listed in SOURCES.md, in the iteration-3 reference format
(see ../iter3/README.md).  `web` photos are held out from tuning (only aggregate numbers are looked at);
`frozen2` photos were chosen in advance (the first 7 names by sha256) and are scored once, at milestone N8.
White chalk on a dark board counts as the base ink ("black").
"""
import hashlib
import json
from pathlib import Path


def L(text, color='black', **kw):
    d = {'text': text}
    if color != 'black':
        d['color'] = color
    d.update(kw)
    return d


refs = {}


def ref(name, group, kind, lines, styles=(), arrows=(), figures=()):
    refs[name] = dict(image=f'images/{group}/{name}.jpg', set=group, kind=kind, lines=lines, styles=list(styles),
                      arrows=list(arrows), figures=list(figures), layout_checks=[])


# ---------------------------------------------------------------- web (held out)
ref('n01_chinese_blackboard', 'web', 'blackboard', [
    L('維基百科教育專案：'),
    L('如何運用維基百科在教室'),
    L('進行課程'),
], styles=[{'type': 'underline', 'text': '維基百科教育專案', 'color': 'blue'}])

ref('n02_edit_graph_whiteboard', 'web', 'whiteboard', [
    L('% del.', 'red'),
    L('test', 'red'),
    L('edit group', 'red'),
    L('min # of edits before.', 'red'),
], figures=[{'type': 'axes_plot', 'labels': ['% del.', 'test', '1']}])

ref('n04_slopes_chalk', 'web', 'blackboard', [
    L('(2,4)', 'yellow'),
    L('(1,3)', 'green'),
    L('(0,3)'),
    L('(3,3)'),
    L('(1,2)', 'yellow'),
    L('(4,2)'),
    L('(0,2)'),
    L('G'),
    L('(0,1)'),
    L('(-1,0) (0,0) (1,0) (2,0) (3,0) (4,0)'),
], figures=[{'type': 'axes_plot', 'labels': ['(0,0)', '(1,0)', '(2,4)', '(4,2)']}])

ref('n05_data_notes_whiteboard', 'web', 'whiteboard', [
    L('Huggle Short 1:2', 'blue'),
    L('two test templates', 'red'),
    L('very short control', 'red'),
    L('personalized.', 'red'),
    L(r'edits before $1 - \inf$', 'green'),
    L('edits 0-3 days after', 'green'),
    L('all cases lumped together.', 'green'),
    L('non reg.', 'blue'),
    L('test 73.5%', 'blue'),
    L('control 76.66%', 'blue'),
    L('reg.', 'blue'),
    L('test 20.27', 'blue'),
    L('control 25.32', 'blue'),
    L('test helped!', 'red'),
    L('pretty confident but not totally.', 'blue'),
], styles=[{'type': 'box', 'text': 'test 73.5%', 'color': 'blue'}, {'type': 'box', 'text': 'test 20.27', 'color': 'blue'}])

ref('n06_transformer_whiteboard', 'web', 'whiteboard', [
    L('Transformatorn', 'blue'),
    L('Används för att omvandla elektrisk', 'blue'),
    L('energi via magnetisk energi.', 'blue'),
    L(r'$P = U_p \cdot I_p$', 'cyan'),
    L('kärna av järn'),
    L(r'$P = U_s \cdot I_s$', 'cyan'),
    L(r'$U_p$', 'blue'),
    L(r'$U_s$', 'blue'),
    L('primär-spole'),
    L('sekundär spole'),
    L(r'$n_p$', 'blue'),
    L(r'$n_s$', 'blue'),
    L(r'$\frac{U_p}{U_s} = \frac{n_p}{n_s}$', 'blue'),
], styles=[{'type': 'underline', 'text': 'Transformatorn', 'color': 'blue'}])

ref('n07_lattice_chalk', 'web', 'blackboard', [
    L('(1,3)'),
    L('(0,3)'),
    L('(0,2)'),
    L('(3,2)'),
    L('(0,1)'),
    L('(1,1)'),
    L('(0,0) (1,0) (2,0) (3,0)'),
    L(r'$\mathbb{N} \times \mathbb{N}$'),
], figures=[{'type': 'axes_plot', 'labels': ['(0,0)', '(1,0)', '(0,1)']}])

# ---------------------------------------------------------------- frozen2 (scored once at N8)
ref('f01_motor_whiteboard', 'frozen2', 'whiteboard', [
    L('Elmotor / generator', 'blue'),
    L('Elmotorn omvandlar elektrisk energi', 'blue'),
    L('till rörelseenergi, värmeenergi och ljudenergi.', 'blue'),
    L('spole'),
    L('Elektrisk energi →'),
    L('magnetisk energi'),
    L('i spolen.'),
    L('magnet'),
    L('Magnetfältet ställer'),
    L('in sig efter permanent-'),
    L('magnetens magnetfält'),
    L('Batteri'),
    L('→ rörelse'),
    L('Generatorn roterar spolen'),
    L('i ett magnetfält och då'),
    L('alstras elektricitet.'),
], styles=[{'type': 'underline', 'text': 'Elmotor / generator', 'color': 'blue'}])

ref('f02_multicolor_whiteboard', 'frozen2', 'whiteboard', [
    L('Def. (5019 1.0) vid', 'green'),
    L('5021.1.0', 'green'),
    L('Cooler'),
    L('Code :'),
    L('Se "PowerPlan" utskrift', 'green'),
    L('AOS heater'),
    L('Ecl.', 'blue'),
    L('NiCd1'),
    L('OS 119'),
    L('3'),
    L('heat :'),
    L('NiCd2'),
    L('TSS;'),
    L('1 2'),
    L('Always OFF', 'red'),
    L('since 5/5 #1196', 'red'),
    L('Ubat1', 'blue'),
    L('ALWAYS ON', 'red'),
    L('heat :'),
    L('Start chs when', 'green'),
    L('& 2 :'),
    L('NiCd1 K-faktor : 1.0579', runs=[{'text': '1.0579', 'color': 'green'}]),
    L('23.85', 'green'),
    L('K-faktor : 1.0711', runs=[{'text': '1.0711', 'color': 'green'}]),
], styles=[{'type': 'box', 'text': '1 2', 'color': 'red'}, {'type': 'box', 'text': 'NiCd1', 'color': 'blue'}])

ref('f04_map_triangle_chalk', 'frozen2', 'blackboard', [
    L('O'),
    L(r'$OM = 8{,}2$ km'),
    L(r'$MP = 14{,}9$ km'),
    L('M'),
    L(r'$PO = 6{,}5$ km'),
    L("Dessin d'après", 'red'),
    L("une carte d'état major", 'red'),
    L('(carte géographique)', 'red'),
    L('1) Quel est le plus', runs=[{'text': '1)', 'color': 'red'}]),
    L('P'),
    L('court chemin pour aller'),
    L('de M à P ?'),
])

ref('f05_triangle_chalk', 'frozen2', 'blackboard', [
    L("le dessin n'est pas", 'red'),
    L('en vraie grandeur', 'red'),
    L(r'$AB = 4{,}5$ cm'),
    L('B'),
    L(r'$BC = 4{,}5$ cm'),
    L(r'$AC = 9$ cm'),
    L('C'),
    L('A'),
    L('I'),
    L('1) Déterminez la longueur BI', runs=[{'text': '1)', 'color': 'red'}]),
    L('2) Quel est le plus court chemin pour', runs=[{'text': '2)', 'color': 'red'}]),
    L('aller de A à C ?'),
])

ref('f06_ac_voltage_whiteboard', 'frozen2', 'whiteboard', [
    L('Växelspänning.', 'blue'),
    L('Spänningen alternerar polaritet', 'blue'),
    L('enligt ett periodiskt mönster.', 'blue'),
    L(r'$\sin(0) = 0$'),
    L('U [V]'),
    L('toppvärde/', 'cyan'),
    L('amplitud', 'cyan'),
    L('t [s]'),
    L('period', 'cyan'),
], styles=[{'type': 'underline', 'text': 'Växelspänning', 'color': 'blue'}],
    figures=[{'type': 'axes_plot', 'labels': ['U [V]', 't [s]']}])

ref('f07_absolute_value_digital', 'frozen2', 'slide', [
    L(r'Resolver $|2(2x-6)| = 20$'),
    L('Solución:'),
    L('Primero separamos la multiplicación'),
    L(r'$|2(2x-6)| = |2|\,|(2x-6)| = 2|2x-6| = 20$, entonces $|2x-6| = 10$'),
    L(r'Usando que si $|y| = a$, entonces $y = a$ ó $y = -a$, obtenemos:',
      runs=[{'text': r'si $|y| = a$, entonces $y = a$ ó $y = -a$', 'color': 'yellow'}]),
    L(r'$2x - 6 = 10$ ó $2x - 6 = -10$', 'yellow'),
    L(r'$2x = 16$ $2x = -4$'),
    L(r'$x = 8$ $x = -2$'),
    L(r'Por lo tanto $x = 8$ ó $x = -2$'),
])

for name, r in refs.items():
    r['id'] = name
    r['sha256'] = hashlib.sha256(Path(r['image']).read_bytes()).hexdigest()
    Path('references', name + '.json').write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(len(refs))
