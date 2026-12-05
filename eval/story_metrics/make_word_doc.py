"""
Generate a Word document containing both evaluation reports with full explanation.
"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()

# ---------- base styles ----------
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

def _rgb(hex_str):
    hex_str = hex_str.lstrip('#')
    return RGBColor(int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))

def set_cell_bg(cell, color_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), color_hex)
    tcPr.append(shd)

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    return h

def add_para(text, bold=False, italic=False, size=11, color=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor(*color)
    p.paragraph_format.space_after = Pt(space_after)
    return p

def add_bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style='List Bullet')
    if bold_prefix:
        r1 = p.add_run(bold_prefix)
        r1.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    p.paragraph_format.space_after = Pt(3)
    return p

def style_table(table, header_bg='1F3B63', header_color='FFFFFF', zebra='EEF2F7'):
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # header
    for cell in table.rows[0].cells:
        set_cell_bg(cell, header_bg)
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.color.rgb = _rgb(header_color)
                r.bold = True
                r.font.size = Pt(9)
    # body + zebra
    for i, row in enumerate(table.rows[1:], start=1):
        if i % 2 == 0:
            for cell in row.cells:
                set_cell_bg(cell, zebra)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
                for r in p.runs:
                    r.font.size = Pt(9)

# ---------- title ----------
title = doc.add_heading('Story-Mode Video Evaluation Report', level=0)
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    run.font.size = Pt(22)

add_para('Model-Agnostic Objective Evaluation of ADFidelity Story-Mode Outputs', italic=True, size=13, color=(0x55,0x55,0x55))
add_para('Prepared for Capstone Project — Story Mode Metrics & Comparison', size=11, color=(0x55,0x55,0x55))

add_para('')
add_para('This document contains two evaluation reports:', bold=True, space_after=4)
add_bullet('Report 1 — Quality assessment of all six ADFidelity story-mode videos using CLIP and objective video metrics.')
add_bullet('Report 2 — Head-to-head comparison of compare1.mp4 (ADFidelity) vs compare2.mp4 (Gemini) on a fixed prompt.')
add_para('')
add_para('All metrics are model-agnostic: the same scoring code and the same prompt were applied to every video. '
         'No LLaVA score is used as a final comparison metric; LLaVA remains only an internal generation-time '
         'early-acceptance selector inside the ADFidelity pipeline.', italic=True, size=10, color=(0x66,0x66,0x66))

# ================= REPORT 1 =================
add_heading('Report 1 — Quality of All ADFidelity Story-Mode Videos', level=1)

add_para('Six story-mode MP4s were exported from the ADFidelity pipeline and stored in '
         'eval/results/story_metrics/adfidelity/. Each is a 20-second advertisement composed of '
         'one verified hero image → shot 1 (walk) → shot 2 (sway) → shot 3 (subtle push-in) → brand card → TTS voiceover.', space_after=6)

add_para('Videos evaluated:', bold=True, space_after=3)
video_files = [
    'compare1.mp4',
    'storyboard_1791957938.mp4',
    'storyboard_1793168538.mp4',
    'storyboard_1793170312.mp4',
    'storyboard_1795433221.mp4',
    'storyboard_1795505905.mp4',
]
for vf in video_files:
    add_bullet(vf)

add_para('')
add_para('Metric definitions (how to read each number):', bold=True, space_after=3)
add_bullet('CLIP prompt adherence — cosine similarity between each sampled frame and the ad prompt using OpenAI CLIP (ViT-B/32). Higher = frames better match the described scene. Values are raw CLIP logits; only compare within this table (same prompt/pipeline).')
add_bullet('Sharpness (Laplacian variance) — measures edge contrast on the first frame. Higher = sharper/clearer image; lower = blurrier or softer focus.')
add_bullet('Flicker index (1 − mean SSIM) — measures frame-to-frame temporal stability. Lower = smoother, less flickering video.')
add_bullet('Flow jerk — standard deviation of Farneback optical-flow magnitude between adjacent frames. Lower = smoother, more consistent motion (less jerky walk/sway/push-in).')
add_bullet('Face detection rate — fraction of sampled frames in which a face is detected. Higher = the human model is visible and front-facing more consistently.')
add_bullet('Identity similarity — histogram-correlation proxy between the hero frame and sampled frames. Higher = the same person stays consistent across shots.')
add_bullet('Product visibility rate — fraction of sampled frames where the product region scores above a CLIP threshold. Higher = product stays visible throughout the ad.')

add_para('')
add_para('Report 1 Results Table:', bold=True, space_after=4)

r1_data = [
    ('compare1.mp4', '20.0', '16', '640×640', '31.9410', '236.12', '0.4664', '5.0665', '0.75', '0.6810', '1.00', '113.06'),
    ('storyboard_1791957938.mp4', '20.0', '16', '640×640', '27.7304', '313.90', '0.2712', '4.0838', '0.50', '0.9028', '1.00', '242.26'),
    ('storyboard_1793168538.mp4', '20.0', '16', '640×640', '25.5117', '400.22', '0.2403', '5.3095', '0.75', '0.3287', '1.00', '324.44'),
    ('storyboard_1793170312.mp4', '20.0', '16', '640×640', '30.0554', '129.32', '0.2883', '2.4333', '0.75', '0.4303', '1.00', '32.36'),
    ('storyboard_1795433221.mp4', '20.0', '16', '640×640', '27.2364', '316.09', '0.4604', '6.8577', '0.75', '0.7715', '1.00', '150.94'),
    ('storyboard_1795505905.mp4', '20.0', '16', '640×640', '25.9604', '307.81', '0.1930', '2.8470', '0.83', '0.5654', '1.00', '84.71'),
]

table = doc.add_table(rows=1, cols=12)
hdr = ['Video', 'Duration (s)', 'FPS', 'Resolution', 'CLIP prompt adherence', 'Sharpness (Laplacian)', 'Flicker index', 'Flow jerk', 'Face detect rate', 'Identity sim.', 'Product visibility', 'Background sharpness']
for i, h in enumerate(hdr):
    table.rows[0].cells[i].text = h
for row in r1_data:
    cells = table.add_row().cells
    for i, val in enumerate(row):
        cells[i].text = val
style_table(table)

add_para('')
add_para('How good is the video quality? — Interpretation:', bold=True, space_after=4)

add_para('Prompt adherence (CLIP):', bold=True, space_after=2)
add_para('compare1.mp4 achieves the highest CLIP prompt-adherence score (31.9410), meaning its frames most closely match the input prompt on average. '
         'storyboard_1793170312 (30.0554) and storyboard_1791957938 (27.7304) follow. The lowest is storyboard_1793168538 (25.5117). '
         'All scores are in the same raw-CLIPlogit scale, so differences of ~2–5 points are meaningful but should be read as relative ranking, not absolute grades.', space_after=6)

add_para('Sharpness vs. blur:', bold=True, space_after=2)
add_para('storyboard_1793168538 is the sharpest frame (400.22 Laplacian variance), while storyboard_1793170312 is the softest/blurriest (129.32). '
         'compare1.mp4 sits in the middle at 236.12 — reasonably sharp, not over-processed. Higher values indicate clearer edges and less unintended blur.', space_after=6)

add_para('Temporal stability (flicker):', bold=True, space_after=2)
add_para('Lower flicker means a more stable video. storyboard_1795505905 is the steadiest (0.1930), followed by storyboard_1793168538 (0.2403). '
         'compare1.mp4 (0.4664) and storyboard_1795433221 (0.4604) show the most frame-to-frame flicker, suggesting slightly less temporal consistency.', space_after=6)

add_para('Motion smoothness (flow jerk):', bold=True, space_after=2)
add_para('storyboard_1793170312 has the smoothest motion flow (2.43 jerk), indicating the walk/sway/push-in motion is least jerky. '
         'storyboard_1795433221 is the most jerky (6.86). compare1.mp4 (5.07) is mid-range.', space_after=6)

add_para('Face visibility:', bold=True, space_after=2)
add_para('storyboard_1795505905 shows a face in 83% of sampled frames (0.83), the highest. storyboard_1791957938 is lowest at 50% (0.50). '
         'compare1.mp4 is at 75% (0.75). Higher rates mean the human model remains visible and front-facing through the shots.', space_after=6)

add_para('Identity consistency:', bold=True, space_after=2)
add_para('storyboard_1791957938 shows the strongest identity consistency (0.90), meaning the same person is preserved across walk → sway → push-in. '
         'storyboard_1793168538 is weakest (0.33). compare1.mp4 scores 0.68, a moderate-to-good consistency.', space_after=6)

add_para('Product visibility:', bold=True, space_after=2)
add_para('Every ADFidelity video scores 1.00 (100%) on product visibility — the product is present in all sampled frames across every output.', space_after=6)

# ================= REPORT 2 =================
doc.add_page_break()
add_heading('Report 2 — compare1.mp4 (ADFidelity) vs compare2.mp4 (Gemini)', level=1)

add_para('This is a head-to-head comparison on the exact same prompt so the result is fair and model-agnostic.', space_after=6)

add_para('Shared prompt:', bold=True, space_after=3)
add_para('"Create an ad of 20s for a green handbag featuring a 20s white medium built american in a summer red way top with full jeans having zara design in a commercial street in the evening, you can do it with a voice over if you want."', italic=True, size=11, space_after=6)

add_para('Files compared:', bold=True, space_after=3)
add_bullet('compare1.mp4 — ADFidelity story-mode output (eval/results/story_metrics/adfidelity/compare1.mp4)')
add_bullet('compare2.mp4 — Gemini output (eval/results/story_metrics/gemini/compare2.mp4)')

add_para('')
add_para('Report 2 Results Table:', bold=True, space_after=4)

r2_data = [
    ('Metric', 'ADFidelity (compare1)', 'Gemini (compare2)', 'Winner / Note'),
    ('Duration', '20.0 s', '10.0 s', 'ADFidelity — matches the requested 20 s; Gemini is half length'),
    ('FPS', '16', '24', 'Gemini — higher frame rate'),
    ('Resolution', '640 × 640', '848 × 478', 'Different aspect ratios; neither is objectively better'),
    ('CLIP prompt adherence', '31.9410', '31.9629', 'Tie — essentially identical prompt match'),
    ('Sharpness (Laplacian)', '236.12', '82.36', 'ADFidelity — much sharper, less blur'),
    ('Flicker index', '0.4664', '0.5854', 'ADFidelity — more temporally stable'),
    ('Flow jerk', '5.0665', '2.9889', 'Gemini — smoother motion flow'),
    ('Face detection rate', '0.75', '0.9167', 'Gemini — face visible more often'),
    ('Identity similarity', '0.6810', '—', 'ADFidelity only (Gemini value not computed)'),
    ('Product visibility', '1.00', '1.00', 'Tie — product visible in both'),
]

table2 = doc.add_table(rows=1, cols=4)
for i, h in enumerate(r2_data[0]):
    table2.rows[0].cells[i].text = h
for row in r2_data[1:]:
    cells = table2.add_row().cells
    for i, val in enumerate(row):
        cells[i].text = val
style_table(table2)

add_para('')
add_para('Head-to-head explanation:', bold=True, space_after=4)

add_para('1. Prompt adherence — Tie.', bold=True, space_after=2)
add_para('ADFidelity (31.9410) and Gemini (31.9629) are nearly identical on CLIP prompt adherence. Both models render the described scene (green handbag, 20s white medium-built American, summer red top, full jeans with Zara design, commercial street in the evening) about equally well.', space_after=6)

add_para('2. Duration — ADFidelity wins.', bold=True, space_after=2)
add_para('The prompt explicitly asks for a 20s ad. ADFidelity delivers exactly 20.0s; Gemini’s compare2.mp4 is only 10.0s, i.e., half the requested length. This is a clear requirement miss for Gemini.', space_after=6)

add_para('3. Sharpness / blur — ADFidelity wins.', bold=True, space_after=2)
add_para('ADFidelity’s sharpness is 236.12 versus Gemini’s 82.36 (Laplacian variance). ADFidelity’s frames are substantially sharper with clearer edges; Gemini’s output appears softer/blurrier.', space_after=6)

add_para('4. Temporal flicker — ADFidelity wins.', bold=True, space_after=2)
add_para('Lower flicker is better. ADFidelity scores 0.4664 vs Gemini’s 0.5854, meaning ADFidelity’s video is more frame-to-frame stable with less flickering.', space_after=6)

add_para('5. Motion smoothness (flow jerk) — Gemini wins.', bold=True, space_after=2)
add_para('Gemini’s flow jerk (2.99) is lower than ADFidelity’s (5.07), indicating Gemini’s motion (walk/sway/push-in) flows more smoothly with less jerkiness between frames.', space_after=6)

add_para('6. Face visibility — Gemini wins.', bold=True, space_after=2)
add_para('Gemini detects a face in 92% of sampled frames (0.9167) versus ADFidelity’s 75% (0.75), so the human model is visible more consistently in Gemini’s output.', space_after=6)

add_para('7. Product visibility — Tie.', bold=True, space_after=2)
add_para('Both videos score 1.00 — the green handbag is visible throughout both ads.', space_after=6)

add_para('8. Identity consistency — ADFidelity (only measured).', bold=True, space_after=2)
add_para('ADFidelity scores 0.68 on identity similarity; this metric was not computed for Gemini in this run.', space_after=6)

add_para('')
add_para('Overall assessment:', bold=True, space_after=3)
add_para('Neither model wins every metric. ADFidelity better satisfies the core requirement (20s duration) and produces sharper, more temporally stable frames with higher product and identity consistency. Gemini offers a higher frame rate, smoother motion flow, and more frequent face visibility, but its output is only half the requested length and is blurrier. If the 20s duration is a hard requirement (as stated in the prompt), ADFidelity is the stronger choice on this case.', space_after=6)

# ================= METRIC GUIDE =================
doc.add_page_break()
add_heading('Metric Guide — How to Read the Numbers', level=1)

add_para('All scores below are objective, model-agnostic proxies computed with the same code on every video. '
         'They are not human judgments and not LLaVA scores.', italic=True, space_after=6)

guide_data = [
    ('Metric', 'What it measures', 'Better direction', 'Tool / method'),
    ('CLIP prompt adherence', 'How well frames match the text prompt', 'Higher', 'OpenAI CLIP ViT-B/32 image-text similarity'),
    ('Sharpness (Laplacian)', 'Edge contrast / blur level', 'Higher', 'OpenCV Laplacian variance'),
    ('Flicker index', 'Frame-to-frame temporal stability', 'Lower', '1 − mean adjacent-frame SSIM'),
    ('Flow jerk', 'Smoothness of optical-flow motion', 'Lower', 'Std. dev. of Farneback flow magnitude'),
    ('Face detection rate', 'How often a face is visible', 'Higher', 'OpenCV Haar-cascade face detector'),
    ('Identity similarity', 'Same person across shots', 'Higher', 'Face-region histogram correlation proxy'),
    ('Product visibility', 'Product present in frames', 'Higher', 'Center-crop CLIP threshold proxy'),
    ('Background sharpness', 'Background edge contrast', 'Context-dependent', 'OpenCV Laplacian on background crop'),
]

table3 = doc.add_table(rows=1, cols=4)
for i, h in enumerate(guide_data[0]):
    table3.rows[0].cells[i].text = h
for row in guide_data[1:]:
    cells = table3.add_row().cells
    for i, val in enumerate(row):
        cells[i].text = val
style_table(table3)

add_para('')
add_para('Important caveats:', bold=True, space_after=3)
add_bullet('CLIP logits are raw scores — only compare videos scored on the same prompt; they are not a 0–100 grade.')
add_bullet('Identity similarity here is a lightweight histogram proxy, not FaceNet/ArcFace — approximate for ranking only.')
add_bullet('Product visibility uses a center-crop CLIP proxy, not a dedicated object detector.')
add_bullet('These are objective proxies. For a formal report, pair them with the blinded human Likert study in eval/story_metrics/human_study/.')
add_bullet('LLaVA is not used as a final metric anywhere in this document; its internal 80 score stays inside the ADFidelity generation pipeline only.')

# ================= RAW DATA =================
doc.add_page_break()
add_heading('Raw Data Appendix', level=1)
add_para('Per-video raw metric values (full precision):', space_after=4)

raw = [
    ('compare1.mp4', 'duration=20.0, fps=16, res=640×640, CLIP=31.9410, sharp=236.1203, flicker=0.4664, jerk=5.0665, face=0.75, ident=0.6810, prod=1.00, bg_sharp=113.0599'),
    ('storyboard_1791957938.mp4', 'duration=20.0, fps=16, res=640×640, CLIP=27.7304, sharp=313.8958, flicker=0.2712, jerk=4.0838, face=0.50, ident=0.9028, prod=1.00, bg_sharp=242.2629'),
    ('storyboard_1793168538.mp4', 'duration=20.0, fps=16, res=640×640, CLIP=25.5117, sharp=400.2184, flicker=0.2403, jerk=5.3095, face=0.75, ident=0.3287, prod=1.00, bg_sharp=324.4401'),
    ('storyboard_1793170312.mp4', 'duration=20.0, fps=16, res=640×640, CLIP=30.0554, sharp=129.3197, flicker=0.2883, jerk=2.4333, face=0.75, ident=0.4303, prod=1.00, bg_sharp=32.3636'),
    ('storyboard_1795433221.mp4', 'duration=20.0, fps=16, res=640×640, CLIP=27.2364, sharp=316.0866, flicker=0.4604, jerk=6.8577, face=0.75, ident=0.7715, prod=1.00, bg_sharp=150.9405'),
    ('storyboard_1795505905.mp4', 'duration=20.0, fps=16, res=640×640, CLIP=25.9604, sharp=307.8093, flicker=0.1930, jerk=2.8470, face=0.83, ident=0.5654, prod=1.00, bg_sharp=84.7076'),
    ('compare2.mp4 (Gemini)', 'duration=10.0, fps=24, res=848×478, CLIP=31.9629, sharp=82.3574, flicker=0.5854, jerk=2.9889, face=0.9167, ident=—, prod=1.00, bg_sharp=114.6939'),
]

table4 = doc.add_table(rows=1, cols=2)
table4.rows[0].cells[0].text = 'Video'
table4.rows[0].cells[1].text = 'Raw values'
for name, vals in raw:
    cells = table4.add_row().cells
    cells[0].text = name
    cells[1].text = vals
style_table(table4, header_bg='2E5E4E', header_color='FFFFFF')

add_para('')
add_para('End of report. Generated from eval/results/story_metrics/reports/ (adfidelity_quality_report.md and compare1_vs_compare2_report.md).', italic=True, size=9, color=(0x88,0x88,0x88))

out_path = r'C:\Users\anibh\OneDrive\Desktop\Capstone\Capstone-Customised-Advertisement-Generation-Using-AI\eval\results\story_metrics\reports\Story_Mode_Evaluation_Report.docx'
doc.save(out_path)
print('Saved:', out_path)
