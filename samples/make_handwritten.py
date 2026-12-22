"""Build sale-agreement-handwritten.pdf: the sample agreement whose page 6 (the addendum) is handwritten.

Pages 1-5 are taken unchanged from sale-agreement.pdf. Page 6 is the same addendum written by hand
(a chancery script, blue ink, on security-pattern paper like a cheque or a stamped form, photographed with a
shadow across it). OCR reads the pattern and returns noise; a person reads the writing.
Everything here is invented: no real people, places or documents.
"""
import os
import random
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf"
W, H = 2550, 3300
LINES = ["Addendum No. 1 to the Agreement",
         "Added by the parties on the 2nd day of April 2025.",
         "A. Unpaid taxes. Property taxes for the years 2022, 2023",
         "and 2024 remain unpaid in the total amount of $18,450.",
         "The Seller shall pay this amount in full before closing.",
         "B. Price reduction. If the Seller has not paid the unpaid",
         "taxes by closing, the Buyer may deduct $18,450 from",
         "the price and pay the county directly.",
         "C. All other terms of the Agreement remain unchanged."]


def handwritten_page(seed=6):
    rnd = random.Random(seed)
    img = Image.new("RGB", (W, H), (246, 243, 232))
    d = ImageDraw.Draw(img)
    for y in range(380, H - 200, 120):                        # ruled paper
        d.line([(120, y), (W - 120, y)], fill=(170, 190, 215), width=3)
    d.line([(300, 200), (300, H - 150)], fill=(220, 150, 150), width=3)
    font = ImageFont.truetype(FONT, 78)
    y = 380 - 92
    for i, ln in enumerate(LINES):
        if i in (1, 2, 5, 8):
            y += 120                                          # a blank ruled line between paragraphs
        x = 340 + rnd.randint(-10, 25)
        for word in ln.split(" "):                            # a hand never keeps a straight baseline
            d.text((x, y + rnd.randint(-7, 7)), word, font=font, fill=(25, 40, 120))
            x += d.textlength(word + " ", font=font) + rnd.randint(-4, 6)
        y += 120
    img = img.rotate(rnd.uniform(-2.5, -1.5), fillcolor=(90, 90, 90), expand=False)   # a phone photo, slightly tilted
    img = img.filter(ImageFilter.GaussianBlur(2.2))
    pat = Image.new("RGB", (W, H), (255, 255, 255))           # security paper: two crossing line patterns
    d = ImageDraw.Draw(pat)
    for k in range(-H, W, 22):
        d.line([(k, 0), (k + H, H)], fill=(120, 150, 200), width=4)
        d.line([(k + H, 0), (k, H)], fill=(160, 120, 190), width=3)
    a = np.array(img).astype(float) * np.array(pat).astype(float) / 255
    a *= np.linspace(1.0, 0.5, W)[None, :, None]              # the phone's shadow across the page
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.2))


def build():
    src = os.path.join(HERE, "sale-agreement.pdf")
    target = os.path.join(HERE, "sale-agreement-handwritten.pdf")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfseparate", "-f", "1", "-l", "5", src, os.path.join(tmp, "p%d.pdf")], check=True)
        last = os.path.join(tmp, "p6.pdf")
        handwritten_page().save(last, "PDF", resolution=300.0)
        subprocess.run(["pdfunite"] + [os.path.join(tmp, "p%d.pdf" % n) for n in range(1, 7)] + [target], check=True)
    return target


if __name__ == "__main__":
    print(build())
