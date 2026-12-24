"""render.py still <html> <out.png> <h> [slide]
   render.py video <html> <out.mp4> <seconds> [fps]"""
import sys, os, subprocess, shutil, tempfile
from playwright.sync_api import sync_playwright
mode, html, out = sys.argv[1:4]
url = 'file://' + os.path.abspath(html)
with sync_playwright() as p:
    b = p.chromium.launch()
    if mode == 'still':
        h = int(sys.argv[4]); s = sys.argv[5] if len(sys.argv) > 5 else None
        pg = b.new_page(viewport={'width': 1080, 'height': h})
        pg.goto(url + (f'?s={s}' if s else ''))
        pg.evaluate('document.fonts.ready'); pg.wait_for_timeout(300)
        pg.screenshot(path=out)
    else:
        secs = float(sys.argv[4]); fps = int(sys.argv[5]) if len(sys.argv) > 5 else 30
        pg = b.new_page(viewport={'width': 1080, 'height': 1920})
        pg.goto(url); pg.evaluate('document.fonts.ready'); pg.wait_for_timeout(400)
        d = tempfile.mkdtemp()
        n = int(secs * fps)
        for i in range(n):
            pg.evaluate(f'render({i / fps})')
            pg.screenshot(path=f'{d}/f{i:04d}.png')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{d}/f%04d.png',
                        '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo', '-shortest',
                        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                        '-c:a', 'aac', '-movflags', '+faststart', out], check=True)
        shutil.rmtree(d)
    b.close()
