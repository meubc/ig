"""Multi-instrument original music synth (no samples). usage: muzik2.py <style> <out.wav> [dur]"""
import numpy as np, sys
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
SR = 44100
style, OUT = sys.argv[1], sys.argv[2]
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 12.5
N = int(DUR * SR) + SR
L = np.zeros(N); R = np.zeros(N)
rng = np.random.default_rng(42)

def midi(n): return 440.0 * 2 ** ((n - 69) / 12)
def T(d): return np.arange(int(d * SR)) / SR
def lp(x, fc): return sosfilt(butter(2, min(fc, SR/2-100), 'low', fs=SR, output='sos'), x)
def hp(x, fc): return sosfilt(butter(2, fc, 'high', fs=SR, output='sos'), x)
def bp(x, a, b): return sosfilt(butter(2, [a, b], 'band', fs=SR, output='sos'), x)
def adsr(n, a, d, s, r, hold):
    a, d, r = max(int(a*SR),1), max(int(d*SR),1), max(int(r*SR),1); h = max(int(hold*SR) - a - d, 0)
    e = np.concatenate([np.linspace(0,1,a,False), np.linspace(1,s,d,False), np.full(h,s), np.linspace(s,0,r)])
    return e[:n] if len(e) >= n else np.pad(e, (0, n-len(e)))
def put(t0, sig, g=1.0, pan=0.0):
    i = int(t0*SR)
    if i >= N or i < 0: return
    j = min(N, i+len(sig)); s = sig[:j-i]*g
    L[i:j] += s*np.sqrt((1-pan)/2); R[i:j] += s*np.sqrt((1+pan)/2)

# ---------- instruments ----------
def piano(n, dur, vel=1.0):
    f = midi(n); t = T(dur + 1.2); x = np.zeros(len(t))
    for k in range(1, 9):
        fk = f*k*np.sqrt(1 + 0.0004*k*k)
        x += np.sin(2*np.pi*fk*t) * np.exp(-t*(1.2 + 0.9*k)) / k**1.1
    x += lp(rng.standard_normal(len(t)), 3000) * np.exp(-t*60) * .15
    rel = np.ones(len(t)); k0 = int(dur*SR); rel[k0:] = np.exp(-np.arange(len(t)-k0)/SR*10)
    return x*rel*vel*.5
def epiano(n, dur, vel=1.0):
    f = midi(n); t = T(dur+.8)
    x = np.sin(2*np.pi*f*t + 1.8*np.exp(-t*4)*np.sin(2*np.pi*f*t)) + .3*np.sin(2*np.pi*f*14*t)*np.exp(-t*30)
    return x*adsr(len(t), .003, .9, .35, .5, dur)*vel*.4
def pluck(n, dur, bright=.5):  # Karplus-Strong guitar
    f = midi(n); P = max(int(SR/f), 2); n_s = int((dur+.6)*SR)
    y = np.zeros(n_s + P); y[:P] = lp(rng.uniform(-1,1,P*4), 2000+6000*bright)[:P]
    d = .996
    for i in range(P, len(y), P):
        prev = y[i-P:i]; cur = .5*(prev + np.roll(prev, 1)) * d
        y[i:i+P] = cur[:len(y[i:i+P])]
    y = y[:n_s]; y *= adsr(n_s, .001, .05, 1, .3, dur)
    return y*.6
def strings(n, dur):
    f = midi(n); t = T(dur+.8); vib = 1 + .004*np.sin(2*np.pi*5.2*t)
    x = sum(2*((f*(1+dt)*vib*t) % 1) - 1 for dt in (-.006, -.002, .003, .007)) / 4
    return lp(x, 2400) * adsr(len(t), .35, .3, .8, .7, dur) * .3
def bell(n, dur):  # glockenspiel / celesta FM
    f = midi(n); t = T(dur+1.5)
    return np.sin(2*np.pi*f*t + 2.0*np.exp(-t*3)*np.sin(2*np.pi*f*3.5*t)) * np.exp(-t*2.6) * .3
def marimba(n, dur):
    f = midi(n); t = T(.9)
    return (np.sin(2*np.pi*f*t)*np.exp(-t*7) + .35*np.sin(2*np.pi*f*3.99*t)*np.exp(-t*20)) * .45
def brass(n, dur):
    f = midi(n); t = T(dur+.25); x = 2*((f*t) % 1) - 1 + .5*(2*((f*1.004*t) % 1) - 1)
    env = adsr(len(t), .03, .15, .7, .15, dur); fe = 600 + 3000*np.exp(-t*6)
    y = np.zeros(len(t)); seg = 2048
    for i in range(0, len(t), seg): y[i:i+seg] = lp(x[i:i+seg], fe[i])[:len(y[i:i+seg])]
    return y*env*.25
def bass(n, dur, kind='round'):
    f = midi(n); t = T(dur+.15)
    if kind == 'slap':
        x = lp(2*((f*t) % 1) - 1, 300 + 2500*0) ; x = np.tanh(2*x)
        x = lp(x, 900) + .5*np.sin(2*np.pi*f*t)
        env = adsr(len(t), .002, .25, .4, .08, dur)
    else:
        x = np.sin(2*np.pi*f*t) + .35*lp(2*((f*t) % 1) - 1, 700)
        env = adsr(len(t), .005, .2, .7, .1, dur)
    return x*env*.5
def flute(n, dur):  # breathy sine lead with delayed vibrato
    f = midi(n); t = T(dur+.3); vib = 1 + .006*np.sin(2*np.pi*5.5*t)*np.clip(t/.35, 0, 1)
    ph = 2*np.pi*np.cumsum(f*vib)/SR
    x = np.sin(ph) + .18*np.sin(2*ph) + .06*np.sin(3*ph) + bp(rng.standard_normal(len(t)), f*.8, min(f*3, 15000))*.12
    return x*adsr(len(t), .06, .1, .85, .2, dur)*.28
def rim(): t=T(.06); return (bp(rng.standard_normal(len(t)),1800,6000)*.5 + np.sin(2*np.pi*1700*t))*np.exp(-t*90)*.35
def kick(): t=T(.4); f=48+110*np.exp(-t*35); return np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*8)*.9
def snare(): t=T(.25); return (bp(rng.standard_normal(len(t)),1500,8000)*np.exp(-t*22)*.6 + np.sin(2*np.pi*190*t)*np.exp(-t*30)*.5)
def clap(): t=T(.25); x=bp(rng.standard_normal(len(t)),900,3000); e=np.exp(-t*25); e[:int(.012*SR)]*=np.tile([1,0.3],int(.012*SR))[:int(.012*SR)]; return x*e*.5
def hat(o=False): t=T(.3 if o else .07); return hp(rng.standard_normal(len(t)),8000)*np.exp(-t*(12 if o else 70))*.3
def shaker(): t=T(.09); return bp(rng.standard_normal(len(t)),5000,11000)*np.sin(np.pi*np.linspace(0,1,len(t)))*.18
def tom(n=45): t=T(.5); f=midi(n)*(1+.5*np.exp(-t*20)); return np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*7)*.7
def crash(): t=T(2.5); return hp(rng.standard_normal(len(t)),4000)*np.exp(-t*1.6)*.25
def riser(d): t=T(d); return bp(rng.standard_normal(len(t)),800,9000)*(t/d)**2*.25

def chord(fn, notes, t0, dur, g, pan_spread=.5, strum=0.0, **kw):
    for i, n in enumerate(notes):
        put(t0 + i*strum, fn(n, dur, **kw), g, (i/(max(len(notes)-1,1))-.5)*2*pan_spread)

def beatgrid(bpm): return 60/bpm

# ---------- songs ----------
def song_liste():  # D major pop, 112 bpm: piano + acoustic guitar + glock + strings + drums
    b = beatgrid(112); prog = [[62,66,69],[57,61,64],[59,62,66],[55,59,62]]; roots = [38,33,35,31]
    mel = [78,76,74,76, 73,74,76,73, 74,73,71,69, 71,74,73,74]
    bars = int(DUR/(4*b)) + 1
    for bar in range(bars):
        t0 = bar*4*b; c = prog[bar%4]; full = bar >= 1
        chord(piano, [x+12 for x in c], t0, 2*b, .55); chord(piano, [x+12 for x in c], t0+2.5*b, 1.5*b, .4)
        if full:
            for k in range(8):  # guitar strum pattern
                if k in (0,2,3,5,6): chord(pluck, [c[0], c[1], c[2], c[0]+12], t0+k*b/2, b/2, .32, strum=.012, pan_spread=.8)
            put(t0, bass(roots[bar%4], 1.5*b), .8); put(t0+2*b, bass(roots[bar%4]+7, b), .6); put(t0+3*b, bass(roots[bar%4], b), .6)
            for k in range(4): put(t0+k*b, kick(), .7)
            for k in (1,3): put(t0+k*b, snare(), .45)
            for k in range(8): put(t0+k*b/2, hat(), .5, .3)
            for k in range(16): put(t0+k*b/4, shaker(), .7, -.4)
        if bar >= 2:
            for k in range(4): put(t0+k*b, bell(mel[(bar%4)*4+k], b), .7, .25)
            chord(strings, [x for x in c], t0, 4*b, .6, pan_spread=.7)
        if bar == 1: put(t0, crash(), .8, .2)
    put(4*4*b-1.2, riser(1.2), .7)

def song_kart30():  # E minor neo-soul, 100 bpm: e-piano + slap bass + marimba hook + brass stabs + strings
    b = beatgrid(100); prog = [[64,67,71,74],[60,64,67,71],[62,66,69,72],[59,63,66,69]]; roots = [40,36,38,35]
    hook = [76,79,81,79,76,74,76,None]
    bars = int(DUR/(4*b)) + 1
    for bar in range(bars):
        t0 = bar*4*b; c = prog[bar%4]
        for off, d in ((0,1.4*b),(1.5*b,.9*b),(2.75*b,1.1*b)): chord(epiano, c, t0+off, d, .55, strum=.01)
        if bar >= 1:
            for off, dn, d in ((0,0,.7*b),(.75*b,12,.2*b),(1.5*b,0,.4*b),(2.5*b,7,.4*b),(3*b,10,.3*b),(3.5*b,12,.3*b)):
                put(t0+off, bass(roots[bar%4]+dn, d, 'slap'), .8)
            for k in range(4): put(t0+k*b, kick(), .65)
            put(t0+2.75*b, kick(), .45)
            for k in (1,3): put(t0+k*b, clap(), .5); put(t0+k*b, snare(), .25)
            for k in range(8): put(t0+k*b/2 + (b*.08 if k%2 else 0), hat(k==7), .45, .35)
            for i, n in enumerate(hook):
                if n: put(t0+i*b/2, marimba(n, b/2), .7, -.3)
        if bar >= 2:
            chord(strings, [x-12 for x in c[:3]], t0, 4*b, .5, pan_spread=.8)
            for off in (0, 1.5*b): chord(brass, [c[1]+12, c[2]+12, c[3]+12], t0+3*b+off*0, .35*b, .5, pan_spread=.4)
        if bar == 2: put(t0, crash(), .7, -.2)

def song_yeniyil():  # F major festive, countdown hits at 0/1/2s then full band from 3.0s
    b = .5  # 120 bpm
    for i, tt in enumerate((0, 1, 2)):
        put(tt, tom(41+i*4), 1.0); put(tt, kick(), .5)
        chord(strings, [53+i*2, 57+i*2, 60+i*2], tt, .9, .45)
        put(tt, bell(77+i*2, .5), .6, .2)
    put(1.8, riser(1.2), .9)
    prog = [[65,69,72],[60,64,67],[62,65,69],[58,62,65]]; roots = [41,36,38,34]
    mel = [77,79,81,84, 81,79,77,79, 81,77,74,77, 79,82,81,79]
    start = 3.0; bars = int((DUR-start)/(4*b)) + 1
    put(start, crash(), 1.0, -.2); put(start, crash(), .7, .3)
    for bar in range(bars):
        t0 = start + bar*4*b; c = prog[bar%4]
        chord(strings, [x for x in c] + [c[0]+12], t0, 4*b, .6, pan_spread=.8)
        chord(piano, [x+12 for x in c], t0, b, .5); chord(piano, [x+12 for x in c], t0+1.5*b, b, .4); chord(piano, [x+12 for x in c], t0+3*b, b, .4)
        for k in range(4): put(t0+k*b, bass(roots[bar%4] + (12 if k%2 else 0), b*.9), .7)
        for k in range(4): put(t0+k*b, kick(), .7)
        for k in (1,3): put(t0+k*b, clap(), .55); put(t0+k*b, snare(), .35)
        for k in range(8): put(t0+k*b/2+b/4, hat(), .5, .3)
        for k in range(4): put(t0+k*b, bell(mel[(bar%4)*4+k]+12, b), .55, .3)
        for k in range(16):
            if k % 3 == 0: put(t0+k*b/4, pluck(c[k%3]+24, b/4, .8), .25, -.5)
        chord(brass, [c[0]+12, c[1]+12, c[2]+12], t0, .4*b, .55, pan_spread=.3)
        chord(brass, [c[0]+12, c[1]+12, c[2]+12], t0+2.5*b, .4*b, .45, pan_spread=.3)
        if bar % 2 == 1:
            for k, n in enumerate((45, 43, 41, 38)): put(t0+3*b+k*b/4, tom(n), .35)

def song_tatil():  # A major laid-back holiday groove, 90 bpm; notification pings 1.3-5.9s, full drop at 7.3s
    b = 60/90; bl = 4*b; drop = 7.3
    prog = [[57,61,64],[56,61,64],[57,61,66],[57,62,66]]; roots = [33,37,30,38]
    arp = [0,2,1,2, 0,2,1,2]
    for i, (tt, n) in enumerate(zip((1.3,2.3,3.2,4.1,5.0,5.9), (76,78,80,81,83,85))):  # notification pings
        put(tt, marimba(n, .3), .75, -.35); put(tt+.09, marimba(n+5, .3), .45, -.2); put(tt, bell(n+12, .4), .35, .4)
    for k in range(6):
        t0 = drop + (k-3)*bl; c = prog[k % 4]; r = roots[k % 4]
        if k == 5:  # final ring-out
            chord(piano, [x+12 for x in c] + [c[0]+24], t0, 2.5, .55, strum=.03); chord(strings, c+[c[0]+12], t0, 2.5, .55, pan_spread=.8)
            put(t0, bass(r, 2.0), .7); put(t0, kick(), .6); put(t0, crash(), .6, .3); put(t0, bell(c[2]+24, 1.5), .5, .3)
            continue
        for j, a in enumerate(arp):  # fingerpicked acoustic guitar
            n = [r+12, c[0]+12, c[2]+12][0] if a == 0 else (c[1]+12 if a == 1 else c[2])
            put(t0+j*b/2, pluck(n, b, .35), .38 if k < 3 else .3, .45)
        if k >= 1:
            chord(epiano, c, t0, 1.4*b, .45, strum=.012); chord(epiano, c, t0+2.5*b, 1.2*b, .35, strum=.012)
            for q in range(16): put(t0+q*b/4, shaker(), .55 if q % 2 else .35, -.45)
            for q in (1, 3): put(t0+q*b, rim(), .45, .1)
            put(t0, bass(r, 1.4*b), .6); put(t0+2*b, bass(r+7, .9*b), .45); put(t0+3*b, bass(r+12, .8*b), .4)
        if k == 2:  # build
            chord(strings, [x-12 for x in c] + [c[0]], t0, bl, .5, pan_spread=.8)
            put(t0, kick(), .5); put(t0+2*b, kick(), .45)
            put(drop-1.6, riser(1.6), .8)
            for q, n in enumerate((50, 47, 45, 43, 40, 38)): put(drop-b+q*b/6, tom(n), .4, (q/5-.5)*.8)
        if k >= 3:  # full band
            if k == 3: put(t0, crash(), .9, -.25); put(t0, crash(), .6, .35)
            for q in range(4): put(t0+q*b, kick(), .75)
            put(t0+3.5*b, kick(), .4)
            for q in (1, 3): put(t0+q*b, snare(), .45); put(t0+q*b, clap(), .35)
            for q in range(8): put(t0+q*b/2+(b*.06 if q % 2 else 0), hat(q == 7), .45, .35)
            chord(strings, c + [c[0]+12], t0, bl, .55, pan_spread=.85)
            chord(piano, [x+12 for x in c], t0, b, .45); chord(piano, [x+12 for x in c], t0+1.5*b, .5*b, .35); chord(piano, [x+12 for x in c], t0+2*b, b, .4)
            mel = [[76,73,76,78, 80,78,76,73], [73,76,78,81, 80,78,76,80]][k-3]
            for q, n in enumerate(mel): put(t0+q*b/2, flute(n, b/2*.95), .6, -.15)
            for q in (0, 2): put(t0+q*b+b/2, bell(c[2]+24, .4), .3, .35)
            chord(brass, [c[0]+12, c[1]+12, c[2]+12], t0+1.5*b, .3*b, .45, pan_spread=.3)
            chord(brass, [c[0]+12, c[1]+12, c[2]+12], t0+3.5*b, .3*b, .4, pan_spread=.3)
            for q in range(4): put(t0+q*b+b/2, marimba(c[q % 3]+24, .2), .3, -.4)

{'tatil': song_tatil, 'liste': song_liste, 'kart30': song_kart30, 'yeniyil': song_yeniyil}[style]()

# ---------- master ----------
def verb(x, mix):
    y = x.copy()
    for d, g in [(.029,.45),(.041,.38),(.067,.3),(.097,.25),(.151,.18),(.211,.13),(.307,.09)]:
        k = int(d*SR); y[k:] += x[:-k]*g
    return x*(1-mix) + lp(y, 5000)*mix
Lm, Rm = verb(L, .22), verb(np.roll(R, int(.007*SR)), .22)
n = int(DUR*SR); Lm, Rm = Lm[:n], Rm[:n]
fade = np.ones(n); fi = int(.05*SR); fo = int(1.3*SR); fade[:fi] = np.linspace(0,1,fi); fade[-fo:] = np.linspace(1,0,fo)
st = np.stack([Lm, Rm], 1) * fade[:, None]
st = np.tanh(st / np.max(np.abs(st)) * 1.6); st = st / np.max(np.abs(st)) * .89
wavfile.write(OUT, SR, (st*32767).astype(np.int16))
