import re,gzip,glob,os,collections
T='/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/wt_fw/firmware/fixround-inputs/2026-11-24/traces/'
LINE=re.compile(r"\s*([\d.]+) (TX|RX) (.*)$")
def frames(path):
    """yield (t, joint, pos, pot, cur, enL, enR, pwmL, pwmR, edges, conn)"""
    out=[];tx=[];cal=[]
    for raw in gzip.open(path,'rt',errors='replace'):
        m=LINE.match(raw.rstrip('\n'))
        if not m: continue
        t=float(m.group(1));b=m.group(3)
        if m.group(2)=='TX': tx.append((t,b));continue
        if b.startswith('CAL') or ' CAL ' in b[:20]: cal.append((t,b))
        if not b.startswith('FRONT;'): continue
        for s in b.split(';')[1:]:
            p=s.split()
            if len(p)==10 and len(p[0])==4 and p[0][0] in 'FMR' and p[0]!='FRON':
                try: out.append((t,p[0],p[1],int(p[2]),int(p[3]),int(p[4]),int(p[5]),int(p[6]),int(p[7]),int(p[8]),int(p[9])))
                except: pass
    return out,tx,cal
