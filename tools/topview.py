#!/usr/bin/env python3
# 把导出的网格（-dumpMesh YES → Documents/meshN.obj）画成俯视截面：黑 = 半高处的一圈，红 = 靠顶的一圈；上方绿点每 5 厘米一个。
#   tools/topview.py mesh.obj out.png
import sys, struct, zlib
V=[tuple(map(float,l.split()[1:])) for l in open(sys.argv[1]) if l.startswith('v ')]
ys=[v[1] for v in V]; y0,y1=min(ys),max(ys)
xs=[v[0] for v in V]; zs=[v[2] for v in V]
cx=(min(xs)+max(xs))/2; cz=(min(zs)+max(zs))/2
ext=max(max(xs)-min(xs),max(zs)-min(zs))
W=600; sc=W/(ext*1.25)
img=bytearray(b'\xff'*(W*W*3))
def put(x,y,c,r=0):
    for dy in range(-r,r+1):
        for dx in range(-r,r+1):
            X=int(x)+dx; Y=int(y)+dy
            if 0<=X<W and 0<=Y<W:
                o=(Y*W+X)*3; img[o:o+3]=bytes(c)
for v in V:
    f=(v[1]-y0)/(y1-y0)
    if 0.42<f<0.58: put(W/2+(v[0]-cx)*sc, W/2+(v[2]-cz)*sc,(0,0,0))
    elif 0.82<f<0.9: put(W/2+(v[0]-cx)*sc, W/2+(v[2]-cz)*sc,(230,0,0))
for k in range(-6,7): put(W/2+k*0.05*sc, 8,(0,160,0),2)
raw=b''.join(b'\x00'+bytes(img[y*W*3:(y+1)*W*3]) for y in range(W))
def chunk(t,d): return struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
open(sys.argv[2],'wb').write(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',W,W,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
print('x %.3f..%.3f  y %.3f..%.3f  z %.3f..%.3f'%(min(xs),max(xs),y0,y1,min(zs),max(zs)))
